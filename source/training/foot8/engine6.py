"""GPU simulation and TD3 on a single user's clip and the kit standing posture."""
import time,math
from copy import deepcopy
import numpy as np
import torch
from torch import nn
import mujoco as mj
import mujoco_warp as mjw
import warp as wp
from survival_curriculum import Brain, export, write_json, save_atomic
DEVICE="cuda:0"
MIB=2**20

def gpu_memory():
    free,total=torch.cuda.mem_get_info()
    return {"used_mib":round((total-free)/MIB,1),"total_mib":round(total/MIB,1)}

class Actor(Brain):
    def __init__(self,kit):
        nn.Module.__init__(self)
        low,high=np.array(kit.c["output"]["joint_limits"]).T
        for name,value in dict(encoder_center=np.r_[kit.base,np.zeros(23)],
                encoder_scale=[.35]*23+[4.]*23,initial_feedback=np.zeros((46,23)),
                learned_feedback=np.zeros((46,23)),learned_pose=kit.base,
                action_scale=[.95,.78,.95,1.1,.56,.32]*2+[.88]+[1.85,.85,1.95,1.1,1.8]*2,
                joint_lo=low,joint_hi=high).items():
            self.register_buffer(name,torch.as_tensor(value,dtype=torch.float32))
        self.actor=nn.Sequential(nn.Linear(46,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,23))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

@wp.kernel
def joint_pd(
    q: wp.array2d(dtype=wp.float32), v: wp.array2d(dtype=wp.float32),
    q_id: wp.array(dtype=wp.int32), v_id: wp.array(dtype=wp.int32),
    kp: wp.array(dtype=wp.float32), kd: wp.array(dtype=wp.float32),
    targets: wp.array2d(dtype=wp.float32), gain: wp.array(dtype=wp.float32),
    controls: wp.array2d(dtype=wp.float32),
):
    world, joint = wp.tid()
    controls[world, joint] = gain[world] * (
        kp[joint]*(targets[world,joint]-q[world,q_id[joint]]) - kd[joint]*v[world,v_id[joint]])


class Arena:
    def __init__(self, kit, worlds, group, seed, constraints=256):
        rng = np.random.default_rng(seed)
        self.group, self.worlds = group, worlds
        self.kit = kit
        roughness = (0., .006, .010, .016)[group]
        friction = (.90, .98, .82, .65)[group]
        mass = (1., .96, 1.04, 1.08)[group]
        assert kit.level in (0,1,2) and (kit.level or group==0)
        if kit.level<2:
            friction,mass=.90,1.
        self.domain = torch.tensor([roughness,0,friction,1.,mass],device=DEVICE).expand(worlds,5).clone()
        scene = {"roughness":roughness,"friction":friction,"terrain_seed":int(rng.integers(1_000_000,10_000_000))}
        host = kit.runner.scene(kit.asset, scene)
        if mass != 1.:
            host.body_mass[1:] *= mass
            host.body_inertia[1:] *= mass
            mj.mj_setConst(host,mj.MjData(host))
        assert sum(host.geom_type==mj.mjtGeom.mjGEOM_PLANE)==1
        self.body_ids=host.geom_bodyid.copy()
        self.expected_mu=float(friction)
        self.model = mjw.put_model(host)
        self.data = mjw.put_data(host,mj.MjData(host),nworld=worlds,nconmax=80,nccdmax=48,njmax=constraints)
        joints = host.actuator_trnid[:,0]
        self.qi = torch.as_tensor(host.jnt_qposadr[joints],device=DEVICE,dtype=torch.long)
        self.vi = torch.as_tensor(host.jnt_dofadr[joints],device=DEVICE,dtype=torch.long)
        self.torso = mj.mj_name2id(host,mj.mjtObj.mjOBJ_BODY,"torso_link")
        self.feet = [mj.mj_name2id(host,mj.mjtObj.mjOBJ_BODY,f"{side}_ankle_roll_link") for side in ("left","right")]
        self.q = wp.to_torch(self.data.qpos)
        self.v = wp.to_torch(self.data.qvel)
        self.up = wp.to_torch(self.data.xmat).reshape(worlds,-1,3,3)
        self.x = wp.to_torch(self.data.xpos)
        self.overflow = wp.to_torch(self.data.overflow)
        self.q_reset = wp.to_torch(self.model.qpos0)[0].clone()
        self.q_reset[:3] = torch.tensor(kit.c["reset"]["base_xyz_m"],device=DEVICE)
        self.q_reset[3:7] = torch.tensor(kit.c["reset"]["base_quaternion_wxyz"],device=DEVICE)
        self.q_reset[self.qi] = torch.as_tensor(kit.base,device=DEVICE,dtype=torch.float32)
        self.base = self.q_reset[self.qi].clone()
        self.target = self.base.repeat(worlds,1)
        self.previous = self.target.clone()
        self.gain = torch.ones(worlds, device=DEVICE)
        self.age = torch.zeros(worlds,device=DEVICE,dtype=torch.int32)
        self.dance = getattr(kit, "dance", None)
        if self.dance is not None:
            self.offset = torch.zeros(worlds,device=DEVICE,dtype=torch.long)
            self.tracking_sum = torch.zeros((),device=DEVICE)
        self.data_mask = wp.zeros(worlds,dtype=wp.bool,device="cuda:0")
        self.mask = wp.to_torch(self.data_mask)
        self.noise = torch.zeros(worlds,1,device=DEVICE)
        self.source_rows = torch.zeros((),dtype=torch.int64,device=DEVICE)
        self.overflow_total = torch.zeros((),dtype=torch.int64,device=DEVICE)
        self.steps = kit.repeat
        self.inputs = [self.data.qpos,self.data.qvel,
                       wp.array(host.jnt_qposadr[joints],dtype=wp.int32,device="cuda:0"),
                       wp.array(host.jnt_dofadr[joints],dtype=wp.int32,device="cuda:0"),
                       wp.array(kit.kp,dtype=wp.float32,device="cuda:0"),
                       wp.array(kit.kd,dtype=wp.float32,device="cuda:0"),
                       wp.from_torch(self.target),wp.from_torch(self.gain),self.data.ctrl]
        self.stage = dict(horizon=120, noise=.006, gain=.035, push=.065)
        self.mask.fill_(True)
        self.reset(self.mask)
        self.integrate()
        wp.synchronize()
        with wp.ScopedCapture(stream=wp.get_stream()) as scope:
            self.integrate()
        self.graph = scope.graph
        self.mask.fill_(True)
        self.reset(self.mask)

    def integrate(self):
        for _ in range(self.steps):
            wp.launch(joint_pd, (self.worlds, 23), inputs=self.inputs, device="cuda:0")
            mjw.step(self.model,self.data)


    def reset(self,mask):
        self.mask.copy_(mask)
        mjw.reset_data(self.model,self.data,self.data_mask)
        self.q.copy_(torch.where(mask[:,None],self.q_reset,self.q))
        self.v.masked_fill_(mask[:,None],0.)
        self.age.masked_fill_(mask,0)
        self.previous.copy_(torch.where(mask[:,None],self.base,self.previous))
