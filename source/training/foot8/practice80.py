"""Contestant-only reference and free-base checks, no organizer settings."""
from pathlib import Path
import numpy as np
import json, sys, importlib.util, hashlib
import mujoco as mj

CLIPS={"street":("refined-dancer","1995415925",432),"temple":("temple-from-start","521952981",780)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Practice:
    def __init__(self,root,name):
        self.root=Path(root)
        spec=importlib.util.spec_from_file_location("public_runner",self.root/"runner.py")
        self.runner=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.runner)
        self.c=c=self.runner.verify_feature_contract(self.runner.read(self.root/"interface.json"))
        self.asset=self.root/"assets/unitree/g1_23dof.xml"
        assert sha(self.asset)==c["robot_sha256"]
        self.kp,self.kd=np.array(c["kp"]),np.array(c["kd"])
        self.hz=hz=c["control_hz"]
        self.repeat=c["physics_hz"]//hz
        self.base=np.array(c["reset"]["joint_rad"])
        folder,stock,frames=CLIPS[name]
        source=Path(folder)/"g1_23dof_motion.npz"
        with np.load(source,allow_pickle=False) as f:
            assert f["actuator_names"].tolist()==c["joint_order"] and f["qpos"].shape==(frames,30)
            assert np.allclose(f["angles_rad"],f["qpos"][:,7:]) and int(f['fps'])==30
            grid=np.arange(round(frames*hz/30))*30/hz
            motion=np.stack([np.interp(grid,np.arange(frames),x) for x in f["qpos"].T],axis=1)
            holds=f["stance_ranges"]
        motion[:,3:7]/=np.linalg.norm(motion[:,3:7],axis=1,keepdims=True)
        self.motion=motion
        n=len(grid)
        self.stand=3*hz
        self.entry=hz
        self.begin=self.stand+self.entry
        self.end=self.begin+n
        self.length=self.end+self.entry+self.stand
        ref=np.tile(self.base,(self.length,1))
        ref[self.begin:self.end]=motion[:,7:]
        w=np.linspace(0,1,self.entry+2)[1:-1,None]
        w=w**3*(10+w*(-15+6*w))
        ref[self.stand:self.begin]+=w*(motion[0,7:]-self.base)
        ref[self.end:self.end+self.entry]+=w[::-1]*(motion[-1,7:]-self.base)
        lo,hi=np.array(c['output']['joint_limits']).T
        assert np.isfinite(ref).all() and (ref>=lo-1e-6).all() and (ref<=hi+1e-6).all()
        assert (ref[:self.stand]==self.base).all() and (ref[-self.stand:]==self.base).all()
        stance=np.ones((len(ref),2),bool)
        stance[self.begin:self.end]=False
        for foot,a,b in holds:
            stance[self.begin:self.end,foot] |= (grid>=a)&(grid<b)
        self.targets=ref
        self.stance=stance
        self.ref=dict(joints=ref.tolist(),stance=stance.tolist(),fps=hz,joint_order=c["joint_order"],round="R1",label=name+" practice only")
        self.metadata=dict(clip=name,video="AdobeStock_"+stock+".mov",source=str(source),source_sha256=sha(source),
            frames=frames,control_hz=hz,control_frames=len(ref),total_seconds=len(ref)/hz,hold_seconds_each=3,
            smooth_transition_seconds_each=1,original_seconds=n/hz,clip_range_ticks_half_open=[self.begin,self.end],
            original_all_frames_retained=True, robot_sha256=sha(self.asset),runner_sha256=sha(self.root/"runner.py"))

CONDITIONS=("flat","rough","push","sensor","physics","combined")
def scenarios(seed, repeats):
    # Matched public practice perturbations. All magnitudes here are experimental.
    for i in range(repeats):
        rng=np.random.default_rng(seed+i)
        rough=rng.uniform(.003,.010)
        noise=rng.uniform(.005,.012)
        mass=rng.uniform(.94,1.06)
        gain=rng.uniform(.92,1.08)
        friction=rng.uniform(.72,1.07)
        angle=rng.uniform(-np.pi,np.pi)
        impulse=(rng.uniform(.09,.18)*np.array([np.cos(angle),np.sin(angle)])).tolist()
        for label in CONDITIONS:
            if i and label=="flat": continue
            phys=label in ("physics","combined")
            yield dict(label=label,trial=i,terrain_seed=seed+1000+i,domain_seed=seed+2000+i,
                roughness=float(rough if label in ("rough","combined") else 0.),
                noise_rad=float(noise if label in ("sensor","combined") else 0.),
                push_xy_m_s=impulse if label in ("push","combined") else [0.,0.],
                mass=float(mass if phys else 1.),gain=float(gain if phys else 1.),friction=float(friction if phys else .9))

def test(k,sc,infer=None,pose_tick=None,limit=None,model=None):
    m=k.runner.scene(k.asset,sc) if model is None else model
    if model is None and sc["mass"]!=1.:
        m.body_mass[1:]*=sc["mass"]
        m.body_inertia[1:]*=sc["mass"]
        mj.mj_setConst(m,mj.MjData(m))
    d=mj.MjData(m)
    ids=m.actuator_trnid[:,0]; qi=m.jnt_qposadr[ids]; vi=m.jnt_dofadr[ids]
    d.qpos[:3]=k.c["reset"]["base_xyz_m"];d.qpos[3:7]=k.c["reset"]["base_quaternion_wxyz"]
    d.qpos[qi]=k.base
    start=0
    if pose_tick is not None:
        start=k.begin+pose_tick
        d.qpos[:]=k.motion[pose_tick]
        d.qpos[:2]=0.
    rng=np.random.default_rng(sc["domain_seed"])
    mj.mj_forward(m,d)
    torso=m.body("torso_link").id
    peak=0.; pushes=0; average=0.; valid=0; drift=0.
    status="complete"
    seq=k.targets[start:start+limit if limit else None]
    prev=np.zeros(23)
    for t,j in enumerate(seq):
        if t%100==10 and any(sc['push_xy_m_s']):
            d.qvel[:2]+=np.array(sc['push_xy_m_s'])*(-1)**pushes
            pushes+=1
        if infer is None:act=j
        else:
            obs=k.runner.observation(d,qi,vi,rng,sc["noise_rad"],prev,t)
            prev=infer(obs)
            act=k.runner.targets(k.c,prev)
        for _ in range(k.repeat):
            d.ctrl[:]=sc["gain"]*(k.kp*(act-d.qpos[qi])-k.kd*d.qvel[vi])
            mj.mj_step(m,d)
        peak=max(peak,float(np.max(abs(d.qvel[vi]))))
        if not np.isfinite(d.qpos).all():
            status="nonfinite";break
        if d.qpos[2]<.42 or d.xmat[torso,8]<.45:
            status="lost_balance";break
        valid+=1
        average+=float(abs(d.qpos[qi]-j).mean())
        drift=max(drift,float(np.linalg.norm(d.qpos[:2]))) if t<k.stand else drift
    return dict(condition=sc["label"],trial=sc["trial"],start_tick=start,status=status,valid_ticks=valid,
        valid_seconds=valid/k.hz,requested_ticks=len(seq),opening_survived=(valid>=k.stand if start==0 else None),
        reached_dance=(valid>k.begin if start==0 else None),peak_joint_speed_rad_s=round(peak,2),
        mean_joint_error_rad=round(average/max(1,valid),5),pushes_delivered=pushes,initial_xy_drift_m=round(drift,4))

def assess(k,infer,seed,repeats):
    rows=[test(k,s,infer) for s in scenarios(seed,repeats)]
    table={}
    for label in CONDITIONS:
        cases=[r for r in rows if r["condition"]==label]
        table[label]=dict(cases=len(cases),mean_seconds=round(float(np.mean([r['valid_seconds'] for r in cases])),3),
            opening_pass=sum(r["opening_survived"] for r in cases),dance_reached=sum(r["reached_dance"] for r in cases),
            complete=sum(r["status"]=="complete" for r in cases),pushes=sum(r["pushes_delivered"] for r in cases))
    return dict(table=table,details=rows)

if __name__=="__main__":
    root=Path(sys.argv[1])
    out=Path("clip-practice")
    out.mkdir(exist_ok=True)
    prior=Path(sys.argv[2])
    seed=824167
    for name in CLIPS:
        k=Practice(root,name)
        print(k.metadata)
        result=dict(reference=k.metadata,conditions=list(scenarios(seed,3)),prior_sha256=sha(prior),
            notes="Simulated contestant baseline. Timed targets use no sensors or learned weights. Frozen previous policy is a separate comparison. Valid time excludes the falling tick. Sensor-only changes cannot affect timed targets.")
        for key,fn in [("no_learning_direct_targets",None),("previous_custom_frozen",k.runner.preflight(prior,k.c))]:
            r=assess(k,fn,seed,3)
            result[key]=r
            print(name,key,r["table"],flush=True)
        flat=next(scenarios(seed,1))
        model=k.runner.scene(k.asset,flat)
        probes=[test(k,flat,pose_tick=int(i),limit=120,model=model) for i in np.linspace(0,len(k.motion)-1,12)]
        result["untrained_from_12_clip_poses_flat"]=probes
        print("clip pose timing",name,[t["valid_seconds"] for t in probes],flush=True)
        (out/(name+"-before.json")).write_text(json.dumps(result,indent=2)+"\n")
        (out/(name+"-reference.json")).write_text(json.dumps(k.ref)+"\n")
