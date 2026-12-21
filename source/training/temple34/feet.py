"""Measure foot placement in the pelvis heading frame, independently of ground slip."""
import numpy as np, mujoco as mj
def local(q,feet):
    w,x,y,z=q[3:7]
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c,s=np.cos(yaw),np.sin(yaw)
    return (feet-q[:3])@np.array([[c,-s,0],[s,c,0],[0,0,1]])
def trajectory(k):
    m=k.runner.scene(k.asset,dict(terrain_seed=0,roughness=0))
    d=mj.MjData(m)
    ids=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
    def pos(q):
        d.qpos[:]=q
        mj.mj_forward(m,d)
        return local(q,d.xpos[ids])
    neutral=pos(np.r_[k.c['reset']['base_xyz_m'],k.c['reset']['base_quaternion_wxyz'],k.base])
    out=np.tile(neutral,(k.length,1,1))
    out[k.begin:k.end]=np.array([pos(q) for q in k.motion])
    r=np.linspace(0,1,k.entry+2)[1:-1,None,None]
    r=r**3*(10+r*(-15+6*r))
    out[k.stand:k.begin]+=r*(out[k.begin]-neutral)
    out[k.end:k.end+k.entry]+=r[::-1]*(out[k.end-1]-neutral)
    return out,ids
def heading_target(k):
    m=k.runner.scene(k.asset,dict(terrain_seed=0,roughness=0))
    d=mj.MjData(m)
    ids=[m.body(x).id for x in ('pelvis','torso_link','left_ankle_roll_link','right_ankle_roll_link')]
    full=np.zeros((k.length,4))
    for i,q in enumerate(k.motion):
        d.qpos[:]=q
        mj.mj_forward(m,d)
        full[i+k.begin]=np.arctan2(d.xmat[ids,3],d.xmat[ids,0])
    yaw0=full[k.begin,0]
    full[k.begin:k.end]=np.unwrap(full[k.begin:k.end],axis=0)-yaw0
    w=np.linspace(0,1,k.entry+2)[1:-1,None]
    w=w**3*(10+w*(-15+6*w))
    full[k.stand:k.begin]=w*full[k.begin]
    full[k.end:k.end+k.entry]=w[::-1]*full[k.end-1]
    return full,float(yaw0),ids
def measure(k,fn,save=None):
    target,ids=trajectory(k)
    sc=k.runner.read(k.root/'practice.json')['scenarios'][0]
    m=k.runner.scene(k.asset,sc)
    d=mj.MjData(m)
    d.qpos[:]=np.r_[k.c['reset']['base_xyz_m'],k.c['reset']['base_quaternion_wxyz'],k.base]
    mj.mj_forward(m,d)
    prev=np.zeros(23); rng=np.random.default_rng(sc['domain_seed'])
    qi=m.jnt_qposadr[m.actuator_trnid[:,0]];vi=m.jnt_dofadr[m.actuator_trnid[:,0]]
    heading,initial,body=heading_target(k)
    sim=[]; legs=[]; xy=[]; directions=[]
    for t in range(k.length):
        prev=fn(k.runner.observation(d,qi,vi,rng,0.,prev,t))
        action=k.runner.targets(k.c,prev)
        for _ in range(k.repeat):
            d.ctrl[:]=k.kp*(action-d.qpos[qi])-k.kd*d.qvel[vi]
            mj.mj_step(m,d)
        mj.mj_forward(m,d)
        if d.qpos[2]<.42 or d.xmat[m.body('torso_link').id,8]<.45:return dict(foot_cm=100.,complete=False)
        directions.append(np.arctan2(d.xmat[body,3],d.xmat[body,0]))
        sim.append(local(d.qpos,d.xpos[ids]))
        legs.append(d.qpos[qi][:12]);xy.append(d.qpos[:2].copy())
    sl=slice(k.begin,k.end)
    a,b=np.array(sim)[sl],target[sl]
    e=100*np.linalg.norm(a-b,axis=2)
    legs=np.array(legs)[sl];ref=k.targets[sl,:12]
    direction=np.asarray(directions)
    yaw_error=np.rad2deg(np.abs(np.arctan2(np.sin(direction-heading),np.cos(direction-heading))))[sl].mean(0)
    if save: np.savez_compressed(save,measured_yaw=direction,reference_yaw=heading,actual=a,target=b,legs=legs,ref=ref,xy=xy)
    return dict(heading_mae_deg=yaw_error.tolist(),foot_yaw_deg=float(yaw_error[2:].mean()),foot_cm=float(e.mean()),complete=True,left_right_cm=e.mean(0).tolist(),
        horizontal_cm=float(100*np.linalg.norm((a-b)[:,:,:2],axis=2).mean()),
        vertical_cm=float(100*np.abs((a-b)[:,:,2]).mean()),max_drift_cm=float(100*np.linalg.norm(xy,axis=1).max()),
        width_cm=[float(100*np.abs(x[:,0,1]-x[:,1,1]).mean()) for x in (a,b)],
        knee_degrees=[np.rad2deg(x[:,[3,9]].mean(0)).tolist() for x in (legs,ref)],
        leg_mae_deg=np.rad2deg(np.abs(legs-ref).mean(0)).tolist())
if __name__=='__main__':
    from practice80 import *
    k=Practice(sys.argv[1],'street')
    print(json.dumps(measure(k,k.runner.preflight(Path(sys.argv[2]),k.c),sys.argv[3])))
