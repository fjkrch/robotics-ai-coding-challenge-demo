"""Retarget the Street balance network to Temple and measure 23 joint heights."""
from pathlib import Path
import numpy as np, json, hashlib, sys, onnx, mujoco as mj
from onnx import numpy_helper as nh
from practice80 import Practice,sha
from clip_starts import screen
import feet
def prepare():
    k=Practice(Path('kit'),'temple')
    k.ref=k.runner.read(k.root/'reference-R2.json')
    k.scenes=k.runner.read(k.root/'practice-R2.json')['scenarios']
    assert k.metadata['source_sha256']==k.ref['motion_sha256']
    assert np.array_equal(k.targets,k.ref['joints']) and k.length==1360
    assert np.array_equal(k.stance,k.ref['stance'])
    assert [s.get('offset',0) for s in k.runner.start_refs(k.ref)]==[0,332,680,1028]
    k.heading,k.initial_yaw,_=feet.heading_target(k)
    k.feet=feet.trajectory(k)[0]
    model=k.runner.scene(k.asset,k.scenes[0]); d=mj.MjData(model)
    ids=model.actuator_trnid[:,0]
    assert np.all(model.jnt_pos[ids]==0)
    k.links=model.jnt_bodyid[ids].copy()
    k.heights=np.zeros((k.length,23))
    k.gravity=np.zeros_like(k.heights)
    basez=np.full(k.length,k.c['reset']['base_xyz_m'][2],dtype=float)
    basez[k.begin:k.end]=k.motion[:,2]
    w=np.linspace(0,1,k.entry+2)[1:-1]
    w=w**3*(10+w*(-15+6*w))
    basez[k.stand:k.begin]+=w*(basez[k.begin]-basez[0])
    basez[k.end:k.end+k.entry]+=w[::-1]*(basez[k.end-1]-basez[0])
    for t,joint in enumerate(k.targets):
        # A free-base heading about vertical leaves all anchor heights unchanged.
        q=np.r_[0.,0.,basez[t],1.,0.,0.,0.,joint]
        if k.begin<=t<k.end:q=k.motion[t-k.begin].copy()
        else:
            up=np.array(k.ref['base_up'][t])
            tilt=np.r_[1+up[2],-up[1],up[0],0.]
            q[3:7]=tilt/np.linalg.norm(tilt)
        d.qpos[:]=q
        mj.mj_forward(model,d)
        k.heights[t]=d.xanchor[ids,2]
        assert np.allclose(k.heights[t],d.xpos[k.links,2])
        k.gravity[t]=d.qfrc_bias[6:]/np.array(k.kp)
    assert np.allclose(k.heights[:120],k.heights[0]) and np.allclose(k.heights[-120:],k.heights[-1])
    return k
def seed(k,path,leg=.015,waist=.58,arm=.975,gain=1.,clock=1.):
    original=Path('street-selected.onnx')
    assert sha(original)=='d2aa55fbd496e2f56509212fc3bf180da1d7174e230b97845bf4a8ecdf46a2db'
    net=onnx.load(original,load_external_data=False)
    n=k.length
    x=np.arange(n)
    theta=x*2*np.pi/n
    sine=np.stack((np.cos(theta),-np.sin(theta))).astype('f')
    cosine=np.stack((np.sin(theta),np.cos(theta))).astype('f')
    width=np.array([1/np.sin(2*np.pi/n)],dtype='f')
    scale=np.array(k.c['output']['scale'])
    mix=np.array([leg]*12+[waist]+[arm]*10)
    support=np.clip(np.minimum(x-115,n-116-x)/46.,0,1)
    support=support**2*(3-2*support)
    stride=(x*2*np.pi/24.)
    gait=np.column_stack((np.sin(stride),np.cos(stride)))*(.70+(clock-.70)*support[:,None])
    # Smoothly taper the inherited oscillator on each standing hold.
    ff=k.gravity+np.gradient(k.targets,axis=0)*40*(k.kd/k.kp+.013)
    command=(k.targets-np.array(k.c['default_joint_pos'])+ff*gain)/scale
    y=np.column_stack((gait,command*mix))
    H=np.maximum(0,cosine.T@cosine-np.abs(cosine.T@sine)*width)
    # Near-identity circular interpolation. Two residual corrections suffice.
    B=y.copy()
    for _ in range(2):B+=y-H@B
    assert np.abs(H@B-y).max()<1.e-4
    arr=dict(sin_xy=sine,cos_xy=cosine,basis_width=width,inner_clock=B[:,:2],fit=B[:,2:],retained=1-mix)
    for item in net.graph.initializer:
        if item.name in arr:item.CopyFrom(nh.from_array(np.asarray(arr[item.name],dtype='f'),item.name))
    onnx.save(net,path)
def evaluate(k,path,extra=False):
    fn=k.runner.preflight(path,k.c)
    cases=k.scenes
    if extra:
        cases=[dict(s,domain_seed=764002+i,terrain_seed=829936+i) for i,s in enumerate(cases[1:])]
    # Same evaluator as the practice kit. Retain the body positions on every
    # start here to measure height without changing its grading code.
    rows=[]; scores=[]; height_data=[]; per_joint=[]; frames=None
    for sc in cases:
        pieces=[]
        for sub in k.runner.start_refs(k.ref):
            item,xyz,_,_=k.runner.rollout(k.asset,k.c,sub,sc,fn,render=True)
            offset=sub.get('offset',0)
            pieces.append(dict(item,start_tick=offset))
            if frames is None:frames=np.asarray(xyz)
            begin=max(k.begin,offset)
            end=min(k.end,offset+len(xyz))
            window=np.asarray(xyz)[begin-offset:end-offset,k.links,2] if end>begin else np.empty((0,23))
            miss=np.abs(window-k.heights[begin:max(begin,end)])
            per=np.maximum(0,1-miss/.10).sum(axis=0)*100/(k.end-begin)
            per_joint.append(per)
            scores.append(float(np.mean(per)))
            height_data.append(dict(environment=sc['label'],start=offset,score=round(scores[-1],4),
                               measured_frames=len(window),expected_frames=k.end-begin))
        rows.append(k.runner.rollup(pieces))
    starts=[s for e in rows for s in e['starts']]
    n=len(frames)
    z=frames[:,k.links,2]
    sl=slice(k.begin,min(k.end,n))
    dif=np.abs(z[sl]-k.heights[:n][sl])*100.
    err=dif.mean(0) if len(dif) else np.full(23,100.)
    pairs=err[[5,11]]
    target_all=k.heights[k.begin:k.end][:,[5,11]]
    lift_mask=~np.asarray(k.ref['stance'],bool)[k.begin:k.end]
    visible=lift_mask[:len(dif)]
    swing_z=dif[:,[5,11]][visible] if len(dif) else np.empty(0)
    lift_score=float(100*np.maximum(0,1-swing_z/30.).sum()/max(1,lift_mask.sum()))
    peaks=np.max(z[sl][:,[5,11]],axis=0) if len(dif) else np.zeros(2)
    return dict(technical=round(np.mean([e['technical'] for e in rows]).item(),5),
        swing_height_score=lift_score,peak_error_cm=float(100*np.abs(peaks-target_all.max(0)).mean()),
        complete=sum(s['stop_reason']=='clip_complete' for s in starts),count=len(starts),
        standing_complete=sum(e['starts'][0]['stop_reason']=='clip_complete' for e in rows),
        flat_frames=n,tracked_frames=len(dif),height_cm=float(err.mean()),ankle_z_cm=float(pairs.mean()),
        height_score=float(np.mean(scores)),height_per_start=height_data,
        height_score_per_joint=dict(zip(k.c['joint_order'],np.mean(per_joint,axis=0).round(3).tolist())),
        flat_ankle_peak_cm=(np.max(z[sl][:,[5,11]],axis=0)*100).round(3).tolist() if len(dif) else [],
        reference_ankle_peak_cm=(np.max(k.heights[k.begin:k.end][:,[5,11]],axis=0)*100).round(3).tolist(),
        height_by_joint_cm=dict(zip(k.c['joint_order'],err.round(4).tolist())),
        scenarios=[dict(label=sc['label'],score=row['technical'],metrics=row['metrics'],finished=[s['completed_frames'] for s in row['starts']],stop=[s['stop_reason'] for s in row['starts']]) for row,sc in zip(rows,cases)])
def ranking(r):
    return (r['standing_complete'],r['complete'],r['flat_frames'],r['technical']-.65*r['height_cm']-.30*r['ankle_z_cm'])
if __name__=='__main__':
    import time
    k=prepare()
    idx,p,v,stats=screen(k)
    print('Screen',stats,[int(a['tick']-k.begin) in idx for a in k.ref['pose_starts']],flush=True)
    print('Foot peak heights cm',k.heights[:,[5,11]].max(0)*100,flush=True)
    seed(k,Path('temple-start.onnx'))
    t=time.time();r=evaluate(k,Path('temple-start.onnx'))
    print('Initial validation seconds',round(time.time()-t,2),json.dumps(r),flush=True)
    Path('initial.json').write_text(json.dumps(r,indent=2))
