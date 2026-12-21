"""Offline trace collection. Single rollout per worker at a time. No portal access."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, hashlib, math, os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np, mujoco as mj
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if sha(HERE/'v8_reference.py')!='b12ddd22945724b94d7716f082749b2ab1f8c9e906d530fc68ec7c3610b56471':
 raise RuntimeError('The reference runner changed.')
import v8_reference as v8
_cache={}
def read_inputs(root,r):
 root=Path(root)
 kit=root/'kit'
 c=v8.verify_feature_contract(v8.read(kit/'interface.json'))
 ref=v8.read(kit/f'reference-{r}.json')
 asset=Path(os.environ.get('STRICT_ROBOT','/opt/humanoid-dance/release/assets/unitree/g1_23dof.xml'))
 suite=kit/('practice.json' if r=='R1' else 'practice-R2.json')
 stamp=v8.read(HERE/'inputs.json')
 for f in (kit/'interface.json',kit/f'reference-{r}.json',suite,asset):
  if sha(f)!=stamp[f.name]:raise ValueError('Input differs from the frozen practice version: '+f.name)
 if ref['round']!=r or sha(asset)!=c['robot_sha256']:raise ValueError('Wrong robot or routine')
 return c,ref,asset,v8.read(suite)['scenarios']
def task(job):
 root,r,policy,out,tag,scene,start=job
 key=(str(root),r,str(policy))
 if key not in _cache:
  _cache.clear()
  c,ref,asset,_=read_inputs(root,r)
  _cache[key]=(c,ref,asset,v8.preflight(policy,c))
 c,ref,asset,engine=_cache[key]
 sub=list(v8.start_refs(ref))[start]
 sequence=[];delay=int(scene['latency'])
 samples=[]
 rng=np.random.default_rng(scene['domain_seed']+sub.get('offset',0)+29093)
 bias=rng.uniform(-scene['gyro_bias'],scene['gyro_bias'],3).astype(np.float32)
 def infer(obs):
  if not delay and not np.any(bias):return engine(obs)
  # Keep the command, phase and last command current. Delay only measured signals.
  current=obs.copy();samples.append(obs.copy())
  if len(samples)>delay+1:samples.pop(0)
  current[:,:6]=samples[0][:,:6];current[:,11:57]=samples[0][:,11:57]
  current[0,:3]+=bias
  return engine(current)
 step=mj.mj_step
 count=0
 def observe(m,d):
  nonlocal count
  step(m,d);count+=1
  if count%10==0:sequence.append(d.qpos.copy())
 # This adapter runs in an isolated worker. No changes to control or integration.
 mj.mj_step=observe
 try:score,_,_,raw=v8.rollout(asset,c,sub,scene,infer,False)
 finally:mj.mj_step=step
 done=score['completed_frames']
 if done!=len(raw) or len(sequence)!=score['policy_inferences']:raise ValueError('Trace length mismatch')
 filename=Path(out)/f'{tag}-{start}.npz'
 arrays=dict(q=np.array(sequence[:done],dtype=float).reshape(-1,30),
  stance=np.array([a['actual_stance'] for a in raw],bool).reshape(-1,2),
  speed=np.array([a['mean_contact_point_speed_m_s'] for a in raw],float).reshape(-1,2))
 record=dict(id=filename.stem,round=r,model=sha(policy),scene=scene,start=start,offset=sub.get('offset',0),v8=score)
 np.savez(filename,meta=json.dumps(record),**arrays)
 return filename
def frame_geometry(m,q):
 d=mj.MjData(m)
 names=['left_ankle_roll_link','right_ankle_roll_link','left_wrist_roll_rubber_hand','right_wrist_roll_rubber_hand','torso_link']
 ids=[m.body(s).id for s in names]
 track=[]
 for frame in q:
  d.qpos[:]=frame
  mj.mj_fwdPosition(m,d)
  track.append(d.xpos[ids].copy())
 x=np.array(track).reshape(-1,5,3)
 return x[:,1]-x[:,0], x[:,2:4]-x[:,4:5]
VERSION='g1-strict-preview-01'
WEIGHTS=dict(joints=30,feet=10,wrists=5,completion=10,velocity=6,smoothness=4,tilt=15,contact=10,slip=10)
HALF=dict(joints=9.,feet=.08,wrists=.08,velocity=.65,smoothness=.40,tilt=8.,slip=.05)
def credit(x,key):
    return 1/(1+np.square(np.asarray(x,dtype=float)/HALF[key]))
def rms(x):
    return np.sqrt(np.mean(np.square(x),axis=-1))
def score_errors(err,foot_err,wrist_err,tilt,actual,stance,speed,active):
    # Input rows represent completed frames only. All denominators include missed frames.
    done=len(err)
    n=len(stance)
    if n<1 or done>n:raise ValueError('Invalid duration')
    if not all(np.all(np.isfinite(x)) for x in (err,foot_err,wrist_err,tilt,speed)):
        raise ValueError('Non-finite measurement')
    if np.any(speed<0):raise ValueError('Negative slip speed')
    if err.shape!=(done,23) or actual.shape!=(done,2) or stance.shape!=(n,2) or speed.shape!=(done,2) or active.shape!=(n,):
        raise ValueError('Invalid telemetry dimensions')
    dyn=active[:done]
    if len(foot_err)!=sum(dyn) or wrist_err.shape!=(sum(dyn),2) or len(tilt)!=done:
        raise ValueError('Measurements do not match the active dance window')
    w=np.where(active,1.,.25)
    def mean(x,weights=w):
        return float(weights[:len(x)]@x/weights.sum()) if weights.sum() else 0.
    def avg_motion(x):
        return float(np.sum(x)/max(1,active.sum()))
    delta=np.diff(err,axis=0)*40.
    jerk_proxy=np.diff(delta,axis=0)
    e=np.rad2deg(rms(err))
    hit=actual==stance[:done]
    # Use macro recall. Both feet staying down must not earn nearly all the contact points.
    recalls=[]
    for expected in (True,False):
        mask=stance==expected
        if mask.any():
            denom=(mask*w[:,None]).sum()
            recalls.append(float((hit*mask[:done]*w[:done,None]).sum()/denom))
    supported=actual & stance[:done]
    slip=(supported*credit(speed,'slip')*w[:done,None]).sum()/max(1e-12,(stance*w[:,None]).sum())
    fractions=dict(
        joints=mean(credit(e,'joints')),
        feet=avg_motion(credit(foot_err,'feet')),
        wrists=avg_motion(credit(wrist_err,'wrists').mean(1)),
        completion=done/n,
        velocity=mean(credit(rms(delta),'velocity'),w[1:]),
        smoothness=mean(credit(rms(jerk_proxy),'smoothness'),w[2:]),
        tilt=mean(credit(tilt,'tilt')),
        contact=float(np.mean(recalls)),slip=float(slip))
    if any(not (0<=x<=1.0000001) for x in fractions.values()):raise ArithmeticError(fractions)
    pts={key:round(fractions[key]*weight,8) for key,weight in WEIGHTS.items()}
    return round(sum(pts.values()),7),pts

class Rubric:
    def __init__(self,root,r):
        self.r=r
        c,ref,asset,public=read_inputs(root,r)
        self.m=v8.scene(asset,public[0])
        self.sub=list(v8.start_refs(ref))
        with np.load(HERE/f'geometry-{r}.npz',allow_pickle=False) as data:
            self.foot=data['foot']
            self.wrists=data['wrists']
            self.align=data['align']
            self.up=data['up']
            self.begin=int(data['start'])
            self.end=int(data['end'])
        if [self.begin,self.end]!=ref['dance_ticks'] or not np.allclose(self.up,ref['base_up']):
            raise ValueError('Geometry belongs to a different reference')
    def measure(self,q,actual,speed,j):
        s=self.sub[j]
        start=s.get('offset',0)
        n=len(s['joints'])
        done=len(q)
        idx=np.arange(n)+start
        active=(idx>=self.begin)&(idx<self.end)
        used=active[:done]
        refidx=idx[:done][used]-self.begin
        # Standing starts face forward. Alternate pose resets preserve the capture yaw.
        # Apply one fixed rotation to the reference. Do not follow subsequent robot drift.
        basis=self.align if start==0 else np.eye(3)
        foot,wrists=frame_geometry(self.m,q[used])
        foot_err=np.linalg.norm(foot-self.foot[refidx]@basis.T,axis=1)
        wrist_err=np.linalg.norm(wrists-self.wrists[refidx]@basis.T,axis=2)
        w,x,y,z=(q[:,3:7]/np.linalg.norm(q[:,3:7],axis=1,keepdims=True)).T
        up=np.column_stack((2*(x*z+w*y),2*(y*z-w*x),1.-2*(x*x+y*y)))
        dot=np.sum(up*(self.up[idx[:done]]@basis.T),axis=1)
        tilt=np.rad2deg(np.arccos(dot.clip(-1.,1.)))
        err=q[:,7:]-np.array(s['joints'])[:done]
        score,pts=score_errors(err,foot_err,wrist_err,tilt,actual,np.array(s['stance'],bool),speed,active)
        return score,pts,(float(foot_err.mean()*100) if len(foot_err) else None)
    def one(self,file):
        with np.load(file,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            j=meta['start']
            baseline=meta['v8']
            if self.r!=meta['round'] or meta['offset']!=self.sub[j].get('offset',0) or baseline['completed_frames']!=len(z['q']) or baseline['total_frames']!=len(self.sub[j]['joints']):
                raise ValueError('Trace/reference mismatch')
            score,pts,dist=self.measure(z['q'],z['stance'],z['speed'],j)
        return dict(trial=meta['id'],tier=meta['scene']['tier'],start=meta['offset']/40,original=baseline['technical'],preview=score,
                    completed=baseline['completed_frames'],frames=baseline['total_frames'],stop=baseline['stop_reason'],
                    foot_cm=None if dist is None else round(dist,3),**pts)

if __name__=='__main__':
    config=json.loads((HERE/'cases.json').read_bytes())
    cases=config['scenes']
    model=HERE/'policy.onnx'
    out=Path('/mnt/hd-out')
    rub=Rubric(HERE,'R1')
    rows=[]
    for env,scene in enumerate(cases):
        for start in range(4):
            f=task((HERE,'R1',model,out,str(env),scene,start))
            row=rub.one(f)
            rows.append(row)
            f.unlink()
    (out/'points.json').write_text(json.dumps(dict(round='R1',version='strict-r1-01',
        model=sha(model),suite=sha(HERE/'cases.json'),rows=rows),allow_nan=False))
