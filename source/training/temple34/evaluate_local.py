from pathlib import Path
import os, json, hashlib, datetime, concurrent.futures, sys
import numpy as np, mujoco as mj, onnxruntime as ort
import temple
dest=Path(os.environ["TEMPLE_DEST"])
ev=dest/'Evaluation'
ev.mkdir(exist_ok=True)
def test(task):
    label,extra=task
    name=label+('-extra' if extra else '-standard')
    p=next(dest.glob('Temple-R2-'+label+'-step-*.onnx'))
    k=temple.prepare()
    runner=k.runner
    orig=runner.rollout
    step=mj.mj_step
    tracks={}
    rows=[]
    def record(asset,c,sub,scene,fn,render=False):
        q=[]; counter=0
        def save(model,data):
            nonlocal counter
            step(model,data)
            counter+=1
            if counter%k.repeat==0:q.append(data.qpos.copy())
        try:
            mj.mj_step=save
            out=orig(asset,c,sub,scene,fn,render)
        finally:mj.mj_step=step
        item=out[0]
        assert len(q)==len(out[1])==item['policy_inferences']
        key='track_'+str(len(rows))
        tracks[key]=np.array(q)
        rows.append(dict(start_tick=sub.get('offset',0),condition=scene,track=key,**item))
        return out
    runner.rollout=record
    r=temple.evaluate(k,p,extra)
    r.update(runs=rows,model=p.name,sha256=temple.sha(p),suite=name,checked_ict=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(),versions={'mujoco':mj.__version__,'onnxruntime':ort.__version__,'numpy':np.__version__})
    if extra:
        for field in ('flat_frames','flat_ankle_peak_cm'):
            r[field.replace('flat','extra_A')]=r.pop(field)
    (ev/(name+'.json')).write_text(json.dumps(r,indent=2))
    np.savez_compressed('tracks/'+name+'.npz',**tracks)
    print(name, r['technical'],r['complete'],r['count'],r['height_score'], [(t['condition']['label'],t['start_tick'],t['completed_frames']) for t in rows if t['stop_reason']!='clip_complete'],flush=True)
if __name__=='__main__':
    Path('tracks').mkdir(exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        list(pool.map(test,[(n,e) for n in ('selected','latest') for e in (False,True)]))
