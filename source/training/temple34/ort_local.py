from pathlib import Path
import os,numpy as np,json,hashlib,sys,onnxruntime as ort, concurrent.futures
from practice80 import Practice,sha
dest=Path(os.environ['TEMPLE_DEST']);ev=dest/'Evaluation'
def verify(label):
 p=next(dest.glob('Temple-R2-'+label+'-step-*.onnx'))
 k=Practice(Path('kit'),'temple')
 r=k.runner
 def options():
  opt=ort.SessionOptions()
  opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
  opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
  opt.log_severity_level=4
  return opt
 so=options()
 provider=['CPUExecutionProvider']
 so.optimized_model_filepath=str(p.with_suffix('.ort'))
 so.add_session_config_entry('session.save_model_format','ORT')
 session=ort.InferenceSession(str(p),so,providers=provider)
 actual=ort.InferenceSession(str(p.with_suffix('.ort')),options(),providers=provider)
 assert actual.get_inputs()[0].name=='obs' and actual.get_inputs()[0].shape==[1,80] and actual.get_outputs()[0].shape==[1,23]
 largest=0.;calls=0
 def infer(x):
  nonlocal largest,calls
  a=actual.run(['actions'],{'obs':x})[0]
  b=session.run(['actions'],{'obs':x})[0]
  assert np.isfinite(a).all() and np.max(abs(a))<=50. and np.array_equal(a,b)
  largest=max(largest,float(np.max(abs(a-b))))
  calls+=1
  return a[0]
 reference=r.read(k.root/'reference-R2.json')
 matches=[]
 for suite in ['standard','extra']:
  report=json.loads((ev/f'{label}-{suite}.json').read_text())
  tracks=np.load('tracks/'+label+'-'+suite+'.npz')
  assert sha(p)==report['sha256']
  for row in report['runs']:
   sub=next(s for s in r.start_refs(reference) if s.get('offset',0)==row['start_tick'])
   result=r.rollout(k.asset,k.c,sub,row['condition'],infer)[0]
   assert all(row[key]==value for key,value in result.items())
   q=tracks[row['track']]
   xy=np.linalg.norm(q[:,:2]-q[0,:2],axis=1)
   matches.append(dict(suite=suite,environment=row['condition']['label'],start_tick=row['start_tick'],technical=result['technical'],matched=True,stop_reason=result['stop_reason'],max_displacement_m=round(float(xy.max()),4),end_displacement_m=round(float(xy[-1]),4)))
 parity=dict(onnx_sha256=sha(p),ort_sha256=sha(p.with_suffix('.ort')),runtime=ort.__version__,platform='WSL Ubuntu x86-64, CPUExecutionProvider, ORT_DISABLE_ALL',matched_rollouts=len(matches),matched_actions=calls,max_abs_action_difference=largest,runs=matches)
 (ev/f'{label}-runtime.json').write_text(json.dumps(parity,indent=2))
 print(label,len(matches),calls,largest,[(x['suite'],x['environment'],x['max_displacement_m']) for x in matches if x['start_tick']==0],flush=True)
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(2) as pool:list(pool.map(verify,['selected','latest']))
