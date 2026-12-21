"""Contestant-only domain ablation with the installed evaluator. Does not use E01."""
from pathlib import Path
import argparse,json,sys,importlib.util
p=argparse.ArgumentParser()
p.add_argument('kit',type=Path)
p.add_argument('model',type=Path)
p.add_argument('out',type=Path)
a=p.parse_args()
folder=a.kit.resolve()
spec=importlib.util.spec_from_file_location("practice_runner",folder/'runner.py')
k=importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
c=k.verify_feature_contract(k.read(folder/'interface.json'))
test=k.read(folder/'practice.json')
r=test['round']
ref=k.read(folder/f'reference-{r}.json')
base,_,stress=test['scenarios']
fn=k.preflight(a.model,c)
groups=[('Baseline',[]),('Terrain',['roughness']),('Sensor noise',['noise_rad']),('Push',['push']),('Mass and inertia',['mass']),('Gain',['gain']),('Friction',['friction']),('Combined',['roughness','noise_rad','push','mass','gain','friction'])]
cases=[]
for label,fields in groups:
    sc=dict(base,label=label,terrain_seed=stress['terrain_seed'],domain_seed=stress['domain_seed'])
    for field in fields:sc[field]=stress[field]
    entries=k.run_environments(folder/'assets/unitree/g1_23dof.xml',c,ref,[sc],fn,1)[0]
    item=entries[0][0]
    cases.append(dict(condition=label,changed=fields,**item))
    print(r,label,item['technical'],sum(x['stop_reason']=='clip_complete' for x in item['starts']),flush=True)
k.write(a.out,dict(round=r,policy_sha256=k.sha(a.model),evaluator_sha256=k.sha(folder/'runner.py'),reference_sha256=k.sha(folder/f'reference-{r}.json'),practice_sha256=k.sha(folder/'practice.json'),source='Separate practice factors at public B levels, all other parameters at baseline',cases=cases))
