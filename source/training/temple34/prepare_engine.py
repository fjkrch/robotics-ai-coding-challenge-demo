"""Derive the Temple arena from the local Street 3302 code, preserving the source."""
from pathlib import Path
import shutil
out=Path(__file__).resolve().parent
src=out.parent/'foot8/stable_resume'
for name in ('feet.py','practice80.py','clip_starts.py'):
    shutil.copyfile(src/name,out/name)
engine=(src/'engine6.py').read_text()
engine=engine[:engine.index('class Actor(')]+engine[engine.index('@wp.kernel'):]
engine=engine.replace('from survival_curriculum import Brain, export, write_json, save_atomic','''import json
def write_json(path,data):
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(path)
def save_atomic(path,data):
    tmp=path.with_suffix(".pt.tmp")
    torch.save(data,tmp)
    tmp.replace(path)''')
engine=engine.replace('GPU simulation and TD3','GPU simulation and PPO')
(out/'engine6.py').write_text(engine)
arena=(src/'arena6.py').read_text().replace('%896','%self.kit.length').replace('math.pi/896','math.pi/self.kit.length')
# The published starts include an adjusted initial height. Sample those poses verbatim.
arena=arena.replace('        reward=torch.where(fail,-3.,reward)','''        # The 23 hinge anchors coincide with their body origins in the pinned G1.
        # Match world heights including the base. Do not feed ground truth to the actor.
        dz=(self.x[:,self.kit.height_ids,2]-self.kit.height_targets[tick]).abs()
        zscore=(1.-dz/.10).clamp(0.,1.).mean(1)
        swing_mask=(~expected).float()
        lift=(dz[:,[5,11]]*swing_mask).sum(1).clamp_max(.30)
        # Smooth absolute loss keeps providing a signal beyond the 10 cm scoring range.
        zcost=.95*(1.-zscore)+2.8*dz.clamp_max(.25).mean(1)+3.5*lift
        reward=reward-self.kit.height_weight*zcost
        self.last_zscore=zscore
        reward=torch.where(fail,-3.,reward)''')
arena=arena.replace('        self.cdf=weights.cumsum', '''        # Oversample the raised-foot window without losing coverage of other poses.
        weights=weights*(1.+1.50*(~k.stance[k.ticks[:limit]+k.begin]).any(1).float())
        self.cdf=weights.cumsum''')
arena=arena.replace('        pick=torch.where(self.rank%2==0,k.forced[self.rank%3],pick)', '''        # Mix fresh random samples, reference lift starts and the exact evaluator starts.
        elevated=k.lift_rows[torch.randint(len(k.lift_rows),(n,),device=DEVICE)]
        pick=torch.where(torch.rand(n,device=DEVICE)<k.lift_fraction,elevated,pick)
        pick=torch.where(self.rank%4==0,k.forced[self.rank%3],pick)''')
arena=arena.replace('strength=(.0,.09,.13,.22)[self.group]',"strength=(.0,.09,.13,.22)[self.group]*self.stage.get('severity',1.)")
assert '896' not in arena and 'self.last_zscore' in arena
(out/'arena6.py').write_text(arena)
# Keep the tested PPO update, friction verification and GAE from Street unchanged.
original=(src/'ppo6.py').read_text()
block=original[original.index('        batch=[]'):original.index('        kl=float(torch.stack(kls).mean())')]
block=block.replace("step==data['step']","step==stage_start").replace('            for t in range(24):','            zlog=[]\n            for t in range(24):')
block=block.replace('                batch.append','                zlog.append(torch.cat([a.last_zscore for a in arenas]).mean())\n                batch.append')
assert 'zlog.append' in block
train=(out/'training_template.txt').read_text().replace('        # PPO_BLOCK',block)
(out/'train.py').write_text(train)
