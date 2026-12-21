"""Fine-tune awsdkk Velocity on one private contestant practice clip using PPO."""
from arena6 import *
import onnx,os,sys
from zipfile import ZipFile,ZIP_DEFLATED
import feet
root=Path(__file__).resolve().parent.parent
pre=root/'parent.onnx'
assert sha(pre)=='51c57635b1465dfefb0032d26bfc199f8469da1e0edeb2ade5a47f29e4f8fe99'
src=load(pre,load_external_data=False)
def mlp(inp,out):
    return nn.Sequential(nn.Linear(inp,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,out)).cuda()
def main(cfg):
    out=cfg.out
    out.mkdir(mode=0o700)
    log=(out/"progress.jsonl").open("a",buffering=1)
    def event(name,**data):
        row=json.dumps(dict(event=name,elapsed=round(time.time()-cfg.origin,1),**data),allow_nan=False)
        print(row,flush=True);log.write(row+"\n")
    def ict(t):return datetime.fromtimestamp(t,timezone(timedelta(hours=7))).isoformat(timespec='seconds')
    k=Practice(cfg.kit,'street')
    reference=k.runner.read(k.root/'reference-R1.json')
    assert np.allclose(k.targets,reference['joints'])
    k.ref=reference
    k.feet=torch.as_tensor(feet.trajectory(k)[0],device=DEVICE,dtype=torch.float32)
    extra=deepcopy(k.runner.read(k.root/'practice.json')['scenarios'][1:])
    for i,sc in enumerate(extra):
        sc.update(domain_seed=663702+i,terrain_seed=492307+i)
    eval_scenes=k.runner.read(k.root/'practice.json')['scenarios']
    k.base_up=torch.tensor(reference['base_up'],dtype=torch.float32,device=DEVICE)
    k.stance=torch.tensor(reference['stance'],dtype=torch.bool,device=DEVICE)
    idx,pose,vel,stats=screen(k)
    k.forced=torch.tensor([int(np.flatnonzero(idx==x)[0]) for x in [96,288,480]],device=DEVICE)
    k.ticks=torch.as_tensor(idx,device=DEVICE,dtype=torch.long)
    k.poses=torch.as_tensor(pose,device=DEVICE,dtype=torch.float32)
    k.velocities=torch.as_tensor(vel,device=DEVICE,dtype=torch.float32)
    k.dance=torch.as_tensor(k.targets,device=DEVICE,dtype=torch.float32)
    actor=mlp(80,23)
    weights={x.name:torch.tensor(numpy_helper.to_array(x).copy(),device=DEVICE) for x in src.graph.initializer}
    actor.load_state_dict({n:weights['mlp.'+n] for n in actor.state_dict()})
    mu,std=weights["obs_normalizer._mean"],weights["onnx::Div_24"]
    phase=torch.as_tensor(np.array([[math.sin(t*math.pi/448),math.cos(t*math.pi/448)] for t in range(896)]),dtype=torch.float32,device=DEVICE)
    H=torch.relu(phase@weights['cos_xy']-(phase@weights['sin_xy']).abs()*weights['basis_width'])
    inner=H@weights['inner_clock'];feed=H@weights['fit']
    retained=weights['retained']
    # 112 overlapping basis functions provide a smooth, routine-specific
    # correction for each leg joint. Fold into the original ONNX lookup on export.
    times=torch.arange(896,device=DEVICE)[:,None]/8.
    basis=(1-(times-torch.arange(112,device=DEVICE)).abs()).clamp_min(0)
    basis[-7:,0]+=torch.arange(1,8,device=DEVICE)/8.
    basis=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(basis.T.unsqueeze(0),(3,3),mode='circular'),7,stride=1)[0].T
    basis[:112]=0.;basis[-112:]=0.
    basis=(basis*(torch.minimum(times*8-112,784-times*8)/12).clamp(0,1))
    leg_features=H@basis
    legs=nn.Parameter(torch.zeros(112,12,device=DEVICE))
    def policy(state,tick):
        return actor(state)+torch.nn.functional.pad(leg_features[tick]@legs,(0,11))
    def preprocess(obs):
        tick=torch.cat([(a.age+a.offset)%896 for a in arenas])
        state=obs*weights['isolate']
        state[:,9:11]=inner[tick]
        return (state-mu)/std,feed[tick],tick

    critic=mlp(96,1)
    parent=torch.load(root/'parent.pt',map_location=DEVICE,weights_only=False)
    assert parent['step']==670 and all(torch.equal(parent['actor'][n],v) for n,v in actor.state_dict().items())
    critic.load_state_dict(parent['critic'])
    lr=1.5e-5
    optim=torch.optim.Adam([dict(params=actor.parameters(),lr=lr),dict(params=critic.parameters(),lr=3e-4),dict(params=[legs],lr=.0006)],fused=True)
    resume=root/'foot/latest.pt'
    data=torch.load(resume,map_location=DEVICE,weights_only=False)
    assert data['step']>=201
    actor.load_state_dict(data['actor'])
    critic.load_state_dict(data['critic'])
    with torch.no_grad():legs.copy_(data['legs'])
    optim.load_state_dict(data['optimizer'])
    lr=optim.param_groups[0]['lr']
    W=cfg.worlds
    plan=[("flat",0,0,.50),("rough",1,900,.50),("domain",2,1800,.50)]
    metadata=dict(source="awsdkk/Unitree_g1_23dof_Training_Template",revision="10254bffe3e2527da7f7669fbb5a6c2a97b1eb43",model="Street PPO, leg phase residuals and foot placement",initial_sha256=sha(pre),
        interface=k.c['version'],inputs=80,outputs=23,worlds=W,gpu=torch.cuda.get_device_name(),reference=k.metadata,
        pose_filter=stats,algorithm="PPO",policy="512/256/128 ELU, frozen upstream normalization, all layers updated",
        rollout=24,minibatches=4,epochs=5,gamma=.99,gae=.95,clip=.2,adaptive_kl=.01,
        adaptation="Full routine phase, BBL trial weights, screened starts, exact 12-run CPU validation", parent_ppo_step=670,leg_knots=112,terrain_refresh_seconds=1800,practice_selection="20 starts with baseline, A/B, additional A/B. Prefer complete sets then prefer less than 25 cm pelvis travel and lower ankle error. Deduct excess drift in selection only. Preserve best technical separately.", weights=k.runner.WEIGHTS,
        plan=plan,continued_step=data['step'],resumed_ict=ict(time.time()),smoke=cfg.smoke,seed=519213,start_ict=ict(cfg.origin),freeze_ict=ict(cfg.deadline-180),deadline_ict=ict(cfg.deadline))
    write_json(out/'run.json',metadata);write_json(out/'reference.json',k.ref);event("configuration",**metadata)
    step,updates=(0,0) if cfg.smoke else (data['step'],data['updates'])
    anchor=json.loads((root/'snapshots/301/info.json').read_text())
    def merit(f,avg,score,complete):
        cm=f.get('max_drift_cm',999.)
        adjusted=avg-.46*f['foot_cm']-.05*max(cm-12,0)
        return (complete,int(cm<=25),adjusted,score)

    current=out/"candidate.onnx"
    best=(-1,)
    if not cfg.smoke:
        baseline=root/'snapshots/301/model.onnx'
        assert sha(baseline)==anchor['sha256']
        fn=k.runner.preflight(baseline,k.c)
        rows=[row[0] for row in k.runner.run_environments(k.asset,k.c,k.ref,eval_scenes+extra,fn,1)[0]]
        complete=lambda group:sum(z['stop_reason']=='clip_complete' for a in group for z in a['starts'])
        score=round(sum(a['technical'] for a in rows[:3])/3,8)
        foot=feet.measure(k,fn)
        avg=sum(a['technical'] for a in rows)/len(rows)
        best=merit(foot,avg,score,complete(rows))
        marks={key:round(sum(a['metrics'][key] for a in rows[:3])/3,6) for key in k.runner.WEIGHTS}
        anchor=dict(score=score,step=301,sha256=sha(baseline),foot=foot,phase='surface_retest',robust_mean=avg,
                    completed=complete(rows[:3]),extra_complete=complete(rows[3:]),metrics=marks,environments=rows[:3],additional=rows[3:])
        event('surface_retest',step=301,score=score,total_complete=complete(rows),foot_cm=foot['foot_cm'])
        write_json(out/'best.json',anchor)
        write_json(out/'check-301.json',anchor)
        for filename in ('best.onnx','selected.onnx'):(out/filename).write_bytes(baseline.read_bytes())
    def checkpoint():
        model=deepcopy(src)
        params=actor.state_dict()
        for x in model.graph.initializer:
            if x.name=='fit':
                fit=weights['fit']+torch.nn.functional.pad(basis@legs.detach(),(0,11))
                x.CopyFrom(numpy_helper.from_array(fit.cpu().numpy(),x.name))
            if x.name.startswith('mlp.'):
                x.CopyFrom(numpy_helper.from_array(params[x.name[4:]].cpu().numpy(),x.name))
        onnx.save(model,out/'candidate.tmp')
        (out/'candidate.tmp').replace(current)
        save_atomic(out/'latest.pt',dict(step=step,updates=updates,actor=actor.state_dict(),critic=critic.state_dict(),
                                       legs=legs.detach(),optimizer=optim.state_dict(),level=k.level,meta=metadata))
    @torch.no_grad()
    def validate():
        nonlocal best
        fn=k.runner.preflight(current,k.c)
        sample=obs[:24]
        v,feedforward,ticks=preprocess(obs)
        diff=float(abs((policy(v[:24],ticks[:24])*retained+feedforward[:24]).cpu().numpy()-np.stack([fn(x[None,:]) for x in sample.cpu().numpy()])).max())
        assert diff<.002,diff
        if cfg.smoke:
            event('smoke_validation',phase=phase,step=step,diff=diff)
            return
        entries,stats=k.runner.run_environments(k.asset,k.c,k.ref,eval_scenes,fn,1)
        rows=[a[0] for a in entries]
        score=round(sum(a['technical'] for a in rows)/3,8)
        complete=sum(z['stop_reason']=='clip_complete' for a in rows for z in a['starts'])
        metrics={key:round(sum(a['metrics'][key] for a in rows)/3,6) for key in k.runner.WEIGHTS}
        foot=feet.measure(k,fn)
        extra_rows=[a[0] for a in k.runner.run_environments(k.asset,k.c,k.ref,extra,fn,1)[0]]
        checks=sum(z['stop_reason']=='clip_complete' for a in extra_rows for z in a['starts'])
        average=(score*3+sum(a['technical'] for a in extra_rows))/5
        key=merit(foot,average,score,complete+checks)
        if not (out/'peak.json').exists() or score>json.loads((out/'peak.json').read_text())['score']:
            write_json(out/'peak.json',dict(step=step,score=score,foot=foot))
            (out/'peak.onnx').write_bytes(current.read_bytes())
        record=dict(foot=foot,additional=extra_rows,robust_mean=average,extra_complete=checks,score=score,completed=complete,step=step,phase=phase,sha256=sha(current),diff=diff,metrics=metrics,environments=rows)
        write_json(out/'latest-validation.json',record)
        write_json(out/f'check-{step}.json',record)
        if key>best:
            best=key
            (out/'best.tmp').write_bytes(current.read_bytes())
            (out/'best.tmp').replace(out/'best.onnx')
            write_json(out/'best.json',record)
            (out/'selected.onnx').write_bytes(current.read_bytes())
        event('validation',step=step,phase=phase,score=score,metrics=metrics,complete=complete,foot_cm=foot['foot_cm'],width_cm=foot.get('width_cm'),extra_complete=checks,max_drift_cm=foot.get("max_drift_cm"),best=best[3],diff=diff)
    k.level=-1
    cycle=-1
    import gc
    arenas=[];last=time.time();lastcheck=last
    while not STOP and time.time()<cfg.deadline-180 and (not cfg.smoke or step<6):
        elapsed=time.time()-cfg.origin
        level=step//2 if cfg.smoke else (2 if elapsed>=1800 else 1 if elapsed>=900 else 0)
        new_cycle=max(0,int((elapsed-1800)//1800)) if level==2 else 0
        if k.level!=level or new_cycle!=cycle:
            cycle=new_cycle
            if k.level>=0:
                checkpoint();validate()
                torch.cuda.synchronize();a=None;arenas.clear();gc.collect();torch.cuda.empty_cache()
            phase,k.level,seconds,share=plan[level]
            groups=([0] if not level else [0,1,2,3])
            for group in groups:
                a=DanceArena(k,W//len(groups),group,519213+group*3791+cycle*71809)
                a.advance(dict(STAGES[-1],name=phase,share=share,window=k.length))
                a.mask.fill_(True);a.reset(a.mask)
                if level<2:
                    assert (a.noise==0).all() and (a.gain==1).all() and (a.domain[:,2]==.9).all() and (a.domain[:,4]==1).all()
                    assert int(a.from_clip.sum())==a.worlds//2
                else:assert int(a.from_clip.sum())==a.worlds//2
                arenas.append(a)
            obs,aux=[torch.cat(t) for t in zip(*(a.observe() for a in arenas))]
            assert obs.shape==(W,80)
            if not level:
                np.testing.assert_allclose(obs[-1].cpu().numpy(),k.runner.feature_builder(k.base,[0]*23)[0],atol=2e-6)
            event("stage",phase=phase,pose_starts=sum(int(a.from_clip.sum()) for a in arenas),
                 domains=[a.domain[0].tolist() for a in arenas],**gpu_memory())
            checkpoint();validate();lastcheck=last=time.time()
        sigma=[.075,.070,.068][level] if elapsed<21600 else .050
        optim.param_groups[2]['lr']=.0006 if elapsed<21600 else .00018
        batch=[]
        with torch.no_grad():
            for t in range(24):
                n,offset,tick=preprocess(obs)
                val=critic(torch.cat((n,aux.clamp(-4,4)),1)).flatten()
                mean=policy(n,tick)
                raw=mean+sigma*torch.randn_like(mean)
                applied=raw*retained+offset
                parts=[a.step(x) for a,x in zip(arenas,applied.chunk(len(arenas)))]
                if t==12 and (cfg.smoke or step==data['step'] or step%300==0):
                    for a in arenas:
                        nc=int(a.data.nacon.numpy()[0])
                        gids=a.data.contact.geom.numpy()[:nc]
                        ground=(a.body_ids[gids]==0).any(1)
                        coefficients=a.data.contact.friction.numpy()[:nc,0][ground]
                        if len(coefficients):
                            assert np.allclose(coefficients,a.expected_mu,atol=1.e-5),np.unique(coefficients)
                            event("gpu_contacts",group=a.group,step=step,phase=phase,count=len(coefficients),measured=round(float(np.median(coefficients)),4),expected=a.expected_mu)
                reward,fail,success,nextobs,nextaux=[torch.cat(z) for z in list(zip(*parts))[2:]]
                batch.append((n,aux.clamp(-4,4),mean,raw,val,reward*.1,fail,success,tick))
                obs,aux=nextobs,nextaux
            vnext=critic(torch.cat((preprocess(obs)[0],aux.clamp(-4,4)),1)).flatten()
            x,features,old,act,v,r,f,h,ticks=[torch.stack(z) for z in zip(*batch)]
            adv=torch.empty_like(r);gae=0.
            for t in reversed(range(24)):
                g=.99*(~(f[t]|h[t])).float()
                gae=r[t]+g*vnext-v[t]+g*.95*gae
                adv[t]=gae;vnext=v[t]
            ret=v+adv;adv=(adv-adv.mean())/(adv.std()+1e-8)
            x,features,old,act,v,adv,ret=[q.flatten(0,1) for q in (x,features,old,act,v,adv,ret)]
        ticks=ticks.flatten()
        kls=[]
        for epoch in range(5):
            for ix in torch.randperm(W*24,device=DEVICE).chunk(4):
                z=x[ix]
                pred=policy(z,ticks[ix])
                value=critic(torch.cat([z,features[ix]],1)).flatten()
                ratio=(((act[ix]-old[ix]).square()-(act[ix]-pred).square()).sum(1)/ (2*sigma*sigma)).clamp(-12,12).exp()
                surrogate=-torch.minimum(adv[ix]*ratio,adv[ix]*ratio.clamp(.8,1.2)).mean()
                vclip=v[ix]+(value-v[ix]).clamp(-.2,.2)
                loss=surrogate+torch.maximum((value-ret[ix]).square(),(vclip-ret[ix]).square()).mean()
                optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True)
                nn.utils.clip_grad_norm_([legs],1.,error_if_nonfinite=True)
                optim.step();updates+=1
                kls.append(((pred.detach()-old[ix]).square().sum(1).mean()/(2*sigma*sigma)))
            if float(torch.stack(kls[-4:]).mean())>.03:break
        kl=float(torch.stack(kls).mean())
        lr=max(1e-7,min(4e-5 if elapsed<21600 else 1.6e-5,lr*(.67 if kl>.02 else 1.2 if kl<.005 else 1.)))
        optim.param_groups[0]['lr']=lr
        step+=1
        if step%8==0:
            for a in arenas:a.reweight()
        if step<=3 or step%10==0 or cfg.smoke:
            event("training",iteration=step,phase=phase,actor_updates=updates,transitions=(data['step']*12288+(step-data['step'])*W)*24 if not cfg.smoke else step*W*24,
                falls_in_rollout=int(f.sum()),completed_in_rollout=int(h.sum()),kl=kl,lr=lr,loss=float(loss.detach()),
                overflows=sum(int(a.overflow_total) for a in arenas),**gpu_memory())
        if step in (1,24,data["step"]+30) or time.time()-lastcheck>=300:
            checkpoint();validate();lastcheck=time.time()
    checkpoint()
    if STOP:return
    validate()
    if cfg.smoke:
        assert k.level==2 and updates>0 and sum(int(a.overflow_total) for a in arenas)==0
        event("smoke_pass",steps=step,actor_updates=updates)
        return
    choice=json.loads((out/'best.json').read_text())
    assert sha(out/'selected.onnx')==choice['sha256']
    from subprocess import run
    result=run([sys.executable,str(k.root/'runner.py'),'run','--onnx',str(out/'selected.onnx'),'--reference',str(k.root/'reference-R1.json'),'--out',str(out/'verified')],timeout=max(1,min(125,cfg.deadline-time.time()-15)))
    assert result.returncode==0
    check=json.loads((out/'verified/score.json').read_text())
    assert abs(choice['score']-check['technical'])<1e-6
    feet.measure(k,k.runner.preflight(out/'selected.onnx',k.c),out/'selected-feet.npz')
    event('finished',selected_step=choice['step'],score=choice['score'],sha256=choice['sha256'],end_ict=ict(time.time()))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name,kind in [('kit',Path),('out',Path),('origin',int),('deadline',int),('worlds',int)]:
        ap.add_argument('--'+name,type=kind,required=True)
    ap.add_argument('--smoke',action='store_true')
    cfg=ap.parse_args()
    assert 210 < cfg.deadline-cfg.origin <= 28800
    torch.manual_seed(519213);torch.set_num_threads(1)
    import arena6
    def handle(*a):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,handle)
    wp.init();wp.set_device("cuda:0")
    stream=wp.Stream("cuda:0")
    with wp.ScopedStream(stream),torch.cuda.stream(wp.stream_to_torch(stream)):
        main(cfg)
