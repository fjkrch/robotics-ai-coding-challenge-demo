"""Seven-hour Temple practice. Reuse Street PPO and learn new timed corrections."""
from arena6 import *
from temple import prepare,seed,evaluate
import feet,onnx,sys,os,shutil,gc,subprocess
from onnx import numpy_helper
def mlp(n,o):
    return nn.Sequential(nn.Linear(n,512),nn.ELU(),nn.Linear(512,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,o)).cuda()
def ict(x):
    return datetime.fromtimestamp(x,timezone(timedelta(hours=7))).isoformat(timespec='seconds')
def copy(src,dest):
    f=dest.with_suffix(dest.suffix+'.swap')
    shutil.copyfile(src,f)
    os.replace(f,dest)

# Minute, stage, domain level, pose reset fraction, lift-specific reset fraction
# among pose starts, height weight, smoothness, exploration, push/noise severity.
PLAN=[
 (0,'balance_and_entry',0,.25,.35,.52,.52,.060,0.),
 (15,'flat_lift',0,.625,.62,1.55,.58,.078,0.),
 (95,'rough_lift',1,.50,.42,1.70,.70,.069,0.),
 (170,'domain_ramp',2,.50,.30,1.80,.78,.065,.55),
 (260,'full_randomization',2,.50,.25,1.85,.88,.060,1.),
 (365,'whole_routine',2,.25,.12,1.75,1.,.045,1.)]
def merit(r):
    # Full-run survival takes priority, then improve the weaker starts and the lift.
    qual=r['technical']*.53 + r['height_score']*.25 + r['swing_height_score']*.22 - .27*r['peak_error_cm']
    return (r['standing_complete'],int(r['complete']>=10),min(12,r['complete']),qual)
def run(cfg):
    out=cfg.out
    out.mkdir(mode=0o700)
    log=(out/'progress.jsonl').open('a',buffering=1)
    now=time.time()
    end=now+cfg.seconds
    def event(name,**data):
        row=json.dumps(dict(event=name,ict=ict(time.time()),elapsed=round(time.time()-now,1),**data),allow_nan=False)
        print(row,flush=True);log.write(row+'\n')
    k=prepare()
    def gpu(x,dtype=torch.float32):return torch.as_tensor(x,device=DEVICE,dtype=dtype)
    k.height_ids=gpu(k.links,torch.long)
    k.height_targets=gpu(k.heights)
    k.heading=gpu(k.heading)
    k.feet=gpu(k.feet)
    k.base_up=gpu(k.ref['base_up'])
    k.stance=gpu(k.ref['stance'],torch.bool)
    k.dance=gpu(k.targets)
    idx,poses,vel,stats=screen(k)
    forced=[]
    for start in k.ref['pose_starts']:
        i=int(np.flatnonzero(idx==start['tick']-k.begin)[0])
        forced.append(i);poses[i]=start['qpos'];vel[i]=start['qvel']
    k.forced=gpu(forced,torch.long)
    k.ticks=gpu(idx,torch.long)
    k.poses=gpu(poses)
    k.velocities=gpu(vel)
    k.lift_rows=gpu(np.flatnonzero((idx>=0)&(idx<310)),torch.long)
    seed(k,out/'seed.onnx')
    src=onnx.load(out/'seed.onnx')
    weights={x.name:gpu(numpy_helper.to_array(x).copy()) for x in src.graph.initializer}
    assert sha(Path('street-selected.pt'))=='132426a081092bfb18dbc1f76a139304b4d60a4e4835ca5a88734cf597e34909'
    previous=torch.load('street-selected.pt',map_location=DEVICE,weights_only=True)
    assert previous['step']==3302 and previous['updates']==66040
    actor=mlp(80,23);actor.load_state_dict(previous['actor'])
    assert all(torch.equal(weights['mlp.'+n],v) for n,v in actor.state_dict().items())
    critic=mlp(96,1);critic.load_state_dict(previous['critic'])
    del previous
    mu,std=weights['obs_normalizer._mean'],weights['onnx::Div_24']
    theta=np.arange(k.length)*2*math.pi/k.length
    phasevec=gpu(np.column_stack((np.sin(theta),np.cos(theta))))
    H=torch.relu(phasevec@weights['cos_xy']-(phasevec@weights['sin_xy']).abs()*weights['basis_width'])
    inner=H@weights['inner_clock'];feed=H@weights['fit'];retained=weights['retained']
    bins=k.length//8
    times=torch.arange(k.length,device=DEVICE)[:,None]/8.
    basis=(1-(times-torch.arange(bins,device=DEVICE)).abs()).clamp_min(0)
    basis[-7:,0]+=torch.arange(1,8,device=DEVICE)/8.
    basis=torch.nn.functional.avg_pool1d(torch.nn.functional.pad(basis.T.unsqueeze(0),(3,3),mode='circular'),7,stride=1)[0].T
    basis=basis*(torch.minimum(times*8-112,k.length-112-times*8)/12).clamp(0,1)
    leg_features=H@basis
    legs=nn.Parameter(torch.zeros(bins,12,device=DEVICE))
    waist=nn.Parameter(torch.zeros(bins,1,device=DEVICE))
    def policy(state,tick):
        return actor(state)+torch.nn.functional.pad(leg_features[tick]@torch.cat([legs,waist],1),(0,10))
    def preprocess(obs):
        tick=torch.cat([(a.age+a.offset)%k.length for a in arenas])
        state=obs*weights['isolate']
        state[:,9:11]=inner[tick]
        return (state-mu)/std,feed[tick],tick
    lr=1.1e-5
    optim=torch.optim.Adam([dict(params=actor.parameters(),lr=lr),dict(params=critic.parameters(),lr=2e-4),
            dict(params=[legs],lr=.00065),dict(params=[waist],lr=.00065)],fused=True)
    W=cfg.worlds
    metadata=dict(clip='Temple',motion_sha256=k.ref['motion_sha256'],Street_step=3302,parent=sha(Path('street-selected.onnx')),
        input_size=80,output_size=23,frames=k.length,holds=120,transition=40,practice_only=True,screen=stats,worlds=W,
        columns=['start_min','stage','level','pose_share','lift_share','height_weight','smoothing','sigma','severity'],plan=PLAN,
        height='Per joint and dance tick: max(0,1-abs(z-reference_z)/0.10). Missing ticks get zero. Average starts equally, scale to 100.',
        swing='Flat start, reference swing ankle heights, 30 cm scale. Technical score unchanged.',
        started=ict(now),deadline=ict(end),smoke=cfg.smoke,seed=6151214)
    write_json(out/'run.json',metadata)
    event('configuration',**metadata)
    best=None;trained_best=None
    current=out/'candidate.onnx'
    step=updates=0
    if cfg.resume:
        saved=torch.load(cfg.resume,map_location=DEVICE,weights_only=True)
        assert saved['meta']['motion_sha256']==k.ref['motion_sha256']
        actor.load_state_dict(saved['actor'])
        critic.load_state_dict(saved['critic'])
        with torch.no_grad():
            legs.copy_(saved['legs']);waist.copy_(saved['waist'])
        optim.load_state_dict(saved['optimizer'])
        lr=optim.param_groups[0]['lr']
        step,updates=saved['step'],saved['updates']
        event('resume',step=step,updates=updates,checkpoint=sha(cfg.resume))
        del saved
    start_step=step
    def checkpoint():
        model=deepcopy(src)
        params=actor.state_dict()
        for x in model.graph.initializer:
            if x.name=='fit':
                corr=torch.nn.functional.pad(basis@torch.cat((legs.detach(),waist.detach()),1),(0,10))
                x.CopyFrom(numpy_helper.from_array((weights['fit']+corr*retained).cpu().numpy(),x.name))
            if x.name.startswith('mlp.'):
                x.CopyFrom(numpy_helper.from_array(params[x.name[4:]].cpu().numpy(),x.name))
        onnx.save(model,out/'candidate.tmp')
        (out/'candidate.tmp').replace(current)
        save_atomic(out/'latest.pt',dict(step=step,updates=updates,actor=actor.state_dict(),critic=critic.state_dict(),
            legs=legs.detach(),waist=waist.detach(),optimizer=optim.state_dict(),meta=metadata))
    @torch.no_grad()
    def validate():
        nonlocal best,trained_best
        fn=k.runner.preflight(current,k.c)
        v,control,tick=preprocess(obs)
        samples=torch.linspace(0,W-1,24,device=DEVICE).long()
        act=(policy(v[samples],tick[samples])*retained+control[samples]).cpu().numpy()
        diff=float(abs(act-np.stack([fn(x[None,:]) for x in obs[samples].cpu().numpy()])).max())
        assert diff<.003,diff
        event('onnx_parity',step=step,max_error=diff)
        if cfg.smoke:return
        r=evaluate(k,current)
        key=merit(r)
        r.update(step=step,phase=phase,updates=updates,sha256=sha(current),merit=list(key),time=ict(time.time()))
        write_json(out/'latest.json',r)
        if not step:write_json(out/'before.json',r)
        if step and (trained_best is None or key>trained_best):
            trained_best=key
            copy(current,out/'best-trained.onnx');copy(out/'latest.pt',out/'best-trained.pt');write_json(out/'best-trained.json',r)
        if best is None or key>best:
            best=key
            copy(current,out/'selected.onnx');copy(out/'latest.pt',out/'selected.pt');write_json(out/'selected.json',r)
        event('validation',step=step,phase=phase,score=r['technical'],height_score=r['height_score'],
              height_cm=r['height_cm'],peak_cm=r['flat_ankle_peak_cm'],swing_score=r['swing_height_score'],
              complete=r['complete'],selected=bool(key==best))
    k.level=-1;arenas=[];prev_stage=-1;generation=None
    lastcheck=time.time()
    while not STOP and ((step<6) if cfg.smoke else time.time()<end-150):
        minutes=(time.time()-now)/60
        stage=([0,1,2,3,4,5][step] if cfg.smoke else max(i for i,s in enumerate(PLAN) if s[0]<=minutes))
        if not cfg.smoke and (step%8==0 or stage!=prev_stage):
            if subprocess.run(['pgrep','-u','contestant'],stdout=subprocess.DEVNULL).returncode==0:
                event('team_active_stop',step=step);break
        cycle=int(max(0,minutes-170)//30) if stage>=3 else 0
        if stage!=prev_stage or generation!=cycle:
            if arenas:
                checkpoint()
                if not cfg.smoke or stage==5:validate()
                torch.cuda.synchronize()
                a=None;arenas.clear();gc.collect();torch.cuda.empty_cache()
            _,phase,k.level,share,liftshare,k.height_weight,k.smooth_weight,sigma,severity=PLAN[stage]
            k.heading_weight=.50+.10*stage
            k.lift_fraction=liftshare
            groups=[0,0,0,0] if not k.level else [0,1,2,3]
            for group in groups:
                a=DanceArena(k,W//len(groups),group,6151214+group*3791+cycle*71809+stage*347)
                a.advance(dict(STAGES[-1],name=phase,share=share,window=k.length,
                               noise=.019*severity,gain=.14*severity,severity=severity))
                a.mask.fill_(True);a.reset(a.mask)
                arenas.append(a)
            obs,aux=[torch.cat(t) for t in zip(*(a.observe() for a in arenas))]
            assert obs.shape==(W,80)
            if stage==0:np.testing.assert_allclose(obs[-1].cpu().numpy(),k.runner.feature_builder(k.base,[0]*23,round_id='R2')[0],atol=2e-6)
            stage_start=step;prev_stage=stage;generation=cycle
            event('stage',phase=phase,step=step,pose_starts=sum(int(a.from_clip.sum()) for a in arenas),
                  domains=[a.domain[0].tolist() for a in arenas],**gpu_memory())
            if step==start_step:checkpoint();validate()
            lastcheck=time.time()
        optim.param_groups[2]['lr']=.00125 if stage in (1,2) else (.00025 if stage==5 else .00065)
        optim.param_groups[3]['lr']=.00020 if stage==5 else .00065
        batch=[]
        with torch.no_grad():
            zlog=[]
            for t in range(24):
                n,offset,tick=preprocess(obs)
                val=critic(torch.cat((n,aux.clamp(-4,4)),1)).flatten()
                mean=policy(n,tick)
                raw=mean+sigma*torch.randn_like(mean)
                applied=raw*retained+offset
                parts=[a.step(x) for a,x in zip(arenas,applied.chunk(len(arenas)))]
                if t==12 and (cfg.smoke or step==stage_start or step%30==0):
                    for a in arenas:
                        # The graph runs on a nondefault Warp CUDA stream.
                        # Take a coherent snapshot and verify all solver-active
                        # dynamic-to-ground contacts, including zero coefficients.
                        wp.synchronize_device("cuda:0")
                        count=int(a.data.nacon.numpy()[0])
                        if not 0<=count<=a.data.naconmax:
                            raise RuntimeError("Invalid collision buffer count")
                        contacts=a.data.contact
                        gids=contacts.geom.numpy()[:count]
                        flags=contacts.type.numpy()[:count]
                        efc=contacts.efc_address.numpy()[:count,0]
                        friction_values=contacts.friction.numpy()[:count,0]
                        constraint=(flags & 1)!=0
                        valid=((gids>=0)&(gids<len(a.body_ids))).all(1)
                        solver=constraint & (efc>=0)
                        if np.any(solver & ~valid):raise RuntimeError('Invalid geometry for active contact')
                        static=a.body_ids[np.clip(gids,0,len(a.body_ids)-1)]==0
                        ground=valid & (static[:,0]^static[:,1])
                        coefs=friction_values[solver & ground]
                        bad=~np.isclose(friction_values,a.expected_mu,atol=1.e-5)
                        ignored=int(np.count_nonzero(bad & static.any(1) & ~(solver & ground)))
                        if len(coefs)==0 or np.any(bad & solver & ground) or ignored:
                            event("contact_detail",group=a.group,step=step,count=count,
                              invalid_ground=int(np.count_nonzero(bad & solver & ground)),
                              nonconstraint=int(np.count_nonzero(bad & static.any(1) & ~constraint)),
                              excluded=int(np.count_nonzero(bad & ground & constraint & (efc<0))),
                              static_pair=int(np.count_nonzero(bad & static.all(1))))
                        if len(coefs)==0 or not np.allclose(coefs,a.expected_mu,atol=1.e-5):
                            raise RuntimeError("Missing or mismatched solver ground friction")
                        event("gpu_contacts",group=a.group,step=step,phase=phase,count=len(coefs),
                              measured=round(float(np.median(coefs)),4),expected=a.expected_mu,ignored=ignored)
                reward,fail,success,nextobs,nextaux=[torch.cat(z) for z in list(zip(*parts))[2:]]
                zlog.append(torch.cat([a.last_zscore for a in arenas]).mean())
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
                # Temporal regularization inspired by CAPS. Compare adjacent
                # deterministic feedback outputs within a single trajectory.
                # Both branches receive gradients. The reference is excluded.
                j=ix[:ix.numel()//4]
                prev=(j-W).clamp_min(0)
                valid=(j>=W)&(ticks[j]==ticks[prev]+1)&~(f|h).flatten()[prev]
                old_pred=policy(x[prev],ticks[prev])
                gap=(pred[:len(j)]-old_pred)*retained
                temporal=(gap.square().mean(1)*valid.float()).sum()/valid.sum().clamp_min(1)
                loss=loss+.10*k.smooth_weight*temporal
                optim.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True)
                nn.utils.clip_grad_norm_([legs,waist],1.,error_if_nonfinite=True)
                optim.step();updates+=1
                kls.append(((pred.detach()-old[ix]).square().sum(1).mean()/(2*sigma*sigma)))
            if float(torch.stack(kls[-4:]).mean())>.03:break

        kl=float(torch.stack(kls).mean())
        lr=max(1e-7,min(1.6e-5 if stage==5 else 4e-5,lr*(.67 if kl>.02 else 1.2 if kl<.005 else 1.)))
        optim.param_groups[0]['lr']=lr
        step+=1
        if step%8==0:
            for a in arenas:a.reweight()
        if step<=3 or step%10==0 or cfg.smoke:
            event('training',iteration=step,phase=phase,actor_updates=updates,transitions=step*W*24,kl=kl,lr=lr,
                  losses=float(loss.detach()),height_batch=float(100*torch.stack(zlog).mean()),temporal=float(temporal.detach()),
                  falls=int(f.sum()),completed=int(h.sum()),overflows=sum(int(a.overflow_total) for a in arenas),**gpu_memory())
        if not cfg.smoke and (step%20==0 or step==start_step+1):checkpoint()
        if not cfg.smoke and (step in (1,6,12,30) or time.time()-lastcheck>=300):
            checkpoint();validate();lastcheck=time.time()
    checkpoint()
    if not STOP:validate()
    event('finished',step=step,updates=updates,stopped=bool(STOP),smoke=cfg.smoke)
    if not cfg.smoke and not STOP and (out/'selected.json').exists():
        selected=json.loads((out/'selected.json').read_text())
        assert selected['sha256']==sha(out/'selected.onnx')
        check=evaluate(k,out/'selected.onnx',extra=True)
        write_json(out/'additional-practice.json',check)
        event('extra_practice',completed=check['complete'],count=check['count'],score=check['technical'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--worlds',type=int,default=16384)
    ap.add_argument('--seconds',type=int,default=25200)
    ap.add_argument('--smoke',action='store_true')
    cfg=ap.parse_args()
    assert 0<cfg.seconds<=25200 and cfg.worlds%32==0
    torch.manual_seed(6151214);torch.set_num_threads(1)
    def halt(*args):
        global STOP
        STOP=True
    signal.signal(signal.SIGTERM,halt)
    wp.init();wp.set_device("cuda:0")
    stream=wp.Stream("cuda:0")
    with wp.ScopedStream(stream),torch.cuda.stream(wp.stream_to_torch(stream)):
        run(cfg)
