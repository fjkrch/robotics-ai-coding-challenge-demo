"""Trusted coordinator. Only isolated systemd jobs parse or execute ONNX."""
import fcntl,grp,hashlib,json,math,os,pathlib,pwd,shutil,stat,subprocess,sys,tempfile,time
from . import store as s
from .evidence import approve_evidence
PRIVATE=pathlib.Path(os.getenv('DANCE_PRIVATE','/var/lib/humanoid-dance/private'))
SPOOL=pathlib.Path('/run/hd-jobs')
RUNNER=s.ROOT/'kit'/'runner.py'
ASSET=s.ROOT/'assets'/'unitree'/'g1_23dof.xml'
SCENES=('Baseline','Randomized A','Randomized B')
TEMPLE24=SCENES+('Entry stance','Sensor delay','Support transfer')
def freeze_temple24():
    import secrets
    parent=PRIVATE/'temple-24-v1'
    parent.mkdir(mode=0o700,exist_ok=True)
    dest=parent/'R2'
    if dest.exists():return dest
    old=frozen('R2','pilot-submission-v7')
    rng=secrets.SystemRandom()
    seen=set()
    for suite in [*list((s.ROOT/'kit').glob('practice*.json')),*PRIVATE.glob('*/R?/manifest.json')]:
        for case in json.loads(suite.read_bytes())['scenarios']:
            seen.update((case['terrain_seed'],case['domain_seed']))
    def fresh():
        while True:
            value=rng.randrange(1000000,2**32-50000)
            if value not in seen:
                seen.add(value)
                return value
    cases=json.loads((old/'manifest.json').read_bytes())['scenarios']
    if tuple(e['label'] for e in cases)!=SCENES:raise ValueError('Unexpected base suite')
    # Match the public stress categories. Draw private variations only once.
    for idx,name in enumerate(TEMPLE24[3:]):
        case=dict(label=name,domain_seed=fresh(),terrain_seed=fresh(),roughness=0.,push=0.,
                  friction=[.9,rng.uniform(.77,.83),rng.uniform(.69,.75)][idx],
                  noise_rad=[.002,.006,.004][idx],mass=[1.,rng.uniform(1.01,1.03),rng.uniform(1.02,1.04)][idx],
                  gain=[1.,rng.uniform(.97,.99),rng.uniform(.95,.97)][idx],
                  entry_scale=[rng.uniform(.97,1.03),0.,rng.uniform(.10,.14)][idx],
                  sensor_lag=[0,1,0][idx],support_fraction=[0.,0.,rng.uniform(.04,.06)][idx],
                  transition_dv=[0.,0.,rng.choice([-1.,1.])*rng.uniform(.045,.065)][idx])
        cases.append(case)
    q=pathlib.Path(tempfile.mkdtemp(dir=parent))
    try:
        for src in (RUNNER,s.ROOT/'kit/interface.json',s.ROOT/'kit/reference-R2.json'):shutil.copyfile(src,q/src.name)
        (q/'manifest.json').write_text(json.dumps({'version':'temple-24-private-v1','round':'R2','scenarios':cases},sort_keys=True))
        (q/'asset-lock.sha256').write_text(s.digest((s.ROOT/'asset-lock.json').read_bytes()))
        q.rename(dest)
    finally:
        if q.is_dir():shutil.rmtree(q)
    return dest
REJECTS={'policy_too_large','invalid_onnx','unsupported_opset_or_ir','unsupported_graph','unsupported_operator','external_weights','initializer_too_large','wrong_tensor_count','wrong_input_contract','wrong_output_contract','onnx_runtime_rejected','inference_error','nonfinite_or_invalid_output','action_bounds'}
STOPS={'clip_complete','nonfinite_simulation','lost_balance'}
WEIGHTS=s.WEIGHTS['R1']
def frozen(r,manifest_version=None):
    # Retain earlier immutable receipts on their original evaluator. New caps take
    # effect on new receipts, without changing the pinned held-out conditions.
    current=s.manifest()['version']
    version=manifest_version or ('temple-24-v1' if r=='R2' else current)
    legacy=PRIVATE/r
    if version=='temple-24-v1' and r=='R2':
        p=freeze_temple24()
    elif version in ('pilot-submission-v1','pilot-submission-v2'):
        if not legacy.is_dir():raise RuntimeError('Missing legacy evaluator snapshot')
        p=legacy
    elif version in ('pilot-submission-v3','pilot-submission-v4','pilot-submission-v5','pilot-submission-v6'):
        p=PRIVATE/version/r
        if not p.is_dir():raise RuntimeError('Missing prior evaluator snapshot')
    elif version==current and version=='pilot-submission-v7':
        parent=PRIVATE/version
        parent.mkdir(mode=0o700,exist_ok=True)
        p=parent/r
        if not p.exists():
            import secrets
            q=pathlib.Path(tempfile.mkdtemp(dir=parent))
            try:
                runner = RUNNER.with_name('runner-R1.py') if r == 'R1' else RUNNER
                shutil.copyfile(runner, q/'runner.py')
                for f in [s.ROOT/'kit'/'interface.json',s.ROOT/'kit'/f'reference-{r}.json']:
                    shutil.copyfile(f,q/f.name)
                rng=secrets.SystemRandom()
                # New private values are drawn once. Exclude both public sets and the sibling round.
                used=set()
                for f in [*list((s.ROOT/'kit').glob('practice*.json')),*PRIVATE.glob('*/R?/manifest.json')]:
                    for example in json.loads(f.read_bytes())['scenarios']:
                        used.update([example['domain_seed'],example['terrain_seed']])
                def seed():
                    while True:
                        v=rng.randrange(10**6,2**32)
                        if v not in used:
                            used.add(v)
                            return v
                scenes=[]
                for i,label in enumerate(SCENES):
                    scenes.append(dict(label=label,terrain_seed=seed(),domain_seed=seed(),
                        noise_rad=[0,rng.uniform(.010,.013),rng.uniform(.015,.019)][i],
                        roughness=[0,rng.uniform(.009,.012),rng.uniform(.014,.018)][i],
                        friction=[.9,rng.uniform(.76,.87),rng.uniform(.63,.75)][i],
                        mass=[1.,rng.uniform(.95,.99),rng.uniform(1.05,1.09)][i],
                        gain=[1.,rng.uniform(1.04,1.08),rng.uniform(.86,.92)][i],
                        push=[0,rng.uniform(.10,.15),rng.uniform(.18,.23)][i]))
                # Keep the same held-out scenarios when correcting the contact model.
                # Only E01 can read these existing private snapshots.
                prior=PRIVATE/'pilot-submission-v6'/r/'manifest.json'
                if prior.is_file():
                    old=json.loads(prior.read_bytes())
                    if old.get('round')!=r:raise ValueError('Wrong previous round')
                    scenes=old['scenarios']
                (q/'manifest.json').write_text(json.dumps({'version':'held-out-rehearsal-v3-'+r,'round':r,'scenarios':scenes},sort_keys=True),encoding='utf8')
                (q/'asset-lock.sha256').write_text(s.digest((s.ROOT/'asset-lock.json').read_bytes()))
                q.rename(p)
            finally:
                if q.is_dir():shutil.rmtree(q)
    else:raise RuntimeError('Unknown submission manifest version')
    if (p/'asset-lock.sha256').read_text()!=s.digest((s.ROOT/'asset-lock.json').read_bytes()):
        raise RuntimeError('Round asset lock changed')
    return p
def safe_file(p,maxlen):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        info=os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or not 0<info.st_size<=maxlen:
            raise ValueError('Invalid evaluator output file')
        return f.read(maxlen+1)
def num(v,lo,hi):
    if not isinstance(v,(float,int)) or isinstance(v,bool) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError('Invalid score output value')
    return v
def sanitized(o,x,p):
    released=json.loads(safe_file(o/'score.json',65536))
    reference=p/f"reference-{x['round']}.json"; frames=len(json.loads(reference.read_bytes())['joints'])
    contract=json.loads((p/'interface.json').read_bytes())
    version=contract.get('evaluator_version','pilot-checker-v1')
    lineage={'evaluator':version,'evaluator_sha256':s.digest((p/'runner.py').read_bytes()),'interface':contract['version'],'interface_sha256':s.digest((p/'interface.json').read_bytes()),'robot_profile':'unitree-g1-23-pilot','robot_sha256':s.digest(ASSET.read_bytes()),
             'reference_sha256':s.digest(reference.read_bytes()),'policy_sha256':x['policy_sha'],'source_sha256':x['source_sha'],'mujoco':'4.0.1','onnxruntime':'1.26.0','provider':'CPUExecutionProvider','round':x['round']}
    if 'feature_policy' in contract:lineage['feature_policy']=contract['feature_policy']['version']
    extended=x['round']=='R2' and x['manifest']=='temple-24-v1'
    scenes=TEMPLE24 if extended else SCENES
    if released['lineage']!=lineage or tuple(a['environment'] for a in released['environments'])!=scenes:
        raise ValueError('Untrusted score lineage')
    modern=version in ('pilot-checker-v6','pilot-checker-v7','pilot-checker-v8')
    reference_data=json.loads(reference.read_bytes())
    def verified_row(env,offset):
        nframes=frames-offset
        stop=env['stop_reason']
        if stop not in STOPS:raise ValueError('Unknown stop reason')
        marks={k:num(env['metrics'][k],0,w) for k,w in WEIGHTS.items()}
        n=num(env['policy_inferences'],1,nframes)
        steps=num(env['physics_steps'],10,nframes*10)
        done=num(env['completed_frames'],0,nframes)
        if any(type(x)!=int for x in (steps,n,done)) or steps!=10*n or done!=n-int(stop!='clip_complete') or env['total_frames']!=nframes or (stop=='clip_complete' and done!=nframes):raise ValueError('Bad rollout counters')
        if modern and (type(env['start_tick'])!=int or env['start_tick']!=offset or abs(marks['continuity']-20*done/nframes)>1e-6):raise ValueError('Bad start or continuity')
        return dict(metrics=marks,technical=round(sum(marks.values()),8),policy_inferences=n,physics_steps=steps,completed_frames=done,total_frames=nframes,stop_reason=stop)
    envs=[]
    for i,env in enumerate(released['environments']):
        if modern:
            offsets=[0]+[x['tick'] for x in reference_data['pose_starts']]
            expected=[0,332,680,1028] if version in ('pilot-checker-v7','pilot-checker-v8') and x['round']=='R2' else [0,256,448,640]
            if offsets!=expected or len(env['starts'])!=len(offsets):raise ValueError('Start list mismatch')
            rows=[dict(start_tick=t,**verified_row(a,t)) for t,a in zip(offsets,env['starts'])]
            z={k:sum(a[k] for a in rows) for k in ['completed_frames','total_frames','policy_inferences','physics_steps']}
            metrics={k:round(sum(a['metrics'][k] for a in rows)/len(rows),8) for k in WEIGHTS}
            z.update(starts=rows,metrics=metrics,technical=round(sum(metrics.values()),8),
                       stop_reason=next((a['stop_reason'] for a in rows if a['stop_reason']!='clip_complete'),'clip_complete'))
        else:z=verified_row(env,0)
        envs.append(dict(environment=scenes[i],**z))
    score=round(sum(z['technical'] for z in envs)/len(envs),8)
    if modern and num(released['technical'],0,100)!=score:raise ValueError('Recomputed score mismatch')
    out={'staging':True,'reference_label':reference_data['label'],'lineage':lineage,'weights':WEIGHTS,'environments':envs,'technical':score,'aggregation':'trial_equal_starts_then_environments_v6' if modern else 'pilot_arithmetic_mean_only'}
    log='\n'.join([f'{version} | MuJoCo 4.0.1 | CPUExecutionProvider']+[f"{e['environment']} | {a.get('start_tick',0)} | {a['policy_inferences']} inferences | {a['physics_steps']} physics steps | {a['stop_reason']}" for e in envs for a in e.get('starts',[e])])+'\n'
    private=json.loads(safe_file(o/'private.json',(10 if extended else 4)*1024*1024))
    if private['manifest_sha256']!=s.digest((p/'manifest.json').read_bytes()):raise ValueError('Private manifest hash mismatch')
    replay=safe_file(o/'replay.mp4',10*1024*1024)
    if replay[4:8]!=b'ftyp':raise ValueError('Invalid MP4 container')
    return score,json.dumps(out,indent=2,ensure_ascii=False).encode(),log.encode(),replay,json.dumps(private).encode()
def heartbeat(c):
    c.execute("INSERT INTO settings VALUES('heartbeat',?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",(s.utc().isoformat(),))
def job(c,x):
    p=frozen(x['round'],x['manifest']); uid=pwd.getpwnam('hd-eval').pw_uid; gid=grp.getgrnam('hd-eval').gr_gid
    with tempfile.TemporaryDirectory(prefix=x['id']+'-',dir=SPOOL) as d:
        d=pathlib.Path(d);i=d/'input';o=d/'output';i.mkdir(mode=0o755);i.chmod(0o755);o.mkdir(mode=0o700);os.chown(o,uid,gid)
        for f in ['runner.py','interface.json',f"reference-{x['round']}.json",'manifest.json']:
            q=i/f;shutil.copyfile(p/f,q);q.chmod(0o444)
        policy=i/'policy.onnx'
        h=hashlib.sha256()
        with c.blobopen('uploads','policy',x['rowid'],readonly=True) as blob,policy.open('xb') as f:
            while data:=blob.read(s.BLOB_CHUNK_BYTES):
                h.update(data);f.write(data)
        policy.chmod(0o444)
        if h.hexdigest()!=x['policy_sha']:raise ValueError('Stored policy digest changed')
        unit='hd-eval-'+d.name
        # FFmpeg sizes its thread pool from visible CPUs, independent of CPUQuota.
        # Match that view to our three-core quota and keep the normal 48-task limit.
        cpus = ' '.join(map(str, sorted(os.sched_getaffinity(0))[:3]))
        cmd=['systemd-run','--quiet','--wait','--collect','--service-type=exec','--unit='+unit,
             '-p','PartOf=hd-worker.service','-p','User=hd-eval','-p','Group=hd-eval','-p','NoNewPrivileges=yes','-p','PrivateNetwork=yes','-p','PrivateIPC=yes','-p','PrivateDevices=yes','-p','PrivateTmp=yes','-p','ProtectHome=yes',
             '-p','ProtectSystem=strict','-p','ProtectProc=invisible','-p','RestrictAddressFamilies=AF_UNIX','-p','InaccessiblePaths=/var/lib/humanoid-dance -/run/dbus','-p','TemporaryFileSystem=/run/systemd:ro',
             '-p',f'BindReadOnlyPaths={i}:/mnt/hd-in','-p',f'BindPaths={o}:/mnt/hd-out','-p','ReadWritePaths=/mnt/hd-out',
             '-p','CPUAffinity='+cpus,'-p','MemoryMax=2400M','-p','CPUQuota=300%','-p','TasksMax=48','-p','RuntimeMaxSec=300','-p','LimitFSIZE=12582912',
             '-p','CapabilityBoundingSet=','-p','ProtectKernelTunables=yes','-p','ProtectKernelModules=yes','-p','RestrictSUIDSGID=yes',
             '-p','StandardOutput=null','-p','StandardError=journal',
             '--setenv=PYTHONDONTWRITEBYTECODE=1','--setenv=OPENBLAS_NUM_THREADS=1',sys.executable,'/mnt/hd-in/runner.py','run','--asset',str(ASSET),
             '--interface','/mnt/hd-in/interface.json','--suite','/mnt/hd-in/manifest.json','--onnx','/mnt/hd-in/policy.onnx',
             '--reference',f"/mnt/hd-in/reference-{x['round']}.json",'--out','/mnt/hd-out','--source-sha',x['source_sha']]
        print(f'launch {x["id"]} generation={x["generation"]} {unit}',flush=True)
        # Test-only worker delay can be set by a root operator. It can never be provided by an entrant.
        delay=PRIVATE/'test-delay-seconds'
        if delay.is_file():time.sleep(min(int(delay.read_text()),20))
        proc=subprocess.Popen(cmd)
        try:
            while proc.poll() is None:
                heartbeat(c);time.sleep(.35)
        finally:
            if proc.poll() is None:
                subprocess.run(['systemctl','stop',unit+'.service'],check=False)
        if proc.returncode:
            if (o/'rejected.json').exists():
                why=json.loads(safe_file(o/'rejected.json',1024))['reason']
                return ('rejected',why if why in REJECTS else 'onnx_runtime_rejected',None)
            return ('error','worker_runtime_error',None)
        return ('scored',None,sanitized(o,x,p))
def main():
    SPOOL.mkdir(exist_ok=True,mode=0o700)
    PRIVATE.mkdir(exist_ok=True,mode=0o700)
    lock=(PRIVATE/'worker.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for old in SPOOL.iterdir():
        if old.is_dir() and not old.is_symlink():
            subprocess.run(["systemctl","stop","hd-eval-"+old.name+".service"],capture_output=True,check=False)
            shutil.rmtree(old)
    for r in s.ROUNDS:frozen(r)
    with s.db() as c:
        with s.txn(c):
            interrupted=c.execute("SELECT id FROM uploads WHERE state='running'").fetchall()
            for x in interrupted:s.audit(c,'worker','restart_recovered',x[0])
            c.execute("UPDATE uploads SET state='queued',reason=NULL WHERE state='running'")
        while True:
            heartbeat(c)
            with s.txn(c):
                x=c.execute("SELECT rowid,id,round,source_sha,policy_sha,generation,manifest FROM uploads WHERE state='queued' ORDER BY ts,id LIMIT 1").fetchone()
                if x:
                    c.execute("UPDATE uploads SET state='running' WHERE id=?",(x['id'],))
                    s.audit(c,'worker','running',x['id'],str(x['generation']))
            if not x:
                time.sleep(.6);continue
            try:stand,reason,data=job(c,x)
            except Exception as err:
                print(f'{x["id"]} {type(err).__name__} {err}',flush=True)
                stand,reason,data='error','worker_runtime_error',None
            with s.txn(c):
                args=(stand,reason,x['id'],x['generation'])
                if not data:
                    c.execute('UPDATE uploads SET state=?,reason=? WHERE id=? AND generation=?',args)
                else:
                    score,out,log,replay,private=data
                    c.execute('UPDATE uploads SET score=?,release_json=?,log=?,replay=?,state=?,reason=? WHERE id=? AND generation=?',(score,out,log,replay,*args))
                    c.execute('INSERT INTO private_results VALUES(?,?,?)',(x['id'],x['generation'],private))
                s.audit(c,'worker',stand,x['id'],reason or f'generation={x["generation"]}')
                if stand == 'scored' and data:
                    approve_evidence(c, x['id'], x['generation'])
            print(f'{x["id"]} {stand}',flush=True)
if __name__=='__main__':main()
