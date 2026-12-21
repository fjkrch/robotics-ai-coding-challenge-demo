"""Root-owned service. The ledger is read-only. ONNX runs only in the isolated hd-eval unit."""
import datetime,fcntl,json,hashlib,os,grp,pwd,sqlite3,pathlib,subprocess,sys,shutil,tempfile,math,re,stat,time,secrets
from pathlib import Path
BASE=Path(__file__).resolve().parent
VAR=Path('/var/lib/humanoid-dance')
DB=VAR/'db/portal.sqlite'
SNAP=VAR/'private/pilot-submission-v7/R1'
PRIVATE=VAR/'private/strict-r1-01'
DEST=VAR/'strict-scores'
SPOOL=Path('/run/hd-strict-jobs')
VER='strict-r1-01'
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def ensure(cond):
 if not cond:raise ValueError('Integrity or coverage failure')
def atomic(p,data,public=False):
 with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
  f.write(json.dumps(data,sort_keys=True,allow_nan=False).encode())
  if public:os.fchown(f.fileno(),0,grp.getgrnam('hdportal').gr_gid);os.fchmod(f.fileno(),0o640)
  f.flush();os.fsync(f.fileno())
 os.replace(f.name,p)
def init():
 ensure(os.geteuid()==0)
 os.umask(0o077)
 for d in [SPOOL,PRIVATE,DEST]:
  d.mkdir(mode=0o700,exist_ok=True)
  ensure(not d.is_symlink() and d.stat().st_uid==0)
 os.chown(DEST,0,grp.getgrnam('hdportal').gr_gid);os.chmod(DEST,0o750)
 hashes=json.loads((BASE/'engine-hashes.json').read_bytes())
 for name,digest in hashes.items():ensure(hashfile(BASE/'engine'/name)==digest)
 for name in ('interface.json','reference-R1.json','runner.py'):
  ensure(hashfile(SNAP/name)==hashes['v8_reference.py' if name=='runner.py' else 'kit/'+name])
 manifest=SNAP/'manifest.json'
 config=PRIVATE/'cases.json'
 signature=dict(base=hashfile(manifest),engine=hashfile(BASE/'engine-hashes.json'),profiles=hashfile(BASE/'profiles.json'))
 if not config.exists():
  scenes=[dict(x,tier='reference',latency=0,gyro_bias=0) for x in json.loads(manifest.read_bytes())['scenarios']]
  ensure(len(scenes)==3)
  used={v for sc in scenes for v in (sc['terrain_seed'],sc['domain_seed'])}
  def seed():
   while True:
    n=secrets.randbelow(2**31-10000000)+10000000
    if n not in used:used.add(n);return n
  for row in json.loads((BASE/'profiles.json').read_bytes()):
   scenes.append(dict(row,terrain_seed=seed(),domain_seed=seed(),label=row['tier']))
  atomic(config,dict(signature=signature,scenes=scenes))
 obj=json.loads(config.read_bytes())
 ensure(obj['signature']==signature and len(obj['scenes'])==6)
 return config,hashes
def run(c,x,config,hashes):
 with tempfile.TemporaryDirectory(prefix='g1-',dir=SPOOL) as d:
  d=Path(d);i=d/'input';o=d/'output'
  i.mkdir();i.chmod(0o755);o.mkdir();os.chown(o,pwd.getpwnam('hd-eval').pw_uid,grp.getgrnam('hd-eval').gr_gid)
  (i/'kit').mkdir();(i/'kit').chmod(0o755)
  for name in hashes:
   shutil.copyfile(BASE/'engine'/name,i/name);(i/name).chmod(0o444)
  shutil.copyfile(config,i/'cases.json');(i/'cases.json').chmod(0o444)
  policy=i/'policy.onnx'
  with c.blobopen('uploads','policy',x['rowid'],readonly=True) as blob,policy.open('xb') as f:
   while data:=blob.read(1024*1024):f.write(data)
  ensure(hashfile(policy)==x['policy_sha']);policy.chmod(0o444)
  unit='hd-strict-'+d.name
  cmd=['systemd-run','--quiet','--wait','--collect','--service-type=exec','--unit='+unit]
  for spec in ['User=hd-eval','Group=hd-eval','NoNewPrivileges=yes','PrivateNetwork=yes','PrivateIPC=yes',
    'PrivateDevices=yes','PrivateTmp=yes','ProtectHome=yes','ProtectSystem=strict','ProtectProc=invisible',
    'RestrictAddressFamilies=AF_UNIX','InaccessiblePaths=/var/lib/humanoid-dance -/run/dbus','TemporaryFileSystem=/run/systemd:ro',
    f'BindReadOnlyPaths={i}:/mnt/hd-in',f'BindPaths={o}:/mnt/hd-out','ReadWritePaths=/mnt/hd-out',
    'MemoryMax=2400M','CPUQuota=150%','Nice=8','TasksMax=48','RuntimeMaxSec=300','LimitFSIZE=12582912',
    'CapabilityBoundingSet=','ProtectKernelTunables=yes','ProtectKernelModules=yes','RestrictSUIDSGID=yes','StandardOutput=null','StandardError=journal']:
   cmd+=['-p',spec]
  cmd+=['--setenv=OPENBLAS_NUM_THREADS=1',sys.executable,'-B','/mnt/hd-in/engine.py']
  print('Evaluating',x['id'],unit,flush=True)
  subprocess.run(cmd,check=True,timeout=320)
  with os.fdopen(os.open(o/'points.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
   a=os.fstat(f.fileno());ensure(stat.S_ISREG(a.st_mode) and a.st_nlink==1 and 0<a.st_size<65000)
   out=json.loads(f.read(65000))
  ensure(out['model']==x['policy_sha'] and out['suite']==hashfile(config) and out['version']==VER and out['round']=='R1')
  rows=out['rows'];ensure(len(rows)==24)
  caps=dict(joints=30,feet=10,wrists=5,completion=10,velocity=6,smoothness=4,tilt=15,contact=10,slip=10)
  prior=json.loads(x['release_json'])
  ensure(prior['lineage']['policy_sha256']==x['policy_sha'])
  pts=[];finished=0
  for ix,a in enumerate(rows):
   e,j=divmod(ix,4)
   n=896-[0,256,448,640][j]
   ensure(a['trial']==f'{e}-{j}' and a['frames']==n and type(a['completed'])==int and 0<=a['completed']<=n)
   ensure(a['stop'] in ('clip_complete','lost_balance','nonfinite_simulation') and (a['stop']=='clip_complete')==(n==a['completed']))
   ensure(all(type(a[k]) in (float,int) and 0<=a[k]<=cap for k,cap in caps.items()))
   ensure(abs(10*a['completed']/n-a['completion'])<1e-6)
   total=sum(a[k] for k in caps)
   ensure(abs(total-a['preview'])<1e-6)
   if e<3:
    prev=prior['environments'][e]['starts'][j]
    ensure(prev['completed_frames']==a['completed'] and abs(prev['technical']-a['original'])<1e-5)
   pts.append(total);finished+=int(a['stop']=='clip_complete')
  receipt=dict(version=VER,id=x['id'],policy_sha=x['policy_sha'],generation=x['generation'],score=round(sum(pts)/len(pts),6),completed=finished,cases=len(pts),verified=12)
  name=x['id']+'-'+str(x['generation'])+'.json'
  atomic(PRIVATE/name,dict(receipt=receipt,output=out,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
  atomic(DEST/name,receipt,True)
  print(x['id'],'strict',receipt['score'],'complete',finished,'verified',12,flush=True)
def main():
 config,hashes=init()
 ensure(DB.is_file() and not DB.is_symlink())
 lock=(PRIVATE/'coordinator.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=6) as c:
  c.row_factory=sqlite3.Row
  c.execute('pragma query_only=on')
  entries=c.execute("""select rowid,id,policy_sha,generation,release_json from uploads
    where round='R1' and state='scored' and manifest='pilot-submission-v7'
    order by approved desc,ts""").fetchall()
  for x in entries:
   ensure(re.fullmatch(r'T[0-9]{2}-R1-[0-9]{2,4}',x['id']) is not None)
   name=x['id']+'-'+str(x['generation'])+'.json'
   path=DEST/name
   if path.is_file():
    existing=json.loads(path.read_bytes())
    if existing['policy_sha']==x['policy_sha'] and existing['version']==VER:continue
   flag=PRIVATE/(name+'.failed')
   if '--check' not in sys.argv and flag.exists() and time.time()-flag.stat().st_mtime<300:continue
   try:run(c,x,config,hashes)
   except Exception as err:
    flag.touch()
    print('ERROR',x['id'],type(err).__name__,flush=True)
    if '--check' in sys.argv:raise
if __name__=='__main__':main()
