from coordinator import *
def publish(only_changes=False):
 os.umask(0o077)
 with (PRIVATE/'publication.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _publish(only_changes)
def _publish(only_changes):
 with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=5) as c:
  c.row_factory=sqlite3.Row
  c.execute('pragma query_only=on')
  c.execute('begin')
  now=datetime.datetime.now(datetime.timezone.utc)
  conf=c.execute("select published,release_at from rounds where id='R1'").fetchone()
  if conf['published'] or (conf['release_at'] and datetime.datetime.fromisoformat(conf['release_at'])>now):
   print('Publication gate closed');return
  entries={}
  for x in c.execute("""SELECT u.id,u.team,u.policy_sha,u.generation,v.id as selected FROM uploads u
     LEFT JOIN selections v ON v.team=u.team AND v.round=u.round
     WHERE u.round='R1' AND u.state='scored' AND u.approved=1 AND u.manifest='pilot-submission-v7'
     ORDER BY u.team, CASE WHEN u.id=v.id THEN 0 ELSE 1 END, u.n DESC"""):
   if x['team'] in entries:continue
   ensure(re.fullmatch(r'T[0-9]{2}-R1-[0-9]{2,4}',x['id']) and x['id'].startswith(x['team']+'-'))
   p=DEST/(x['id']+'-'+str(x['generation'])+'.json')
   if not p.is_file():continue
   a=json.loads(p.read_bytes())
   ensure(all(a[k]==x[k] for k in ('id','policy_sha','generation')))
   ensure(a['version']==VER and a['verified']==12 and a['cases']==24 and 0<=a['completed']<=24 and 0<=a['score']<=100)
   entries[x['team']]=a
  board=DEST/'leaderboard-R1.json'
  if only_changes and board.is_file():
   try:old=json.loads(board.read_bytes())
   except ValueError:old=None
   if isinstance(old,dict) and old.get('version')==VER and old.get('entries')==entries and old.get('utc'):
    return
  obj=dict(version=VER,utc=now.isoformat(timespec='seconds'),entries=entries)
  atomic(board,obj,True)
  print(obj['utc'],'R1 published',[(t,a['score'],a['completed']) for t,a in entries.items()])
if __name__=='__main__':publish('--if-changed' in sys.argv)
