import contextlib, datetime as dt, hashlib, json, os, pathlib, secrets, sqlite3
from zoneinfo import ZoneInfo

BLOB_CHUNK_BYTES=1024*1024
MAX_REQUEST_BYTES=120_000_000
MIN_STORAGE_RESERVE_BYTES=2*1024**3
ROOT=pathlib.Path(__file__).resolve().parents[1]
STATE=pathlib.Path(os.environ.get('DANCE_STATE',ROOT/'state'))
DB=STATE/'portal.sqlite'
KIT=pathlib.Path(os.environ.get('DANCE_KIT',ROOT/'build'/'starter-kit.zip'))
UTC=dt.timezone.utc
TZ=ZoneInfo('Asia/Bangkok')
ROUNDS={
    'R1':{'name':'Preliminary Round','clip':'Street','duration':'22.4','deadline':'2026-12-16T05:00:00+00:00','advance':4},
    'R2':{'name':'Round 2','clip':'Temple','duration':'34.0','deadline':'2026-12-18T01:00:00+00:00','advance':None},
}
WEIGHTS={'R1':{'joint':45,'continuity':20,'tilt':15,'contact':10,'slip':10},'R2':{}}
TEMPLE_LIVE=dt.datetime.fromisoformat('2026-12-18T13:00:00+07:00')
ITEMS={'robot':'Unitree G1 EDU 23-DoF revision and matching MJCF','interface':'Model interface and joint and actuator mapping','release':'Starter Kit, evaluator, and reference clips','scoring':'Score aggregation and release policy','safety':'Physical robot safety checklist and requirements','uploads':'Submission format, attempt limits, and result access'}
TEAM_SSH_INSTRUCTIONS='Connect by SSH using the access details provided by the organizers.'

def team_connection(value):
    # Older staging ledgers contain this default. Preserve organizer-entered instructions.
    if value == 'SSH ผ่านข้อมูลที่ได้รับจากผู้จัด':
        return TEAM_SSH_INSTRUCTIONS
    return value
def utc():return dt.datetime.now(UTC)
def digest(data):return hashlib.sha256(data).hexdigest()
def hash_upload(stream,max_bytes):
    h=hashlib.sha256(); n=0
    while data:=stream.read(BLOB_CHUNK_BYTES):
        n+=len(data)
        if n>max_bytes:raise ValueError('file_too_large')
        h.update(data)
    if not n:raise ValueError('empty_file')
    stream.seek(0)
    return n,h.hexdigest()
def store_blob(c,col,rowid,stream,expected):
    with c.blobopen('uploads',col,rowid) as blob:
        h=hashlib.sha256()
        while data:=stream.read(BLOB_CHUNK_BYTES):
            h.update(data);blob.write(data)
        if blob.tell()!=len(blob) or h.hexdigest()!=expected:
            raise ValueError('upload_changed')
def db():
    c=sqlite3.connect(DB,timeout=20,isolation_level=None)
    c.row_factory=sqlite3.Row
    c.execute('PRAGMA foreign_keys=ON');c.execute('PRAGMA busy_timeout=20000')
    return c
@contextlib.contextmanager
def txn(c):
    c.execute('BEGIN IMMEDIATE')
    try:
        yield
    except BaseException:
        c.rollback();raise
    else:c.commit()
def now(c):
    x=c.execute("SELECT v FROM settings WHERE k='clock'").fetchone()
    return dt.datetime.fromisoformat(x['v']) if x else utc()
def audit(c,actor,event,target='',detail=''):
    c.execute('INSERT INTO audit(ts,actor,event,target,detail) VALUES(?,?,?,?,?)',(utc().isoformat(),actor,event,target,detail))
def config(c,r):
    return dict(c.execute('SELECT * FROM rounds WHERE id=?',(r,)).fetchone())
def kit_for(r):
    return KIT if r=='R1' else KIT.with_name(KIT.stem+'-R2.zip')
def finalists_ready(c):
    if not config(c,'R1')['published']:
        return False
    count = c.execute("""SELECT COUNT(*) FROM decisions d JOIN teams t ON d.team=t.id
                        WHERE d.round='R1' AND d.advanced=1""").fetchone()[0]
    return count == ROUNDS['R1']['advance']
def authorized_round(c,r):
    return r=='R1' or (finalists_ready(c) and bool(c.execute("SELECT 1 FROM settings WHERE k='temple_authorized' AND v='yes'").fetchone()))
def available(c,r):
    if r=='R1':return True
    start=config(c,r)['start']
    return authorized_round(c,r) and (not start or now(c)>=dt.datetime.fromisoformat(start))
def open_round(c,r,at=None):
    conf=config(c,r); t=now(c) if at is None else at
    return authorized_round(c,r) and not conf['published'] and t<dt.datetime.fromisoformat(ROUNDS[r]['deadline']) and (not conf['start'] or t>=dt.datetime.fromisoformat(conf['start']))
def released(c,r):
    x=config(c,r)['release_at']
    return not x or now(c)>=dt.datetime.fromisoformat(x)
def team_health(row):
    if not row['checked_at'] or (utc()-dt.datetime.fromisoformat(row['checked_at'])).total_seconds()>1800:return 'unknown'
    return row['health']
def manifest():
    return json.loads((ROOT/'kit'/'submission.json').read_text(encoding='utf8'))
def init():
    from werkzeug.security import generate_password_hash
    STATE.mkdir(parents=True,exist_ok=True)
    c=db()
    c.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS settings(k TEXT PRIMARY KEY,v TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY,hash TEXT NOT NULL,role TEXT NOT NULL,team TEXT);
    CREATE TABLE IF NOT EXISTS teams(id TEXT PRIMARY KEY,name TEXT NOT NULL,machine TEXT,connection TEXT);
    CREATE TABLE IF NOT EXISTS rounds(id TEXT PRIMARY KEY,quota INTEGER NOT NULL DEFAULT 3,start TEXT,published TEXT,judge_release INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS uploads(id TEXT PRIMARY KEY, team TEXT NOT NULL REFERENCES teams(id), round TEXT NOT NULL REFERENCES rounds(id), n INTEGER NOT NULL, ts TEXT NOT NULL, source_name TEXT NOT NULL, policy_name TEXT NOT NULL, source_sha TEXT NOT NULL, policy_sha TEXT NOT NULL, source BLOB NOT NULL, policy BLOB NOT NULL, extras BLOB, manifest TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued', reason TEXT, approved INTEGER NOT NULL DEFAULT 0, generation INTEGER NOT NULL DEFAULT 0, score REAL, release_json BLOB, log BLOB,replay BLOB, UNIQUE(team,round,n),UNIQUE(team,round,source_sha,policy_sha));
    CREATE TABLE IF NOT EXISTS selections(team TEXT NOT NULL,round TEXT NOT NULL,id TEXT NOT NULL REFERENCES uploads(id), PRIMARY KEY(team,round));
    CREATE TABLE IF NOT EXISTS private_results(id TEXT NOT NULL REFERENCES uploads(id),generation INTEGER NOT NULL,details BLOB NOT NULL,PRIMARY KEY(id,generation));
    CREATE TABLE IF NOT EXISTS audit(i INTEGER PRIMARY KEY,ts TEXT,actor TEXT,event TEXT,target TEXT,detail TEXT);
    CREATE TABLE IF NOT EXISTS decisions(round TEXT,team TEXT,rank INTEGER,advanced INTEGER NOT NULL DEFAULT 0,safety TEXT NOT NULL DEFAULT 'pending',PRIMARY KEY(round,team));
    CREATE TABLE IF NOT EXISTS judge_marks(judge TEXT NOT NULL, id TEXT NOT NULL REFERENCES uploads(id),flow INTEGER,rhythm INTEGER,transitions INTEGER,note TEXT,ts TEXT,PRIMARY KEY(judge,id));
    CREATE TABLE IF NOT EXISTS checks(round TEXT,item TEXT,note TEXT NOT NULL,ts TEXT NOT NULL,PRIMARY KEY(round,item));
    CREATE TABLE IF NOT EXISTS runsets(id TEXT PRIMARY KEY REFERENCES uploads(id),manifest BLOB NOT NULL, reference BLOB NOT NULL, interface BLOB NOT NULL, runner BLOB NOT NULL, asset_sha TEXT NOT NULL);
    CREATE TRIGGER IF NOT EXISTS uploads_immutable BEFORE UPDATE OF id,team,round,n,ts,source_name,policy_name,source_sha,policy_sha,source,policy,extras,manifest ON uploads BEGIN SELECT RAISE(ABORT,'immutable receipt'); END;
    CREATE TRIGGER IF NOT EXISTS uploads_keep BEFORE DELETE ON uploads BEGIN SELECT RAISE(ABORT,'retain receipt'); END;
    CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit BEGIN SELECT RAISE(ABORT,'append-only audit'); END;
    CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit BEGIN SELECT RAISE(ABORT,'append-only audit'); END;
    """)
    if 'release_at' not in {x['name'] for x in c.execute('PRAGMA table_info(rounds)')}:
        c.execute('ALTER TABLE rounds ADD COLUMN release_at TEXT')
    columns={x['name'] for x in c.execute('PRAGMA table_info(teams)')}
    if 'health' not in columns:c.execute('ALTER TABLE teams ADD COLUMN health TEXT')
    if 'checked_at' not in columns:c.execute('ALTER TABLE teams ADD COLUMN checked_at TEXT')
    accounts={}
    with txn(c):
        for r in ROUNDS:c.execute('INSERT OR IGNORE INTO rounds(id) VALUES(?)',(r,))
        for i in range(1,11):
            t=f'T{i:02}'
            c.execute('INSERT OR IGNORE INTO teams(id,name,machine,connection) VALUES(?,?,?,?)',
                      (t,t,'bbl-robot-contestant-' + chr(96+i),TEAM_SSH_INSTRUCTIONS))
        for u,role,t in [(f'team{i:02}','contestant',f'T{i:02}') for i in range(1,11)]+[('organizer','organizer',None),('judge-a','judge',None),('judge-b','judge',None)]:
            if c.execute('SELECT 1 FROM users WHERE id=?',(u,)).fetchone(): continue
            pw=secrets.token_urlsafe(24);accounts[u]=pw
            c.execute('INSERT INTO users VALUES(?,?,?,?)',(u,generate_password_hash(pw),role,t))
    c.close()
    if accounts:
        p=STATE/'operator-accounts.json'
        fd=os.open(p,os.O_CREAT|os.O_WRONLY|os.O_EXCL,0o600)
        with os.fdopen(fd,'w') as f:json.dump(accounts,f)
    p=STATE/'session.key'
    if not p.exists():
        with os.fdopen(os.open(p,os.O_CREAT|os.O_WRONLY|os.O_EXCL,0o600),'wb') as f:f.write(secrets.token_bytes(48))
    if os.name!='nt':DB.chmod(0o660)
if __name__=='__main__':init()
