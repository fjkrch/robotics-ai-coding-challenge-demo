import datetime as dt,io,json,pathlib,re
import pytest
from portal import store as s
from portal import auth
from portal.app import create_app
from kit import runner as ev
@pytest.fixture
def clean(monkeypatch,tmp_path):
    monkeypatch.setattr(s,'STATE',tmp_path);monkeypatch.setattr(s,'DB',tmp_path/'portal.sqlite')
    s.init()
    a=create_app()
    a.config['TESTING']=True
    return a,json.loads((tmp_path/'operator-accounts.json').read_text())
def login(a,n,password):
    c=a.test_client()
    c.get('/login')
    with c.session_transaction() as ss: t=ss['csrf']
    assert c.post('/login',data={'csrf':t,'username':n,'password':password}).status_code==302
    c.get('/',follow_redirects=True)
    with c.session_transaction() as ss:t=ss['csrf']
    return c,t
def test_private_unauthenticated(clean):
    a,accounts=clean
    c=a.test_client()
    guide = c.get('/handoff')
    assert guide.status_code == 200
    for name in ('GVHMR', 'GMR', 'runner.py', 'test_submission.sh',
                 'practice.json', 'reference-R1.json', 'reference-R2.json'):
        assert name in guide.get_data(as_text=True)
    assert b'discord' not in guide.data.lower()
    sign_in = c.get('/login')
    assert b'/manual' in sign_in.data and b'discord' not in sign_in.data.lower()
    for route, expected in (
        ('/manual', b'Sign In to the Portal'),
        ('/manual/connect-vm', b'VM_USER@VM_HOST'),
        ('/manual/starter-kit', b'~/humanoid-dance-bootstrap/kit'),
        ('/manual/starter-kit?r=R2', b'~/dance-r2'),
        ('/manual/submit?r=R2', b'~/dance-work/temple.onnx'),
        ('/manual/practice?r=R1', b'~/dance-work/example.onnx'),
        ('/manual/practice', b'test_submission.sh'),
        ('/manual/submit', b'Submit Entry'),
        ('/manual/results', b'Select for Judging'),
        ('/manual/leaderboard', b'Search Teams'),
        ('/manual/schedule', b'Technical handover'),
    ):
        response = c.get(route)
        assert response.status_code == 200 and expected in response.data, route
        assert b'discord' not in response.data.lower(), route
    assert c.get('/manual/unknown').status_code == 404
    vm_guide = c.get('/manual/connect-vm').get_data(as_text=True)
    assert 'email the VM hostname' in vm_guide and 'SSH key' in vm_guide
    assert 'Team Workspace' not in vm_guide
    assert c.get('/starter-kit.zip').status_code==302
    assert c.get('/admin').status_code==302
    assert c.get('/api/receipts/T01-R1-01').status_code==401
    assert c.post('/api/submissions').status_code==403


def test_login_limits_expire_and_use_server_time(clean, monkeypatch):
    app, accounts = clean
    now = dt.datetime(2026, 12, 12, tzinfo=dt.timezone.utc)
    monkeypatch.setattr(s, 'utc', lambda: now)
    monkeypatch.setattr(auth, 'LOGIN_ACCOUNT_LIMIT', 2)
    client = app.test_client()
    client.get('/login')
    with client.session_transaction() as session_data:
        csrf = session_data['csrf']

    def submit(password):
        return client.post('/login', data={'username': 'team01', 'password': password, 'csrf': csrf})

    assert submit('fixture-incorrect').status_code == 401
    assert submit('fixture-incorrect').status_code == 401
    limited = submit(accounts['team01'])
    assert limited.status_code == 429
    assert int(limited.headers['Retry-After']) == auth.LOGIN_WINDOW_SECONDS
    now += dt.timedelta(seconds=auth.LOGIN_WINDOW_SECONDS)
    assert submit(accounts['team01']).status_code == 302


def test_session_revocation_and_credential_change(clean):
    app, accounts = clean
    client, csrf = login(app, 'team01', accounts['team01'])
    with client.session_transaction() as session_data:
        token = session_data['auth_token']
    with s.db() as connection:
        session_row = connection.execute('SELECT token_hash FROM auth_sessions').fetchone()
        assert session_row['token_hash'] == s.digest(token.encode())
    assert client.post('/logout', data={'csrf': csrf}).status_code == 302
    with s.db() as connection:
        assert auth.account(connection, token) is None
        assert connection.execute('SELECT COUNT(*) FROM auth_sessions').fetchone()[0] == 0
    client, _ = login(app, 'team01', accounts['team01'])
    from werkzeug.security import generate_password_hash

    with s.db() as connection:
        connection.execute("UPDATE users SET hash=? WHERE id='team01'", (generate_password_hash('fixture-new'),))
    assert client.get('/api/receipts/T01-R1-01').status_code == 401


def test_public_https_controls(clean, monkeypatch):
    monkeypatch.setenv('DANCE_PUBLIC_HOST', 'dance.example.org')
    app = create_app()
    with app.test_client() as client:
        secure = client.get('/login', base_url='https://dance.example.org')
        assert secure.status_code == 200
        cookie = secure.headers['Set-Cookie']
        assert cookie.startswith('__Host-dance-session=')
        assert all(flag in cookie for flag in ('Secure', 'HttpOnly', 'SameSite=Strict', 'Path=/'))
        assert 'Domain=' not in cookie
        assert secure.headers['Strict-Transport-Security'] == 'max-age=31536000'
        assert secure.headers['X-Frame-Options'] == 'DENY'
        assert secure.headers['Cross-Origin-Resource-Policy'] == 'same-origin'
        assert client.get('/login', base_url='http://dance.example.org').status_code == 400
        assert client.get('/login', base_url='https://other.example.org').status_code == 400


def test_role_pages_and_private_artifacts(clean):
    a,ac=clean
    t,csrf=login(a,'team01',ac['team01'])
    for p in ('/','/history','/submit','/leaderboard','/kit','/rules'):
        res=t.get(p); assert res.status_code==200,(p,res.data[:300])
        assert b'<html lang="en">' in res.data
        assert b'discord' not in res.data.lower(), p
        assert not re.search(r'[\u0e00-\u0e7f]', res.get_data(as_text=True)), p
    assert 'Team Workspace' not in t.get('/').get_data(as_text=True)
    assert t.get('/connection').headers['Location'] == '/manual/connect-vm'
    assert t.get('/admin').status_code==403
    assert t.post('/ops/publish',data={'csrf':csrf,'ordered_teams':'T01'}).status_code==403
    o,_=login(a,'organizer',ac['organizer'])
    assert all(o.get(p).status_code==200 for p in ['/admin','/settings','/admin?r=R2'])
    admin = o.get('/admin?team=T01&r=R1&state=queued').get_data(as_text=True)
    for heading in ('Evaluation Queue and Results', 'Team Workspace', 'File Validation',
                    'Evaluator Incidents', 'Publish Preliminary Round Results'):
        assert heading in admin
    assert 'Reachability pending' in admin
    assert 'value="T01" selected' in admin and 'value="queued" selected' in admin
    assert 'disabled>Publish Trial Results' in admin
    j,_=login(a,'judge-a',ac['judge-a'])
    judge_page = j.get('/judge')
    assert judge_page.status_code==200 and b'Final Round Judging' in judge_page.data
    assert not re.search(r'[\u0e00-\u0e7f]', judge_page.get_data(as_text=True))
    assert j.get('/result/T01-R1-01').status_code==404
def test_receipt_retry_and_quota(clean):
    a,ac=clean
    t,csrf=login(a,'team01',ac['team01'])
    with s.db() as c:c.execute("INSERT INTO settings VALUES('clock','2026-12-15T19:00:00+07:00')")
    def upload(b,policy=True):
        data={'confirm':'yes','source':(io.BytesIO(b),'a.py')}
        if policy:data['policy']=(io.BytesIO(b'example-placeholder-ONNX-bytes'),'policy.onnx')
        return t.post('/api/submissions',data=data,headers={'Accept':'application/json','X-CSRF-Token':csrf})
    assert upload(b'1',False).status_code==422
    first=upload(b'1');assert first.status_code==201
    rid=first.json['receipt']['id']
    with s.db() as c:
        c.execute("UPDATE uploads SET score=87.25,state='scored' WHERE id=?",(rid,))
    repeated=upload(b'1')
    assert repeated.status_code==200 and repeated.json['receipt']['id']==rid
    assert repeated.json['receipt']['score'] is None
    assert t.get('/api/receipts/'+rid).json['receipt']['score'] is None
    other,_=login(a,'team02',ac['team02'])
    assert other.get('/api/receipts/'+rid).status_code==404
    assert upload(b'2').status_code==201 and upload(b'3').status_code==201 and upload(b'4').status_code==409
    assert t.post('/api/select/T01-R1-01',data={'csrf':csrf}).status_code==303
    with s.db() as c:
        c.execute("UPDATE settings SET v='2026-12-16T12:00:00+07:00' WHERE k='clock'")
        assert not s.open_round(c,'R1')
    assert t.post('/api/select/T01-R1-02',data={'csrf':csrf}).status_code==409
def set_finalists(c, ids=('T01','T02','T03','T04')):
    c.execute("UPDATE rounds SET published='2026-12-16T13:00:00+07:00' WHERE id='R1'")
    c.executemany("INSERT INTO decisions(round,team,rank,advanced) VALUES('R1',?,?,1)",
                  [(team,rank) for rank,team in enumerate(ids,1)])

def test_event_clock_settings(clean):
    for r,date,utc in [('R1','2026-12-16T12:00:00+07:00','2026-12-16T05:00:00+00:00'),('R2','2026-12-18T08:00:00+07:00','2026-12-18T01:00:00+00:00')]:
        assert dt.datetime.fromisoformat(date)==dt.datetime.fromisoformat(s.ROUNDS[r]['deadline'])
        assert s.ROUNDS[r]['deadline']==utc
        with s.db() as c:
            c.execute("INSERT INTO settings VALUES('clock',?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",((dt.datetime.fromisoformat(date)-dt.timedelta(microseconds=1)).isoformat(),))
            if r=='R2':
                assert not s.open_round(c,r)
                c.execute("INSERT INTO settings VALUES('temple_authorized','yes')")
                assert not s.open_round(c,r)
                set_finalists(c)
            assert s.open_round(c,r)
            c.execute("UPDATE settings SET v=? WHERE k='clock'",(date,))
            assert not s.open_round(c,r)
def test_feature_layout_and_optional_privileged_values():
    import numpy as np
    c=ev.read(pathlib.Path('kit/interface.json'))
    assert [(x['offset'],x['size']) for x in c['observations']]==[(0,3),(3,3),(6,3),(9,2),(11,23),(34,23),(57,23)]
    q=np.linspace(-.28,.3,23,dtype=np.float64);dq=np.linspace(-1.5,1.5,23,dtype=np.float32)
    baseline=ev.feature_builder(q,dq)
    sample=dict(base_ang_vel=[0]*3,projected_gravity=[0,0,-1],command=[0]*3,phase=[0,1],joint_pos=q-ev.DEFAULT,joint_vel=dq,actions=[0]*23)
    np.testing.assert_array_equal(ev.deployment_format(sample),baseline)
    for field in ('root_height','contact','terrain','motion_token','reference_motion','action_history'):
        with pytest.raises(ValueError):ev.deployment_format({**sample,field:0})
    import copy
    for config in (dict(c['observations'][0],source='simulator truth'),dict(c['observations'][0],scale=.5),dict(c['observations'][0],field='ground_contact')):
        bad=copy.deepcopy(c)
        bad['observations'][0]=config
        with pytest.raises(ValueError):ev.verify_feature_contract(bad)
    bad=copy.deepcopy(c)
    bad['observations'].reverse()
    with pytest.raises(ValueError):ev.verify_feature_contract(bad)
    assert ev.verify_feature_contract(c) is c
    assert baseline.dtype==np.float32 and baseline.shape==(1,80)
    np.testing.assert_allclose(baseline[0,11:34],q-ev.DEFAULT)
    np.testing.assert_array_equal(baseline[0,34:57],dq)
    np.testing.assert_array_equal(baseline[0,57:],np.zeros(23))
    assert ev.feature_builder(q,dq,previous=np.ones(23),tick=224)[0,9]==1
    np.testing.assert_allclose(ev.targets(c,np.zeros(23)),ev.DEFAULT)
    for field in sample:
        with pytest.raises(ValueError):ev.deployment_format({k:v for k,v in sample.items() if k!=field})
    with pytest.raises(ValueError):ev.feature_builder(q[:22],dq)
    with pytest.raises(ValueError):ev.feature_builder([float('nan')]*23,dq)
def test_round_fixture_roles():
    p=pathlib.Path('kit')
    a,b=[ev.read(p/f'reference-{r}.json') for r in ('R1','R2')]
    assert a['motion_sha256']!=b['motion_sha256']
    assert (a['round'],b['round'])==('R1','R2')
    assert ev.sha(p/'reference-R1.json')!=ev.sha(p/'reference-R2.json')
    for ref,name,lengths in [(a,'Street',[896,640,448,256]),(b,'Temple',[1360,1028,680,332])]:
        assert ref['joint_order']==ev.JOINTS and ref['motion_sha256']==ev.MOTIONS[ref['round']]
        assert ref['label'].startswith(name) and ref['fps']==40
        assert len(ref['joints'])==len(ref['base_up'])==len(ref['stance'])==lengths[0]
        assert [len(x['joints']) for x in ev.start_refs(ref)]==lengths
        assert ev.feature_builder(ev.DEFAULT,[0]*23,tick=lengths[0]//2,round_id=ref['round'])[0,10]==-1
        assert all(x['qpos'][7:]==ref['joints'][x['tick']] for x in ref['pose_starts'])
    assert not s.WEIGHTS['R2'] and s.ROUNDS['R2']['advance'] is None
def test_manifest_does_not_invent_additional_uploads():
    spec=s.manifest()
    assert spec['staging'] is True and {x['id'] for x in spec['slots']}=={'source','policy'} and all(x['required'] for x in spec['slots'])
def test_schedule_separate_from_evidence_review(clean):
    app,ac=clean
    t,tc=login(app,'team01',ac['team01'])
    o,oc=login(app,'organizer',ac['organizer'])
    assert o.post('/ops/round?r=R1',data={'quota':'3','start':'2026-12-15T00:00:00+07:00','release_at':'2026-12-17T10:00:00+07:00','csrf':oc}).status_code==303
    with s.db() as c:c.execute("INSERT INTO settings VALUES('clock','2026-12-15T00:00:00+07:00')")
    x=t.post('/api/submissions?r=R1',data={'confirm':'yes','source':(io.BytesIO(b'fixture-code'),'pilot.py'),'policy':(io.BytesIO(b'staging-model-fixture'),'policy.onnx')},
             headers={'Accept':'application/json','X-CSRF-Token':tc})
    assert x.status_code==201
    rid=x.json['receipt']['id']
    with s.db() as c:c.execute("UPDATE uploads SET state='scored',approved=1,score=12,release_json=? WHERE id=?",(b'{"pilot":"test evidence"}',rid))
    assert t.get('/artifact/'+rid+'/score.json').status_code==404
    assert o.get('/artifact/'+rid+'/score.json').status_code==200
    with s.db() as c:c.execute("UPDATE settings SET v='2026-12-17T10:00:00+07:00' WHERE k='clock'")
    y=t.get('/artifact/'+rid+'/score.json')
    assert y.status_code==200 and y.json['pilot']=='test evidence'

def test_upload_count_hash_and_limit():
    import hashlib
    raw=b'a'*s.BLOB_CHUNK_BYTES+b'b'
    f=io.BytesIO(raw)
    assert s.hash_upload(f,len(raw))==(len(raw),hashlib.sha256(raw).hexdigest())
    assert f.tell()==0
    with pytest.raises(ValueError,match='file_too_large'):
        s.hash_upload(io.BytesIO(raw),len(raw)-1)
    assert s.manifest()['slots'][1]['limit']==100_000_000
    cfg=ev.read(pathlib.Path('kit/interface.json'))
    assert cfg['max_policy_bytes']==100_000_000


def test_kit_revalidates_only_after_authentication(clean,monkeypatch,tmp_path):
    a,accounts=clean
    kit=tmp_path/'kit.zip';kit.write_bytes(b'demo-zip-fixture')
    monkeypatch.setattr(s,'KIT',kit)
    t,_=login(a,'team01',accounts['team01'])
    first=t.get('/starter-kit.zip')
    assert first.status_code==200 and first.data==b'demo-zip-fixture'
    assert first.headers['Cache-Control']=='private, no-cache' and 'Cookie' in first.headers['Vary']
    tag=first.headers['ETag']
    same=t.get('/starter-kit.zip',headers={'If-None-Match':tag})
    assert same.status_code==304 and same.data==b'' and 'private' in same.headers['Cache-Control']
    no=a.test_client().get('/starter-kit.zip',headers={'If-None-Match':tag})
    assert no.status_code==302 and no.headers['Cache-Control']=='no-store'
def test_model_resume_organizer_only(clean):
    app,accounts=clean
    # Exercise file permissions during an open round, independently of the wall clock.
    with s.db() as db:db.execute("INSERT OR REPLACE INTO settings VALUES ('clock','2026-12-15T11:00:00+00:00')")
    t,csrf=login(app,'team01',accounts['team01'])
    o,oc=login(app,'organizer',accounts['organizer'])
    data={'confirm':'yes','source':(io.BytesIO(b'source'),'src.py'),'policy':(io.BytesIO(b'abcdefgh'),'net.onnx')}
    x=t.post('/api/submissions',data=data,headers={'X-CSRF-Token':csrf,'Accept':'application/json'})
    assert x.status_code==201
    route='/artifact/'+x.json['receipt']['id']+'/policy'
    assert t.get(route,headers={'Range':'bytes=2-4'}).status_code==403
    full=o.get(route);assert full.status_code==200 and full.data==b'abcdefgh'
    tag=full.headers['ETag']
    partial=o.get(route,headers={'Range':'bytes=2-4','If-Range':tag})
    assert partial.status_code==206 and partial.data==b'cde'
    assert partial.headers['Content-Range']=='bytes 2-4/8'
    assert partial.headers['Cache-Control']=='no-store'
    bad=o.get(route,headers={'Range':'bytes=10-20'})
    assert bad.status_code==416 and bad.headers['Content-Range']=='bytes */8'
    changed=o.get(route,headers={'Range':'bytes=2-4','If-Range':'"other"'})
    assert changed.status_code==200 and changed.data==b'abcdefgh'


def test_dance_trial_formula_and_clock():
    assert [ev.qscore(a,5,25) for a in (0,5,15,25,26)]==[1,1,.5,0,0]
    assert [ev.qscore(v,3,15) for v in (0,3,9,15,19)]==[1,1,.5,0,0]
    phase=lambda t:ev.feature_builder(ev.DEFAULT,[0]*23,tick=t)[0,9:11].tolist()
    assert phase(0)==phase(896) and phase(0)!=phase(24)
    assert phase(448)[1]==-1
    def trial(x):
        return dict(metrics={k:v*x for k,v in ev.WEIGHTS.items()},policy_inferences=1,physics_steps=10,completed_frames=int(x),total_frames=1,stop_reason='clip_complete' if x else 'lost_balance')
    assert ev.rollup([trial(1),trial(0),trial(0),trial(0)])['technical']==25.

def test_temple_organizer_control_and_schedule(clean,monkeypatch,tmp_path):
    app,accounts=clean
    kit=tmp_path/'starter-kit.zip'
    monkeypatch.setattr(s,'KIT',kit)
    kit.write_bytes(b'street')
    s.kit_for('R2').write_bytes(b'temple')
    t,h=login(app,'team01',accounts['team01'])
    a,g=login(app,'organizer',accounts['organizer'])
    with s.db() as c:c.execute("INSERT INTO settings VALUES('clock','2026-12-15T12:00:00+07:00')")
    def change(action):
        return a.post('/ops/'+action+'?r=R2',data=dict(csrf=g))
    assert b'Release Round 2' not in a.get('/settings?r=R2').data
    assert change('authorize-final').status_code==409
    assert t.post('/ops/authorize-final?r=R2',data=dict(csrf=h)).status_code==403
    assert t.get('/starter-kit.zip?r=R2').status_code==403
    assert t.get('/starter-kit.zip?r=R1').data==b'street'
    assert a.get('/starter-kit.zip?r=R2').data==b'temple'
    assert t.post('/api/submissions?r=R2',data=dict(csrf=h)).status_code==409
    assert a.post('/ops/round?r=R2',data=dict(csrf=g,quota=3,start='2026-12-16T15:00:00+07:00')).status_code==303
    with s.db() as c:
        c.execute("UPDATE settings SET v='2026-12-16T14:00:00+07:00' WHERE k='clock'")
        set_finalists(c)
    assert b'Release Round 2' in a.get('/settings?r=R2').data
    assert change('authorize-final').status_code==303
    assert t.get('/starter-kit.zip?r=R2').status_code==403
    with s.db() as c:
        c.execute("UPDATE settings SET v='2026-12-16T15:00:00+07:00' WHERE k='clock'")
        assert s.open_round(c,'R2')
    assert t.get('/starter-kit.zip?r=R2').data==b'temple'
    assert change('lock-final').status_code==303
    assert t.get('/starter-kit.zip?r=R2').status_code==403
    with s.db() as c:
        assert not s.open_round(c,'R2')
        c.execute("UPDATE settings SET v='2026-12-18T09:00:00+07:00' WHERE k='clock'")
    assert change('authorize-final').status_code==409

def test_no_cross_round_motions():
    for r in ['R1','R2']:
        ref=ev.read('kit/reference-'+r+'.json')
        ref['round']='R1' if r=='R2' else 'R2'
        with pytest.raises(ValueError):list(ev.start_refs(ref))

def test_published_qualifiers_only(clean,monkeypatch,tmp_path):
    app,accounts=clean
    monkeypatch.setattr(s,'KIT',tmp_path/'one.zip')
    s.kit_for('R2').write_bytes(b'final')
    t,h=login(app,'team01',accounts['team01'])
    other,h2=login(app,'team02',accounts['team02'])
    with s.db() as c:
        c.execute("INSERT INTO settings VALUES('temple_authorized','yes')")
        set_finalists(c,('T01','T03','T04','T05'))
    assert t.get('/starter-kit.zip?r=R2').data==b'final'
    assert other.get('/starter-kit.zip?r=R2').status_code==403
    assert other.post('/api/submissions?r=R2',data=dict(csrf=h2)).status_code==409
