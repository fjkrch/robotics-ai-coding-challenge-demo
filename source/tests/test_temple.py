from pathlib import Path
import re,json,hashlib,zipfile
project=Path(__file__).resolve().parents[1]
kit=project/'build/starter-kit-R2.zip'
def sha(b):return hashlib.sha256(b).hexdigest()
import io
from test_invariants import clean,login
from portal import store as s
from portal.app import temple_survival
def score(n):
    a={'lineage':{'round':'R2'},'environments':[]}
    for name in ['Baseline','Randomized A','Randomized B','Entry stance','Sensor delay','Support transfer']:
        starts=[]
        for tick in [0,332,680,1028]:
            ok=n>0;n-=1
            starts.append(dict(start_tick=tick,total_frames=1360-tick,completed_frames=1360-tick if ok else 0,stop_reason='clip_complete' if ok else 'lost_balance'))
        a['environments'].append(dict(environment=name,starts=starts))
    return a
def test_survival():
    for i in range(25):assert temple_survival(score(i))==dict(completed=i,passed=i>=18)
    bad=score(24);bad['environments'].pop();assert temple_survival(bad)==None
    bad=score(18);bad['environments'][0]['starts'][0]['completed_frames']=100
    assert not temple_survival(bad)['passed']
    assert not temple_survival(None)
def test_opens(clean):
    app,pw=clean
    cl,csrf=login(app,'organizer',pw['organizer'])
    def act(path,**kw):return cl.post('/ops/'+path,data=dict(csrf=csrf,**kw),headers={'Accept':'application/json'}).status_code
    board=[dict(team=f'T{i:02d}',submission=f'T{i:02d}-R1-01',completed=20,overall=74.72-rank)
           for rank,i in enumerate((1,3,5,7,2,4,6,8,9,10))]
    dest=s.STATE.parent/'strict-scores';dest.mkdir(exist_ok=True)
    entries={}
    order=' '.join(b['team'] for b in board)
    with s.db() as c:
        for b in board:
            key=b['team'];uid=b['submission']
            c.execute("INSERT INTO uploads(id,team,round,n,ts,source_name,policy_name,source_sha,policy_sha,source,policy,manifest,state,approved,score) VALUES (?,?,'R1',1,'2026-12-15T10:00:00+00:00','a','b','s','p',X'33',X'54','pilot-submission-v7','scored',1,99.9)",(uid,key))
            c.execute("INSERT INTO selections values(?,'R1',?)",(key,uid))
            entries[key]=dict(version='strict-r1-01',id=uid,policy_sha='p',generation=0,completed=b['completed'],cases=24,verified=12,score=b['overall'])
    (dest/'leaderboard-R1.json').write_text(json.dumps(dict(version='strict-r1-01',entries=entries,utc='2026-12-16T06:00:00+00:00')))
    assert act('clock?r=R2',time='2026-12-16T16:59:59+07:00')==200
    assert act('round?r=R2',quota=3,start='2026-12-16T17:00:00+07:00')==200
    assert act('publish?r=R1',ordered_teams=' '.join(reversed(order.split())),snapshot='strict-r1-01')==409
    assert act('publish?r=R1',ordered_teams=order,snapshot='strict-r1-01')==200
    assert act('authorize-final?r=R2')==200
    assert b'74.72' in cl.get('/leaderboard?r=R1').data
    sessions={i:login(app,'team%02d'%i,pw['team%02d'%i]) for i in range(1,11)}
    pdf=(s.ROOT/'docs/round-2-handoff.pdf').read_bytes()
    def submit(i,t,content=pdf,filename='tech.pdf',rnd='R2'):
        user,token=sessions[i]
        files={'csrf':token,'source':(io.BytesIO(b'print(1)'),'source.py'),'policy':(io.BytesIO(str(t).encode()),'policy.onnx'),'confirm':'yes'}
        if content is not None:files['report']=(io.BytesIO(content),filename)
        return user.post('/api/submissions?r='+rnd,data=files,headers={'Accept':'application/json'})
    assert b'The Temple leaderboard opens' in sessions[1][0].get('/leaderboard?r=R2').data
    assert submit(1,0).status_code==409
    assert sessions[1][0].get('/kit/round-2-handoff.pdf?r=R1').status_code==403
    assert cl.get('/kit/round-2-handoff.pdf?r=R2').data==pdf
    assert app.test_client().get('/kit/round-2-handoff.pdf?r=R2').status_code==302
    assert sessions[1][0].get('/starter-kit.zip?r=R2').status_code==403
    assert act('clock?r=R2',time='2026-12-16T17:00:00+07:00')==200
    assert b'up-report' in sessions[1][0].get('/submit?r=R2').data
    assert b'up-report' not in sessions[1][0].get('/submit?r=R1').data
    assert submit(1,1,rnd='R1').status_code==422
    assert submit(1,1,None).status_code==422
    assert submit(1,1,pdf,'tech.png').status_code==422
    assert submit(1,1,b'%PDF-1.4\x0ahello').status_code==422
    assert submit(1,1,pdf+b' '*(3*1024*1024)).status_code==422
    for i,(c,t) in sessions.items():
        eligible=i in (1,3,5,7)
        z=c.get('/starter-kit.zip?r=R2')
        assert z.status_code==(200 if eligible else 403)
        if eligible:assert sha(z.data)==sha(kit.read_bytes())
        guide=c.get('/kit/round-2-handoff.pdf?r=R2')
        assert (guide.data==pdf if eligible else guide.status_code==403)
        assert (b'Round 2 Handoff (PDF)' in c.get('/kit?r=R2').data)==eligible
        assert submit(i,1).status_code==(201 if eligible else 409)
    receipt=submit(1,1)
    assert receipt.status_code==200 and receipt.json['receipt']['report']=={'filename':'tech.pdf','sha256':sha(pdf)}
    assert submit(1,1,pdf+b' ').status_code==409
    route='/artifact/T01-R2-01/report.pdf'
    assert sessions[1][0].get(route).status_code==403 and sessions[3][0].get(route).status_code==404
    assert app.test_client().get(route).status_code==302
    data=cl.get(route)
    assert data.data==pdf and 'attachment' in data.headers['Content-Disposition'] and data.headers['Cache-Control']=='no-store'
    assert b'Download Technical Report' in cl.get('/result/T01-R2-01?r=R2').data
    assert sha(pdf).encode() in sessions[1][0].get('/result/T01-R2-01?r=R2').data
    assert submit(1,2).status_code==201 and submit(1,3).status_code==201 and submit(1,4).status_code==409
    a,token=sessions[1]
    assert a.post('/api/select/T01-R2-01',data={'csrf':token}).status_code==303
    for n in [17,18]:
        with s.db() as c:c.execute("UPDATE uploads SET state='scored',approved=1,release_json=? WHERE id='T01-R2-01'",(json.dumps(score(n)),))
        assert act('safety?r=R2',team='T01',status='approved',note='test')==(409 if n==17 else 200)
    assert a.post('/api/select/T01-R2-02',data={'csrf':token}).status_code==303
    with s.db() as c:assert c.execute("select safety from decisions where round='R2' and team='T01'").fetchone()[0]=='pending'
    assert act('clock?r=R2',time='2026-12-18T08:00:00+07:00')==200
    assert submit(3,2).status_code==409 and a.post('/api/select/T01-R2-01',data={'csrf':token}).status_code==409


    judge,jtoken=login(app,'judge-a',pw['judge-a'])
    assert act('publish?r=R2',ordered_teams='T01 T03 T05 T07')==409
    assert act('judge-release?r=R2')==409
    assert a.get('/leaderboard?r=R2').status_code==200
    assert a.get('/manual/leaderboard?r=R2').status_code==200
    assert b'08:00 ICT' in a.get('/?r=R2').data
    assert b'/leaderboard?r=R2' in a.get('/leaderboard?r=R1').data
    assert b'74.72' in a.get('/leaderboard?r=R1').data
    assert act('clock?r=R2',time='2026-12-18T07:59:59+07:00')==200
    for i in (1,3,5,7):
        user,key=sessions[i]
        rid=f'T{i:02d}-R2-01'
        assert user.post('/api/select/'+rid,data={'csrf':key}).status_code==303
        with s.db() as c:
            c.execute("UPDATE uploads SET state='scored',approved=1,release_json=?,score=91.23456,log='confidential',replay=X'41' WHERE id=?",(json.dumps(score(18)),rid))
    assert act('clock?r=R2',time='2026-12-18T08:00:00+07:00')==200
    assert act('safety?r=R2',team='T02',status='approved',note='test')==409
    for i in (1,3,5,7):
        assert act('safety?r=R2',team=f'T{i:02d}',status='approved' if i!=3 else 'denied',note='test')==200
    assert b'18/24' in cl.get('/admin?r=R2').data
    with s.db() as c:
        c.execute("UPDATE uploads SET score=90.00 WHERE id='T01-R2-01'")
        c.execute("UPDATE uploads SET score=96.10,state='scored',approved=1 WHERE id='T01-R2-02'")
        c.execute("UPDATE uploads SET score=99.25,state='scored',approved=0 WHERE id='T01-R2-03'")
        c.execute("UPDATE uploads SET score=97.10,release_json=? WHERE id='T03-R2-01'",(json.dumps(score(17)),))
        c.execute("UPDATE uploads SET state='running',approved=0 WHERE id='T05-R2-01'")
    board=a.get('/leaderboard?r=R2').data
    assert b'97.10' in board and b'90.00' in board and b'96.10' not in board and b'99.25' not in board
    assert board.index(b'97.10')<board.index(b'91.23')<board.index(b'90.00') and board.count(b'Awaiting score')==1
    assert b'<td>3</td>' in a.get('/leaderboard?r=R2&q=T01').data
    with s.db() as c:
        c.execute("UPDATE uploads SET state='running',approved=0 WHERE id='T01-R2-01'")
    assert b'96.10' in a.get('/leaderboard?r=R2').data
    with s.db() as c:
        c.execute("UPDATE uploads SET state='scored',approved=1 WHERE id IN ('T01-R2-01','T05-R2-01')")
        c.execute("UPDATE uploads SET release_json=? WHERE id='T03-R2-01'",(json.dumps(score(18)),))
    assert b'97.10' in a.get('/leaderboard?r=R2').data
    assert b'/ops/publish' not in cl.get('/admin?r=R2').data
    with s.db() as c:
        assert not s.config(c,'R2')['release_at']
        c.execute("UPDATE rounds SET release_at='2026-12-16T10:00:00+00:00' WHERE id='R2'")
    for when in ('08:59:59','09:00:00','13:00:00','23:59:59'):
        assert act('clock?r=R2',time='2026-12-18T'+when+'+07:00')==200
        for i in [1,3]:
            user=sessions[i][0];rid=f'T{i:02d}-R2-01'
            for path in ['/?r=R2','/submit?r=R2','/history?r=R2','/result/'+rid,'/result/'+rid+'?r=R1','/result/'+rid+'?r=R2','/manual/results?r=R2','/kit?r=R2','/handoff?r=R2','/rules?r=R2']:
                resp=user.get(path)
                assert resp.status_code==200,path
                if path in ('/rules?r=R2','/handoff?r=R2'):assert b'at least 18 of 24' in resp.data and b'13:00 ICT' in resp.data
                visible_html=resp.data.lower().replace(b'the six environments cover a baseline, two randomized surfaces, an offset starting posture, delayed sensors and a change in support. ',b'').replace("""To join the live G1 session, your selected entry must finish at least 18 of 24 portal runs (75%) and receive organizer approval. A higher-scoring team can miss the live final if it fails the safety check. The safety score is private. It never appears on the leaderboard or contributes to the technical score or live judging.""".lower().encode(),b'')
                for bad in [b'18 of 24' ,b'75%',b'18/24',b'91.23456',b'safety',b'survival',b'approved by organizer',b'not approved',b'confidential',b'evidence released',b'results pending release',b'threshold met']:
                    assert bad not in visible_html,(path,bad)
            htm=user.get('/leaderboard?r=R2').data.lower()
            assert b'97.10' in htm and b'90.00' in htm
            assert b'a higher score does not guarantee a place in the live final' in htm
            assert b'the safety score is private' in htm
            htm=htm.replace("""The safety score is private. It never appears on the leaderboard or contributes to the technical score or live judging.""".lower().encode(),b'')
            for bad in (b'75%',b'safety',b'survival',b'eligib',b'18/24',b'18 of 24',b'approved',b'denied',b'passed',b'failed',b'91.23456'):assert bad not in htm,bad
            js=user.get('/api/receipts/'+rid).json['receipt']
            assert not set(js)&{'safety','passed','completed','approved','score','reason','generation'}
            assert js['state']=='processed' and js['report']['sha256']==sha(pdf)
            for kind in ('score.json','replay.mp4','evaluator.log','private.json','source','policy','report.pdf'):
                assert user.get('/artifact/'+rid+'/'+kind).status_code in (403,404)
        if when=='13:00:00':
            import re
            assert b'action="/judge/J-' not in judge.get('/judge').data
            assert act('judge-release?r=R2')==200
            assert judge.get('/judge').data.count(b'action="/judge/J-')==3
            assert act('safety?r=R2',team='T03',status='approved',note='test')==200
            h=judge.get('/judge').data
            assert h.count(b'action="/judge/J-')==4 and b'<video' not in h and b'Download Technical Report' not in h and b'name="note"' not in h
            url=re.search(rb'action="(/judge/J-[A-F0-9]+)"',h)[1].decode()
            assert judge.get(url).status_code==405 and a.get(url).status_code==405
            assert judge.get('/artifact/T01-R2-01/report.pdf').status_code in (403,404)
            kw=dict(csrf=jtoken,flow=5,rhythm=4,transitions=3)
            assert judge.post(url,data=kw).status_code==303 and judge.post(url,data=kw).status_code==409
            assert b'12/15' in cl.get('/admin?r=R2').data

def test_three_limits(clean):
    from test_invariants import set_finalists
    app,pw=clean
    with s.db() as c:
        set_finalists(c,('T01','T03','T05','T07'))
        c.execute("insert or replace into settings values('clock','2026-12-16T17:02:00+07:00')")
        c.execute("insert or replace into settings values('temple_authorized','yes')")
    client,token=login(app,'team01',pw['team01'])
    pdf=(s.ROOT/'docs/round-2-handoff.pdf').read_bytes()
    # Pad a test PDF using whitespace before its terminal startxref marker.
    n=pdf.rindex(b'startxref')
    pdf=pdf[:n]+b' '*(3145728-len(pdf))+pdf[n:]
    fields={'confirm':'yes','csrf':token,'source':(io.BytesIO(b's'*16777216),'file.py'),
            'policy':(io.BytesIO(b'o'*100000000),'model.onnx'),'report':(io.BytesIO(pdf),'report.pdf')}
    resp=client.post('/api/submissions?r=R2',data=fields,headers={'Accept':'application/json','X-CSRF-Token':token})
    assert resp.status_code==201 and resp.json['receipt']['report']['sha256']==sha(pdf)
