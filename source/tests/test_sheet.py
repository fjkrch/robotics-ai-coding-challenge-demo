from pathlib import Path
import sys,re,json,hashlib,zipfile
from test_invariants import clean,login,set_finalists
from test_temple import score
from portal import store as s
from kit import runner
from html.parser import HTMLParser

class Visible(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]
        self.skip=False
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style'):self.skip=True
    def handle_endtag(self,tag):
        if tag in ('script','style'):self.skip=False
    def handle_data(self,text):
        if not self.skip:self.parts.extend(text.split())

def seed(clean):
    app,pw=clean
    assert s.DB.parent==s.STATE and 'pytest' in str(s.DB).lower()
    with s.db() as c:
        set_finalists(c,('T01','T05','T03','T07'))
        c.execute("insert or replace into settings values('clock','2026-12-18T13:02:00+07:00')")
        c.execute("insert or replace into settings values('temple_authorized','yes')")
        c.execute("UPDATE rounds SET judge_release=1 WHERE id='R2'")
        for team,pts in [('T01',83.0),('T03',83.0),('T05',0),('T07',91.03)]:
            i=team+'-R2-01'
            c.execute("""insert into uploads(id,team,round,n,ts,source_name,policy_name,source_sha,policy_sha,source,policy,manifest,state,approved,score,release_json) values(?,?,'R2',1,'2026-12-17T03:00:00+00:00','demo.py','demo.onnx','s','p',X'33',X'54','temple-24-v1','scored',1,?,?)""",(i,team,pts,json.dumps(score(18))))
            c.execute("insert into selections values(?,'R2',?)",(team,i))
            c.execute("insert into decisions(round,team,safety) values('R2',?,'approved')",(team,))
    return app,pw

def test_score_and_receipt_do_not_change_when_review_changes(clean):
    app,pw=seed(clean)
    team,_=login(app,'team01',pw['team01'])
    paths=['/leaderboard?r=R2','/leaderboard?r=R2&q=T01','/result/T01-R2-01?r=R2','/history?r=R2','/api/receipts/T01-R2-01']
    initial=None
    for k,decision in [(0,'pending'),(17,'denied'),(18,'pending'),(18,'approved'),(24,'denied'),(24,'approved')]:
        with s.db() as c:
            c.execute("UPDATE uploads SET release_json=? WHERE id='T01-R2-01'",(json.dumps(score(k)),))
            c.execute("UPDATE decisions SET safety=? WHERE team='T01' AND round='R2'",(decision,))
        snapshot=[]
        for path in paths:
            response=team.get(path)
            assert response.status_code==200
            q=Visible();q.feed(response.get_data(as_text=True));snapshot.append(' '.join(q.parts))
        if not initial:initial=snapshot
        assert snapshot==initial, (k,decision)
        assert '83.00' in snapshot[0] and '83.00' in snapshot[1]
        assert all('Threshold met' not in x and 'Threshold not met' not in x for x in snapshot)

def test_tied_technical_ranks_and_a_verified_zero(clean):
    app,pw=seed(clean)
    team,_=login(app,'team01',pw['team01'])
    page=team.get('/leaderboard?r=R2').data
    assert page.count(b'<td>2</td>')==2
    assert page.count(b'<td>4</td>')==1
    assert b'<strong>0.00</strong>' in page and b'Awaiting score' not in page
    assert page.count(b'83.00')==2

def test_portal_accepts_sheet_range_and_discards_legacy_notes(clean):
    app,pw=seed(clean)
    judge,csrf=login(app,'judge-a',pw['judge-a'])
    team,_=login(app,'team01',pw['team01'])
    h=judge.get('/judge').data
    urls=re.findall(rb'action="(/judge/J-[A-F0-9]{12})"',h)
    assert len(urls)==4
    row=urls[0].decode()
    def send(x,note):
        return judge.post(row,data=dict(csrf=csrf,flow=x,rhythm=0,transitions=5,note=note)).status_code
    assert all(send(x,'sample')==422 for x in [-1,6,'2.5',''])
    assert b'name="note"' not in h and b'Technical Report assessment' not in h
    marker='judgement-for-this-judge-only'
    initial=team.get('/leaderboard?r=R2').data.split(b'<tbody>')[1].split(b'</tbody>')[0]
    assert send(5,marker)==303
    assert send(0,marker)==409
    assert team.get('/leaderboard?r=R2').data.split(b'<tbody>')[1].split(b'</tbody>')[0]==initial
    assert all(marker.encode() not in team.get(q).data for q in ['/leaderboard?r=R2','/result/T01-R2-01','/api/receipts/T01-R2-01','/history?r=R2'])
    with s.db() as c:
        r=c.execute("select flow,rhythm,transitions,note from judge_marks").fetchone()
        assert tuple(r)==(5,0,5,'')

def test_temple_reference_timing_and_right_foot_cue():
    kit=s.ROOT/'build/starter-kit-R2.zip'
    with zipfile.ZipFile(kit) as z:
        ref=json.loads(z.read('reference-R2.json'))
        assert z.read('runner.py')==(s.ROOT/'kit/runner.py').read_bytes()
        assert z.read('reference-R2.json')==(s.ROOT/'kit/reference-R2.json').read_bytes()
        starts=list(runner.start_refs(ref))
        assert [len(x['joints']) for x in starts]==[1360,1028,680,332]
        assert all(r==ref['joints'][0] for r in ref['joints'][:120])
        assert all(r==ref['joints'][-1] for r in ref['joints'][-120:])
        assert ref['dance_ticks']==[160,1200] and ref['stance'][320]==[True,False]
        assert runner.WEIGHTS==dict(joint=45,continuity=20,tilt=15,contact=10,slip=10)
