import sys,io,re,hashlib,json,ast,html,zipfile
from pathlib import Path
from test_sheet import clean,login,s,seed
from test_invariants import set_finalists
from test_temple import score
def test_private_organizer_review_never_changes_results(clean):
    app,pw=clean
    with s.db() as c:
        set_finalists(c,('T01','T03','T05','T07'))
        c.execute("insert or replace into settings values('clock','2026-12-16T17:02:00+07:00')")
        c.execute("insert or replace into settings values('temple_authorized','yes')")
    client,tk=login(app,'team01',pw['team01'])
    admin,csrf=login(app,'organizer',pw['organizer'])
    judge,jtk=login(app,'judge-a',pw['judge-a'])
    doc=(s.ROOT/'docs/round-2-handoff.pdf').read_bytes()
    def submit(num,report):
        body={'csrf':tk,'source':(io.BytesIO(b'src'),'file.py'),'policy':(io.BytesIO(bytes([num])),'model.onnx'),'confirm':'yes'}
        if report:body['report']=(io.BytesIO(doc),'technical.pdf')
        return client.post('/api/submissions?r=R2',data=body,headers={'Accept':'application/json'}).status_code
    assert submit(1,False)==422
    assert submit(1,True)==201 and submit(2,True)==201
    rid='T01-R2-01'
    assert client.post('/api/select/'+rid,data={'csrf':tk}).status_code==303
    def review(status='report_flagged',note='internal-evidence <script>1</script>',revision=0,user=admin,token=csrf,round='R2'):
        return user.post('/ops/report-review?r='+round,data=dict(csrf=token,id=rid,status=status,note=note,revision=revision),headers={'Accept':'application/json'}).status_code
    result=score(18)
    result.update(technical=77.1,weights=dict(joint=45,continuity=20,tilt=15,contact=10,slip=10),aggregation='trial_equal_starts_then_environments_v6')
    result['lineage'].update(provider='CPUExecutionProvider',evaluator='test',mujoco='test',feature_policy='g1-dance-80-v2')
    for env in result['environments']:
        env.update(technical=77.1,metrics={k:w*.771 for k,w in result['weights'].items()},completed_frames=sum(x['completed_frames'] for x in env['starts']),total_frames=sum(x['total_frames'] for x in env['starts']))
        for start in env['starts']:start.update(technical=77.1)
    with s.db() as c:
        c.execute("update uploads set score=77.1,approved=1,state='scored',release_json=? where id=?",(json.dumps(result),rid))
        c.execute("insert into decisions(round,team,safety) values('R2','T01','approved')")
    def state():
        with s.db() as c:
            return (tuple(c.execute("select score,approved,policy_sha,extras from uploads where id=?",(rid,)).fetchone()),c.execute("select safety from decisions where round='R2' and team='T01'").fetchone()[0],c.execute("select count(*) from judge_marks").fetchone()[0],client.get('/leaderboard?r=R2').data.split(b'<tbody>')[-1].split(b'</tbody>')[0])
    snap=state()
    assert admin.get('/artifact/'+rid+'/report.pdf').data==doc
    assert review(user=client,token=tk)==403 and review(user=judge,token=jtk)==403
    assert review(token='wrong') in (400,403)
    assert review(round='R1')==409
    assert review('report_confirmed')==409 and review('report_cleared')==409
    assert review('no-such-state')==422 and review(note='  ')==422 and review(note='a'*601)==422
    assert review()==200 and review()==409
    def latest():
        with s.db() as c:return c.execute("select max(i) from audit where target=? and event like 'report_%'",(rid,)).fetchone()[0]
    first=latest()
    assert review('report_confirmed',revision=0)==409
    assert review('report_confirmed',revision=first)==200 and state()==snap
    assert b'Discrepancy confirmed' in admin.get('/admin?r=R2').data
    assert b'internal-evidence &lt;script&gt;' in admin.get('/result/'+rid+'?r=R2').data
    assert b'internal-evidence' not in admin.get('/result/T01-R2-02?r=R2').data
    for route in ['/leaderboard?r=R2','/history?r=R2','/result/'+rid,'/api/receipts/'+rid]:
        resp=client.get(route)
        assert resp.status_code==200
        for term in [b'internal-evidence',b'Discrepancy confirmed',b'Flagged for review',b'/ops/report-review']:assert term not in resp.data
    assert review(revision=latest())==200
    assert review('report_cleared',revision=latest())==200 and state()==snap
    assert b'Review cleared' in admin.get('/admin?r=R2').data
    assert client.post('/api/select/T01-R2-02',data={'csrf':tk}).status_code==303
    assert b'internal-evidence' not in admin.get('/result/T01-R2-02?r=R2').data
def test_18_anchors_and_judge_marks_only(clean):
    app,pw=seed(clean)
    judge,csrf=login(app,'judge-a',pw['judge-a'])
    page=judge.get('/judge').get_data(as_text=True)
    assert 'Technical Report' not in page and 'name="note"' not in page
    anchors=json.loads((s.ROOT/'docs/rubric.json').read_bytes())
    for r in anchors:
        for item in r[1:]:assert item in html.unescape(page)
    urls=re.findall('action="(/judge/J-[A-F0-9]{12})"',page)
    assert len(urls)==4 and judge.get(urls[0]).status_code==405
    for url,mark in zip(urls,[0,5,2,4]):
        assert judge.post(url,data=dict(csrf=csrf,rhythm=mark,flow=mark,transitions=mark)).status_code==303
    with s.db() as c:
        assert sorted(tuple(r) for r in c.execute("select flow+rhythm+transitions,note from judge_marks"))==[(0,''),(6,''),(12,''),(15,'')]
def test_public_rules_and_kit_files_agree(clean):
    app,pw=seed(clean)
    client,_=login(app,'team01',pw['team01'])
    for path in ['/?r=R2','/rules?r=R2','/handoff?r=R2','/submit?r=R2','/manual/schedule?r=R2']:
        p=client.get(path).get_data(as_text=True)
        assert 'confirmed discrepancy may affect the final result' in p and 'no automatic point deduction' in p,path
        assert 'review the selected Technical Report' not in p
    with zipfile.ZipFile(s.ROOT/'build/starter-kit-R2.zip') as kit:
        for n in ['FAQ.md','README.md']:
            assert b'no automatic point deduction' in kit.read(n)
            assert b'and review the selected Technical Report' not in kit.read(n)
