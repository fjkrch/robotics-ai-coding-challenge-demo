import io
import pytest
from portal import store as s
from test_invariants import clean,login,set_finalists

@pytest.mark.parametrize('r,n', [('R1',5),('R2',4)])
def test_rejection_review_requires_exact_selection_and_postclose_reason(clean,r,n,tmp_path,monkeypatch):
    app,pw=clean
    def actor(name):
        cl,h=login(app,name,pw[name])
        return cl,{'Accept':'application/json','X-CSRF-Token':h}
    admin,ah=actor('organizer')
    judge,jh=actor('judge-a')
    def op(action,**d):
        return admin.post('/ops/'+action+'?r='+r,data=d,headers=ah).status_code
    assert op('clock',time='2026-12-15T17:00:00+07:00')==200
    if r=='R2':
        assert op('authorize-final')==409
        with s.db() as c:set_finalists(c)
        monkeypatch.setattr(s,'KIT',tmp_path/'street.zip')
        assert op('clock',time='2026-12-16T15:00:00+07:00')==200
        assert op('authorize-final')==409  # still missing the finalist package
        s.kit_for('R2').write_bytes(b'test kit')
        assert op('authorize-final')==200
    ids=[]
    for i in range(1,n+1):
        t,h=actor('team%02d'%i)
        docs={'report':(io.BytesIO((s.ROOT/'docs/round-2-handoff.pdf').read_bytes()),'test.pdf')} if r=='R2' else {}
        q=t.post('/api/submissions?r='+r,headers=h,data=dict(**docs,confirm='yes',source=(io.BytesIO(b'# sample'),'entry.py'),policy=(io.BytesIO(b'invalid'),'fixture.onnx')))
        assert q.status_code==201
        rid=q.json['receipt']['id']
        ids.append(rid)
        assert t.post('/api/select/'+rid,headers=h).status_code==200
    route='/ops/exclude-rejected?r='+r
    d=dict(id=rid,confirm=rid,note='Evidence reviewed')
    with s.db() as c:
        c.execute("UPDATE uploads SET state='rejected',reason='invalid_onnx' WHERE id=?",(rid,))
        assert op('exclude-rejected',**d)==409
        assert b'Invalid selection' in t.get('/history?r='+r).data
        assert op('clock',time=s.ROUNDS[r]['deadline'])==200
        assert t.post(route,data=d,headers=h).status_code==403
        assert judge.post(route,data=d,headers=jh).status_code==403
        assert admin.post(route,data=d).status_code==403
        assert admin.post('/ops/exclude-rejected?r='+('R1' if r=='R2' else 'R2'),headers=ah,data=d).status_code==409
        for values in [dict(note=' '),dict(confirm=ids[0]),dict(confirm='')]:
            assert op('exclude-rejected',**{**d,**values})==422
        for status in ('queued','running','error','scored'):
            c.execute('UPDATE uploads SET state=? WHERE id=?',(status,ids[0]))
            assert op('exclude-rejected',id=ids[0],confirm=ids[0],note='invalid request')==409
        c.execute("UPDATE uploads SET state='scored',approved=1 WHERE id!=?",(rid,))
        assert op('exclude-rejected',**d)==200
        assert op('exclude-rejected',**d)==409
        assert b'Excluded from ranking' in t.get('/history?r='+r).data
        assert b'Excluded from ranking' in t.get('/result/'+rid+'?r='+r).data
        assert b'Evidence reviewed' not in t.get('/result/'+rid+'?r='+r).data
        assert c.execute("SELECT count(*) FROM audit WHERE event='exclude-rejected' AND target=? AND detail='Evidence reviewed'",(rid,)).fetchone()[0]==1
        assert c.execute("SELECT count(*) FROM uploads").fetchone()[0]==n
        assert c.execute("SELECT count(*) FROM selections").fetchone()[0]==n
        assert op('publish',ordered_teams=' '.join(x[:3] for x in ids))==409
        if r=='R2':
            assert op('judge-release')==409
            assert op('clock',time='2026-12-18T13:00:00+07:00')==200
            assert op('judge-release')==200
            assert op('publish',ordered_teams='T01 T02 T03')==409
            for x in ids[:-1]:
                for j in ('judge-a','judge-b'):
                    c.execute("INSERT INTO judge_marks(judge,id,flow,rhythm,transitions) VALUES (?,?,3,4,3)",(j,x))
            assert op('publish',ordered_teams=' '.join(x[:3] for x in ids[:-1]))==409
            assert op('exclude-rejected',**d)==409
            assert not s.config(c,'R2')['published']
            assert b'Awaiting score' in t.get('/leaderboard?r=R2').data
            return
        assert op('publish',ordered_teams=' '.join(x[:3] for x in ids[:-1]))==200
        assert op('exclude-rejected',**d)==409
        assert c.execute("SELECT count(*) FROM decisions WHERE round=? AND rank IS NOT NULL",(r,)).fetchone()[0]==n-1
        assert c.execute("SELECT count(*) FROM decisions WHERE round=? AND team=?",(r,rid[:3])).fetchone()[0]==0
        assert b'Unranked' in t.get('/leaderboard?r='+r).data
