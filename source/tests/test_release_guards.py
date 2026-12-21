"""Use temporary ledgers and synthetic entries only."""
import datetime as dt
import io
from contextlib import closing
import pytest
from portal import store as s
from test_invariants import clean,login,set_finalists

def upload(client,csrf,rnd):
    return client.post('/api/submissions?r='+rnd,headers={'Accept':'application/json'},data={
        'csrf':csrf,'confirm':'yes','source':(io.BytesIO(b'# fixture'),'code.py'),
        **({'report':(io.BytesIO((s.ROOT/'docs/round-2-handoff.pdf').read_bytes()),'test.pdf')} if rnd=='R2' else {}),
        'policy':(io.BytesIO(b'fixture'),'fixture.onnx')})

@pytest.mark.parametrize('rnd',['R1','R2'])
def test_receipt_uses_the_eligibility_instant(clean,monkeypatch,rnd):
    app,accounts=clean
    client,csrf=login(app,'team01',accounts['team01'])
    with closing(s.db()) as db:
        if rnd=='R2':
            set_finalists(db)
            db.execute("INSERT INTO settings VALUES('temple_authorized','yes')")
        deadline=dt.datetime.fromisoformat(s.ROUNDS[rnd]['deadline'])
        before=deadline-dt.timedelta(microseconds=1)
        moments=iter([before])
        monkeypatch.setattr(s,'now',lambda c:next(moments,deadline+dt.timedelta(milliseconds=2)))
        res=upload(client,csrf,rnd)
        assert res.status_code==201
        stamp=db.execute('SELECT ts FROM uploads WHERE id=?',(res.json['receipt']['id'],)).fetchone()[0]
        assert dt.datetime.fromisoformat(stamp)==before

def test_publication_never_releases_the_final(clean,monkeypatch,tmp_path):
    app,accounts=clean
    monkeypatch.setattr(s,'KIT',tmp_path/'street.zip')
    s.kit_for('R2').write_bytes(b'final kit')
    admin,token=login(app,'organizer',accounts['organizer'])
    other,key=login(app,'team10',accounts['team10'])
    def op(action,**args):
        return admin.post('/ops/'+action,data=dict(csrf=token,**args)).status_code
    with closing(s.db()) as db:
        db.execute("INSERT INTO settings VALUES('temple_authorized','yes')")
        db.execute("INSERT INTO settings VALUES('clock','2026-12-15T12:00:00+07:00')")
        assert op('authorize-final?r=R2')==409
        assert other.get('/starter-kit.zip?r=R2').status_code==403
        assert upload(other,key,'R2').status_code==409
        teams=[]
        for i in range(1,5):
            c,h=login(app,f'team{i:02}',accounts[f'team{i:02}'])
            rid=upload(c,h,'R1').json['receipt']['id']
            assert c.post('/api/select/'+rid,data={'csrf':h}).status_code==303
            db.execute("UPDATE uploads SET state='scored',score=75,approved=1 WHERE id=?",(rid,))
            teams.append((c,h))
        db.execute("UPDATE settings SET v='2026-12-16T12:30:00+07:00' WHERE k='clock'")
        assert op('publish?r=R1',ordered_teams='T04 T03 T02 T01')==303
        assert s.finalists_ready(db) and not s.authorized_round(db,'R2')
        assert teams[0][0].get('/starter-kit.zip?r=R2').status_code==403
        assert op('authorize-final?r=R2')==303
        for client,h in teams:
            assert client.get('/starter-kit.zip?r=R2').data==b'final kit'
            assert upload(client,h,'R2').status_code==201
        assert other.get('/starter-kit.zip?r=R2').status_code==403
        assert upload(other,key,'R2').status_code==409
        assert op('lock-final?r=R2')==303
        assert teams[0][0].get('/starter-kit.zip?r=R2').status_code==403
        assert db.execute("SELECT count(*) FROM uploads WHERE round='R2'").fetchone()[0]==4

def test_incomplete_finalist_list_is_locked(clean):
    app,accounts=clean
    admin,token=login(app,'organizer',accounts['organizer'])
    with closing(s.db()) as db:
        set_finalists(db,('T01','T02','T03'))
        assert not s.finalists_ready(db)
    assert admin.post('/ops/authorize-final?r=R2',data=dict(csrf=token)).status_code==409

def test_health_is_atomic_and_expires(clean):
    from scripts.record_health import record
    app,accounts=clean
    admin,_=login(app,'organizer',accounts['organizer'])
    rows=[dict(team=f'T{i:02}',machine='bbl-robot-contestant-'+k,health='ready',checked_at=s.utc().isoformat())
          for i,k in enumerate('abcdefghij',1)]
    with closing(s.db()) as db:
        with pytest.raises(ValueError):
            record(db,rows[:-1]+[dict(rows[-1],machine=rows[0]['machine'])])
        assert not db.execute('SELECT 1 FROM teams WHERE health IS NOT NULL').fetchone()
        record(db,rows)
        page=admin.get('/admin').get_data(as_text=True)
        assert '10 of 10 reachable' in page and all(row['machine'] in page for row in rows)
        db.execute('UPDATE teams SET checked_at=?',((s.utc()-dt.timedelta(minutes=31)).isoformat(),))
        assert 'Reachability pending' in admin.get('/admin').get_data(as_text=True)
        with pytest.raises(ValueError):
            record(db,rows[:9])
