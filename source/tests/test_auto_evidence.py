"""Evidence approvals are scoped to a complete, validated worker generation."""
import json
import pytest
from portal import store as s
from portal.evidence import approve_evidence
from test_invariants import clean, login


def add_receipt(c, r="R1"):
    rid=f"T01-{r}-01"
    release=dict(technical=70.0, lineage=dict(round=r, policy_sha256="p", source_sha256="s"))
    c.execute("""INSERT INTO uploads(id, team, round, n, ts, source_name, policy_name,
       source_sha,policy_sha,source,policy,manifest,state,generation,score,release_json,log,replay)
       VALUES(?, 'T01',?,1,'2026-12-15','s','p','s','p',X'01',X'02','pilot-submission-v7',
       'scored',1,70,?,X'01',X'0000000066747970')""", (rid,r,json.dumps(release).encode()))
    c.execute("INSERT INTO private_results VALUES(?,1,X'01')",(rid,))
    return rid


def test_evidence_for_each_round(clean):
    app,pw=clean
    owner,_=login(app,'team01',pw['team01'])
    admin,_=login(app,'organizer',pw['organizer'])
    stranger,_=login(app,'team02',pw['team02'])
    with s.db() as c:
        for r in ('R1','R2'):
            with s.txn(c):
                rid=add_receipt(c,r)
                c.execute("UPDATE rounds SET release_at='2099-12-20T01:00:00+00:00' WHERE id=?",(r,))
                assert not approve_evidence(c,rid,0)
                assert approve_evidence(c,rid,1)
                assert not approve_evidence(c,rid,1)
            assert c.execute("SELECT count(*) FROM audit WHERE actor='auto-evidence' AND event='approve' AND target=?",(rid,)).fetchone()[0]==1
            link='/artifact/'+rid+'/score.json'
            assert owner.get(link).status_code==404
            c.execute("UPDATE rounds SET release_at=NULL WHERE id=?",(r,))
            assert owner.get(link).status_code==(200 if r=='R1' else 404)
            assert admin.get(link).status_code==200
            assert admin.get(link).json['technical']==70.0
            assert owner.get('/artifact/'+rid+'/private.json').status_code==403
            assert stranger.get(link).status_code==404
            assert not s.config(c,r)['published']
            assert not s.config(c,r)['judge_release']
        assert not s.authorized_round(c,'R2')
        assert not c.execute("select * from selections").fetchall()
        assert not c.execute("select * from decisions").fetchall()


def test_only_scored_valid_generations(clean):
    changes=["UPDATE uploads SET state='"+a+"'" for a in ('queued','running','rejected','error')]
    changes+=["UPDATE uploads SET "+v for v in [
        "reason='error'","log=NULL","replay=X'11'","score=-1","generation=2",
        "release_json='invalid'","release_json=NULL", "score=71",
        "release_json=replace(release_json, 'R1', 'R2')","""release_json=replace(release_json, '"p"', '"a"')"""]]
    changes+=["DELETE FROM private_results","UPDATE rounds SET published='2026-12-18'"]
    with s.db() as c:
        with s.txn(c):
            rid=add_receipt(c)
            for sql in changes:
                c.execute("SAVEPOINT sample")
                c.execute(sql)
                assert not approve_evidence(c,rid,1),sql
                c.execute("ROLLBACK TO sample")
                c.execute("RELEASE sample")
            assert not c.execute("SELECT approved FROM uploads").fetchone()[0]
            assert not c.execute("SELECT 1 FROM audit WHERE event='approve'").fetchall()
            assert approve_evidence(c,rid,1)
