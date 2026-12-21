import json
from test_invariants import clean,login
from portal import store as s
def test_strict_live(clean):
    app,pw=clean
    cl,_=login(app,'team01',pw['team01'])
    judge,_=login(app,'judge-a',pw['judge-a'])
    dest=s.STATE.parent/'strict-scores'
    dest.mkdir(exist_ok=True)
    item=dict(version='strict-r1-01',id='T03-R1-01',policy_sha='test123',generation=0,completed=17,cases=24,verified=12,score=62.804038)
    def save():
        (dest/'leaderboard-R1.json').write_text(json.dumps(dict(version='strict-r1-01',entries={'T03':item},utc='2026-12-15T05:54:33+00:00')))
    save()
    with s.db() as c:
        c.execute("""INSERT INTO uploads(id,team,round,n,ts,source_name,policy_name,source_sha,policy_sha,source,policy,manifest,state,approved,score)
            values ('T03-R1-01','T03','R1',1,'2026-12-15T04:00:00+00:00','s','p','a','test123',X'33',X'54','pilot-submission-v7','scored',1,99.24499423)""")
        c.commit()
        link='/leaderboard?r=R1'
        def visible():
            page=cl.get(link)
            assert page.status_code==200 and page.headers['Cache-Control']=='no-store'
            return b'62.80' in page.data
        assert visible()
        assert b'17 / 24' in cl.get(link).data and b'test123' not in cl.get(link).data
        assert b'62.80' not in cl.get('/leaderboard?r=R2').data
        assert b'62.80' not in judge.get(link).data
        assert app.test_client().get(link).status_code==302
        assert cl.get('/result/T03-R1-01').status_code==404
        for k,v in [('verified',11),('generation',1),('policy_sha','bad'),('completed',25),('cases',20),('score',101),('version','fake')]:
            keep=item[k];item[k]=v;save()
            assert not visible()
            item[k]=keep;save()
        for change in ['approved=0','generation=1',"state='queued'"]:
            c.execute("update uploads set "+change);c.commit()
            assert not visible()
            c.execute("update uploads set approved=1,generation=0,state='scored'");c.commit()
            assert visible()
        c.execute("update rounds set release_at='2099-12-15T05:54:33+00:00'");c.commit()
        assert not visible()
        c.execute("update rounds set release_at=null,published='2026-12-16T05:54:33+00:00'");c.commit()
        assert not visible()
