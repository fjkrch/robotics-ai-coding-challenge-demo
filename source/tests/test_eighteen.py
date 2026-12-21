import sys,re,json
from pathlib import Path
from test_sheet import seed,clean,login,s,score
from portal.app import temple_survival
def test_rank_does_not_bypass_safety_and_exact_75_requires_approval(clean):
    app,pw=seed(clean)
    admin,token=login(app,'organizer',pw['organizer'])
    team,_=login(app,'team01',pw['team01'])
    judge,_=login(app,'judge-a',pw['judge-a'])
    with s.db() as c:
        c.execute("update decisions set safety='pending' where round='R2'")
        c.execute("update uploads set score=90,release_json=? where team='T01' and round='R2'",(json.dumps(score(17)),))
        c.execute("update uploads set score=80,release_json=? where team='T03' and round='R2'",(json.dumps(score(18)),))
    def allow(teamcode):
        return admin.post('/ops/safety?r=R2',data={'team':teamcode,'csrf':token,'status':'approved','note':'Isolated boundary test'},headers={'Accept':'application/json'}).status_code
    def board():return team.get('/leaderboard?r=R2').data.split(b'<tbody>')[1].split(b'</tbody>')[0]
    initial=board()
    assert b'90.00' in initial and b'80.00' in initial and initial.index(b'90.00')<initial.index(b'80.00')
    assert b'17/24' not in initial and b'18/24' not in initial
    assert b'action="/judge/J-' not in judge.get('/judge').data
    assert allow('T01')==409
    assert allow('T03')==200
    page=judge.get('/judge').data
    assert b'T03' in page and b'T01' not in page and page.count(b'action="/judge/J-')==1
    assert board()==initial
    admin_html=admin.get('/admin?r=R2').data
    assert b'17/24 complete' in admin_html and b'18/24 complete' in admin_html
def test_incomplete_data_cannot_count_as_finish():
    assert temple_survival(score(17))['passed']==False
    assert temple_survival(score(18))['passed']==True
    z=score(18)
    z['environments'][0]['starts'][0]['stop_reason']='lost_balance'
    assert temple_survival(z)==dict(passed=False,completed=17)
    z['environments'][1]['starts'].pop()
    assert temple_survival(z) is None
