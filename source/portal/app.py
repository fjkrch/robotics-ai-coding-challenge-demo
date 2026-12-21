import datetime as dt, io, json, re, secrets, os, shutil
from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, send_file, session, url_for, Response
from werkzeug.security import check_password_hash, generate_password_hash
from . import auth
from . import store as s

LABELS={'queued':('Queued','warn'),'running':('Evaluating','blue'),'scored':('Evaluation complete','good'),'rejected':('ONNX rejected','bad'),'error':('Evaluation error','bad')}
METRICS={'joint':'Joint-angle accuracy','continuity':'Motion continuity','tilt':'Torso tilt','contact':'Foot-contact timing','slip':'Foot slip'}
SAFETY={'pending':'Pending review','approved':'Approved by organizer','denied':'Not approved'}
STOP_REASONS={'clip_complete':'Reference clip completed','lost_balance':'Loss of balance','nonfinite_simulation':'Invalid simulation state'}
FIELDS='id,team,round,n,ts,source_name,policy_name,source_sha,policy_sha,manifest,state,reason,approved,generation,score'
MANUAL_STEPS = {
    'sign-in': 'Sign In',
    'connect-vm': 'Connect to the VM',
    'starter-kit': 'Starter Kit',
    'practice': 'Practice Test',
    'submit': 'Submit an Entry',
    'results': 'Results and Selection',
    'leaderboard': 'Leaderboard',
    'schedule': 'Schedule and Rules',
}
FAQ=[]
for line in (s.ROOT/'kit'/'FAQ.md').read_text(encoding='utf8').splitlines():
    if m:=re.match(r'\d+\. \*\*(.*?)\*\* (.*)',line): FAQ.append(m.groups())
REPORT_STATUSES = {
    'report_flagged': 'Flagged for review',
    'report_confirmed': 'Discrepancy confirmed',
    'report_cleared': 'Review cleared',
}

def submission_manifest(r):
    if r=='R2':return json.loads((s.ROOT/'kit/submission-R2.json').read_bytes())
    return s.manifest()

def pdf_envelope(stream):
    # Bounded format checks only. Do not render untrusted attachments in the web process.
    raw=stream.read(3*1024*1024+1)
    stream.seek(0)
    if not re.match(rb'%PDF-(?:1\.[0-7]|2\.0)[\r\n]',raw):return False
    tail=re.search(rb'startxref\s+(\d{1,12})\s+%%EOF\s*\Z',raw[-2048:])
    if not tail:return False
    offset=int(tail[1])
    return 0<offset<len(raw) and bool(re.match(rb'(?:xref\b|\d+\s+\d+\s+obj\b)',raw[offset:offset+96]))

TEMPLE_MIN_FINISHES = 18

def temple_survival(score):
    """The safety screen is separate from technical points and operator approval."""
    try:
        if score['lineage']['round']!='R2':return None
        envs=score['environments']
        if [e['environment'] for e in envs]!=['Baseline','Randomized A','Randomized B','Entry stance','Sensor delay','Support transfer']:return None
        completed=0
        for e in envs:
            if [a['start_tick'] for a in e['starts']]!=[0,332,680,1028]:return None
            for a in e['starts']:
                if a['total_frames']!=1360-a['start_tick']:return None
                if a['stop_reason']=='clip_complete' and a['completed_frames']==a['total_frames']:completed+=1
        return dict(completed=completed,passed=completed >= TEMPLE_MIN_FINISHES)
    except (KeyError,TypeError,ValueError):
        return None

def create_app():
    key=(s.STATE/'session.key').read_bytes()
    if len(key) < 32:
        raise RuntimeError('The portal session key must contain at least 32 random bytes')
    public_host = os.getenv('DANCE_PUBLIC_HOST', '').strip().lower()
    if public_host and not re.fullmatch(r'(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z0-9](?:[a-z0-9-]*[a-z0-9])?', public_host):
        raise RuntimeError('DANCE_PUBLIC_HOST must be a single hostname without a scheme, port or wildcard')
    secure_cookies = bool(public_host) or os.getenv('DANCE_COOKIE_SECURE') == '1'
    unknown_user_hash = generate_password_hash(secrets.token_urlsafe(32))
    auth.initialize()
    app=Flask(__name__)
    app.config.update(SECRET_KEY=key,SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SAMESITE='Strict',
        SESSION_COOKIE_SECURE=secure_cookies,
        SESSION_COOKIE_NAME='__Host-dance-session' if secure_cookies else 'dance_session',
        SESSION_REFRESH_EACH_REQUEST=False,
        PERMANENT_SESSION_LIFETIME=dt.timedelta(seconds=auth.SESSION_SECONDS),
        MAX_CONTENT_LENGTH=s.MAX_REQUEST_BYTES,MAX_FORM_PARTS=20,MAX_FORM_MEMORY_SIZE=500000,
        TRUSTED_HOSTS=[public_host] if public_host else ['127.0.0.1','localhost'])
    @app.before_request
    def before():
        g.c=s.db()
        g.u=None
        if request.routing_exception is not None:
            raise request.routing_exception
        if public_host and not request.is_secure:
            abort(400,'HTTPS is required')
        g.u=auth.account(g.c,session.get('auth_token'))
        if not g.u and ('auth_token' in session or 'user' in session):
            session.clear()
        if request.method=='POST':
            if not g.u and request.endpoint!='login':
                abort(403)
            if request.endpoint=='upload':
                role('contestant')
            else:
                request.max_content_length=16*1024
            token=request.headers.get('X-CSRF-Token') or request.form.get('csrf','')
            expected=session.get('csrf')
            if not expected or not secrets.compare_digest(token.encode('utf8'),expected.encode('utf8')):
                abort(403)
        if not g.u and request.endpoint not in {'login','static','health','contestant_handoff','contestant_manual'}:
            if request.path.startswith('/api/'):abort(401)
            return redirect(url_for('login'))
    @app.teardown_request
    def close(e):
        if 'c' in g:g.c.close()
    @app.after_request
    def headers(r):
        if request.endpoint=='download_kit' and getattr(g,'u',None) and r.status_code in {200,206,304}:
            # Authenticate even when revalidating an unchanged kit; never cache score/source data.
            r.headers['Cache-Control']='private, no-cache'
            r.vary.add('Cookie')
        else:
            r.headers['Cache-Control']='no-store'
        r.headers['Content-Security-Policy']="default-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        r.headers['X-Content-Type-Options']='nosniff'
        r.headers['Referrer-Policy']='no-referrer'
        r.headers['X-Frame-Options']='DENY'
        r.headers['Cross-Origin-Resource-Policy']='same-origin'
        r.headers['Permissions-Policy']='camera=(), microphone=(), geolocation=()'
        if public_host and request.is_secure:
            r.headers['Strict-Transport-Security']='max-age=31536000'
        return r
    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(409)
    @app.errorhandler(413)
    @app.errorhandler(422)
    @app.errorhandler(503)
    def error(e):
        if request.path.startswith('/api/'):return jsonify(error=str(e.description)),e.code
        return render_template('page.html',view='error',title='Request could not be completed',error=e.description),e.code
    def role(*roles):
        if not g.u or g.u['role'] not in roles:abort(403)
    def rnd():
        r=request.args.get('r','R1')
        if r not in s.ROUNDS:abort(404)
        return r
    def row(rid):
        x=g.c.execute(f'SELECT {FIELDS} FROM uploads WHERE id=?',(rid,)).fetchone()
        if not x or (g.u['role']=='contestant' and g.u['team']!=x['team']) or g.u['role']=='judge':abort(404)
        return x
    def allowed(r):
        # Round 2 decisions and diagnostics stay private even if a release date is set.
        if r['round']=='R2':return g.u['role']=='organizer'
        return g.u['role']=='organizer' or bool(r['approved'] and s.released(g.c,r['round']))
    def report_info(rid,include_data=False):
        raw=g.c.execute('SELECT extras FROM uploads WHERE id=? AND round=?',(rid,'R2')).fetchone()
        obj=json.loads(raw[0] or '{}').get('report',{}) if raw else {}
        if not include_data:obj.pop('blob',None)
        return obj
    def report_reviews(rid=None):
        # Every decision belongs to a single immutable upload, including after a selection change.
        role('organizer')
        sql="""SELECT a.i,a.event,a.target,a.detail,a.actor,a.ts FROM audit a
               JOIN uploads u ON a.target=u.id
               WHERE u.round='R2' AND a.event IN ('report_flagged','report_confirmed','report_cleared')"""
        args=()
        if rid is not None:
            sql+=' AND a.target=?'
            args=(rid,)
        return [dict(x,label=REPORT_STATUSES[x['event']]) for x in g.c.execute(sql+' ORDER BY a.i DESC',args)]
    def receipt_payload(item):
        data=dict(item)
        if item['round']=='R2':data['report']=report_info(item['id'])
        if item['round']=='R2' and g.u['role']!='organizer':
            for k in ('score','approved','generation'):data.pop(k,None)
            if data.get('state')=='scored':data['state']='processed'
            data.pop('reason',None)
        elif not allowed(item):
            data['score']=None
        return jsonify(receipt=data)
    def eligible(r):
        if r!='R2' or not g.u or g.u['role']!='contestant':
            return True
        if not s.finalists_ready(g.c):
            return False
        return bool(g.c.execute("SELECT 1 FROM decisions WHERE round='R1' AND advanced=1 AND team=?",(g.u['team'],)).fetchone())
    def can_use(r):
        return eligible(r) and s.available(g.c,r)
    def excluded(rid):
        return bool(rid and g.c.execute("SELECT 1 FROM audit WHERE event='exclude-rejected' AND target=?", (rid,)).fetchone())
    def get_sel(team,r):
        x=g.c.execute('SELECT id FROM selections WHERE team=? AND round=?',(team,r)).fetchone()
        return x['id'] if x else None
    def review_state(t):
        row=g.c.execute("""SELECT t.team, v.id, u.state, u.approved, u.release_json, u.generation,
               COALESCE(d.safety,'pending') AS decision
               FROM decisions t LEFT JOIN selections v ON v.team=t.team AND v.round='R2'
               LEFT JOIN uploads u ON u.team=t.team AND u.round='R2' AND u.id=v.id
               LEFT JOIN decisions d ON d.team=t.team AND d.round='R2'
               WHERE t.round='R1' AND t.advanced=1 AND t.team=?""",(t,)).fetchone()
        if not row:return None
        test=None
        if row['state']=='scored' and row['approved'] and row['release_json']:
            try:test=temple_survival(json.loads(row['release_json']))
            except (ValueError,TypeError):pass
        passed=bool(test and test['passed'] and row['decision']=='approved')
        return dict(team=t,id=row['id'],state=row['state'],decision=row['decision'],screen=test,passed=passed)
    def safety_rows():
        return [review_state(x[0]) for x in g.c.execute("SELECT team FROM decisions WHERE round='R1' AND advanced=1 ORDER BY team")]
    def attempts(team,r):
        return g.c.execute(f'SELECT {FIELDS} FROM uploads WHERE team=? AND round=? ORDER BY n DESC',(team,r)).fetchall()
    def count(team,r):return g.c.execute('SELECT COUNT(*) FROM uploads WHERE team=? AND round=?',(team,r)).fetchone()[0]
    def health_state():
        h=g.c.execute("SELECT v FROM settings WHERE k='heartbeat'").fetchone()
        return bool(h and (s.utc()-dt.datetime.fromisoformat(h['v'])).total_seconds()<25)
    def anti():
        if 'csrf' not in session:session['csrf']=secrets.token_urlsafe(24)
        return session['csrf']
    def ict(value):
        if not value:return '—'
        if isinstance(value,str):value=dt.datetime.fromisoformat(value)
        return value.astimezone(s.TZ).strftime('%d %b %Y, %H:%M:%S ICT')
    def fname(name):
        return re.split(r'[/\\]',name)[-1][:180]
    @app.context_processor
    def inject():
        r='R2' if request.endpoint=='judge' else getattr(g,'receipt_round',request.args.get('r','R1'))
        if r not in s.ROUNDS:r='R1'
        return dict(r=r,nav_id=int(s.utc().timestamp()*1000000),rounds=s.ROUNDS,round_available=can_use(r),eligible_team=eligible(r),round_authorized=s.authorized_round(g.c,r),clock=s.now(g.c),ict=ict,statuses=LABELS,metrics=METRICS,csrf=anti,faq=FAQ,team=(g.u['team'] if g.u else None),safety=SAFETY,team_health=s.team_health,team_connection=s.team_connection,stop_reasons=STOP_REASONS)
    def page(view,title,**kwargs):return render_template('page.html',view=view,title=title,**kwargs)
    @app.route('/login',methods=['GET','POST'])
    def login():
        if request.method=='POST':
            uname=request.form.get('username','').strip().lower()[:64]
            retry_after=auth.reserve_login(g.c,request.remote_addr,uname)
            if retry_after:
                return page('login','Sign in',error='Too many sign-in attempts. Please wait before trying again.'),429,{'Retry-After':str(retry_after)}
            info=g.c.execute('SELECT * FROM users WHERE id=?',(uname,)).fetchone()
            password=request.form.get('password','')
            valid=check_password_hash(info['hash'] if info else unknown_user_hash,password[:512])
            if not info or not valid or len(password)>512:
                return page('login','Sign in',error='The username or password is incorrect.'),401
            token=auth.start(g.c,info,session.get('auth_token'))
            session.clear()
            session['auth_token']=token
            session.permanent=True
            return redirect('/')
        return page('login','Sign in')
    @app.post('/logout')
    def logout():
        auth.revoke(g.c,session.get('auth_token'))
        session.clear();return redirect('/login')
    @app.get('/health')
    def health():return jsonify(ok=True,worker=health_state(),staging=True)
    @app.get('/handoff')
    def contestant_handoff():
        handoff_pdf = (s.ROOT / 'portal' / 'static' / 'contestant-handoff.pdf').is_file()
        return page('handoff', 'Contestant Handoff', handoff_pdf=handoff_pdf)
    @app.get('/manual', defaults={'step': 'sign-in'})
    @app.get('/manual/<step>')
    def contestant_manual(step):
        if step not in MANUAL_STEPS:
            abort(404)
        steps = list(MANUAL_STEPS.items())
        if request.args.get('r')=='R2':
            steps=[(k,'Receipts and selection' if k=='results' else v) for k,v in steps]
        index = [k for k,v in steps].index(step)
        return page('manual', 'Contestant Manual', steps=steps, step=step, step_index=index)
    @app.get('/')
    def home():
        if g.u['role']=='organizer':return redirect('/admin')
        if g.u['role']=='judge':return redirect('/judge')
        r=rnd();t=g.u['team'];c=s.config(g.c,r);a=attempts(t,r)
        mins=max(0,int((dt.datetime.fromisoformat(s.ROUNDS[r]['deadline'])-s.now(g.c)).total_seconds()//60))
        return page('home','Team '+t+' Overview',conf=c,used=len(a),latest=a[0] if a else None,latest_released=bool(a and allowed(a[0])),opened=eligible(r) and s.open_round(g.c,r),remaining=mins)
    @app.get('/kit')
    def kit():return page('kit','Challenge and Starter Kit')
    @app.get('/kit/round-2-handoff.pdf')
    def temple_guide():
        role('organizer','contestant')
        if g.u['role']!='organizer' and not can_use('R2'):abort(403,'Temple is not available to this account yet.')
        path=s.ROOT/'build'/'G1-Round-2-Temple-Finalist-Handoff-EN.pdf'
        if not path.is_file():path=s.ROOT/'docs'/'round-2-handoff.pdf'
        if not path.is_file():abort(404)
        return send_file(path,as_attachment=True,download_name='G1-Round-2-Temple-Finalist-Handoff-EN.pdf',mimetype='application/pdf')
    @app.get('/starter-kit.zip')
    def download_kit():
        role('contestant','organizer')
        r=rnd()
        if g.u['role']!='organizer' and not can_use(r):
            abort(403,'Round 2 is awaiting organizer release.')
        path=s.kit_for(r)
        if not path.is_file():abort(404)
        return send_file(path,as_attachment=True,download_name='humanoid-dance-starter-kit'+('-R2' if r=='R2' else '')+'.zip')
    @app.get('/rules')
    def rules():return page('rules','Rules and Announcements')
    @app.get('/connection')
    def connection():
        role('contestant')
        return redirect(url_for('contestant_manual', step='connect-vm'))
    @app.get('/submit')
    def submit():
        role('contestant');r=rnd()
        return page('submit','Submit an Entry',conf=s.config(g.c,r),used=count(g.u['team'],r),opened=eligible(r) and s.open_round(g.c,r),slots=submission_manifest(r)['slots'])
    @app.post('/api/submissions')
    def upload():
        role('contestant')
        r=rnd();t=g.u['team']
        if not can_use(r):abort(409,'The organizer has not opened this round.')
        spec=submission_manifest(r)
        slots={p['id']:p for p in spec['slots']}
        if set(request.files)-set(slots):abort(422,'The submission contains an attachment that is not accepted.')
        files={}
        for k,v in slots.items():
            xs=request.files.getlist(k)
            if k=='report' and (len(xs)!=1 or not xs[0].filename):
                abort(422,'Attach one Technical Report PDF for Round 2.')
            if not xs and not v['required']:continue
            if len(xs)!=1:abort(422,'Attach exactly one file in each required field.')
            filename=fname(xs[0].filename or '')
            if not any(filename.lower().endswith(e) for e in v['extensions']):abort(422,'This file type is not accepted for this field.')
            stream=xs[0].stream
            try:nbytes,h=s.hash_upload(stream,v['limit'])
            except ValueError:abort(422,'The file is empty or exceeds the size limit.')
            if k=='report' and not pdf_envelope(stream):
                abort(422,'The technical report must be a complete PDF file. Export it again and retry.')
            files[k]=(filename,stream,nbytes,h)
        if request.form.get('confirm')!='yes':abort(422,'Confirm that this entry will use a submission attempt.')
        f,p=files.pop('source'),files.pop('policy')
        extras={k:{'filename':name,'sha256':h,'blob':stream.read(nbytes).hex()} for k,(name,stream,nbytes,h) in files.items()}
        with s.txn(g.c):
            if not can_use(r):abort(409,'The organizer has not opened this round.')
            same=g.c.execute('SELECT id FROM uploads WHERE team=? AND round=? AND source_sha=? AND policy_sha=?',(t,r,f[3],p[3])).fetchone()
            if same:
                if r=='R2' and report_info(same['id']).get('sha256')!=extras['report']['sha256']:
                    abort(409,'This source and policy already have a different report. The original receipt is unchanged. Contact the organizer.')
                rid=same['id']; code=200
            else:
                accepted_at=s.now(g.c)
                if not s.open_round(g.c,r,at=accepted_at):abort(409,'This round is closed to submissions.')
                n=count(t,r)+1
                if n>s.config(g.c,r)['quota']:abort(409,'This team has used all its submission attempts.')
                rid=f'{t}-{r}-{n:02}'
                # Leave room for the durable DB and WAL without filling the shared EBS volume.
                needed=2*(f[2]+p[2]+2*sum(v[2] for v in files.values()))
                if needed>64*1024*1024 and shutil.disk_usage(s.STATE).free<s.MIN_STORAGE_RESERVE_BYTES+needed:
                    abort(503,'Storage is temporarily unavailable. Your remaining attempts are unchanged. Please try again.')
                cursor=g.c.execute('INSERT INTO uploads(id,team,round,n,ts,source_name,policy_name,source_sha,policy_sha,source,policy,extras,manifest) VALUES(?,?,?,?,?,?,?,?,?,zeroblob(?),zeroblob(?),?,?)',(rid,t,r,n,accepted_at.isoformat(),f[0],p[0],f[3],p[3],f[2],p[2],json.dumps(extras),spec['version']))
                s.store_blob(g.c,'source',cursor.lastrowid,f[1],f[3])
                s.store_blob(g.c,'policy',cursor.lastrowid,p[1],p[3])
                s.audit(g.c,g.u['id'],'receipt',rid)
                code=201
        if request.headers.get('Accept')=='application/json':return receipt_payload(row(rid)),code
        return redirect(url_for('result',rid=rid,r=r),303)
    @app.get('/history')
    def history():
        role('contestant');r=rnd();t=g.u['team'];a=attempts(t,r)
        return page('history','Submissions and Results',manifest_version=submission_manifest(r)['version'],items=a,selected=get_sel(t,r),selection_excluded=excluded(get_sel(t,r)),opened=eligible(r) and s.open_round(g.c,r),conf=s.config(g.c,r))
    @app.post('/api/select/<rid>')
    def select(rid):
        role('contestant');x=row(rid)
        with s.txn(g.c):
            if not eligible(x['round']) or not s.open_round(g.c,x['round']):abort(409,'The entry selection is locked.')
            if row(rid)['state'] in {'rejected','error'}:abort(409,'This entry is ineligible for judging.')
            if x['round']=='R2' and get_sel(x['team'],'R2')!=rid:
                g.c.execute("UPDATE decisions SET safety='pending' WHERE round='R2' AND team=?",(x['team'],))
            g.c.execute('INSERT INTO selections VALUES(?,?,?) ON CONFLICT(team,round) DO UPDATE SET id=excluded.id',(x['team'],x['round'],rid))
            s.audit(g.c,g.u['id'],'selected',rid)
        if request.headers.get('Accept')=='application/json':return jsonify(selected=rid)
        return redirect(url_for('history',r=x['round']),303)
    @app.get('/api/receipts/<rid>')
    def receipt(rid):
        return receipt_payload(row(rid))
    def strict_board():
        try:
            data=json.loads((s.STATE.parent/'strict-scores'/'leaderboard-R1.json').read_bytes())
            if data['version']=='strict-r1-01' and isinstance(data['entries'],dict):
                return ict(data['utc']),data['entries']
        except (ValueError,KeyError,TypeError,OSError):
            pass
        return None,{}
    def final_scores():
        row=g.c.execute("SELECT v FROM settings WHERE k='strict_r1_final'").fetchone()
        return json.loads(row[0]) if row else {}
    def strict_receipt(x,a):
        if not x or not isinstance(a,dict) or x['round']!='R1' or not x['approved'] or x['state']!='scored':
            return None
        if any(a.get(k)!=x[k] for k in ('id','policy_sha','generation')) or x['manifest']!='pilot-submission-v7':
            return None
        if (a.get('version')=='strict-r1-01' and a.get('cases')==24 and a.get('verified')==12
            and type(a.get('completed')) is int and 0<=a['completed']<=24
            and type(a.get('score')) in (int,float) and 0<=a['score']<=100):
            return dict(score=a['score'],completed=a['completed'])
    @app.get('/result/<rid>')
    def result(rid):
        x=row(rid)
        g.receipt_round=x['round']
        score=None
        if x['state']=='scored' and allowed(x):
            score=json.loads(g.c.execute('SELECT release_json FROM uploads WHERE id=?',(rid,)).fetchone()[0])
        strict=None
        if score and x['round']=='R1' and s.released(g.c,'R1') and not s.config(g.c,'R1')['published']:
            strict=strict_receipt(x,strict_board()[1].get(x['team']))
        if score and x['round']=='R1' and s.config(g.c,'R1')['published']:
            entry=final_scores().get(x['team'])
            if entry and entry['id']==rid:strict=entry
        private_r2=x['round']=='R2' and g.u['role']!='organizer'
        return page('result','Submission Receipt' if private_r2 else 'Evaluation Results',private_r2=private_r2,
                    report_reviews=report_reviews(rid) if x['round']=='R2' and not private_r2 else [],
                    item=x,score=score,strict=strict,report=report_info(rid) if x['round']=='R2' else {},screen=temple_survival(score),selection_excluded=excluded(rid),evidence_released=bool(not private_r2 and x['approved'] and s.released(g.c,x['round'])),selected=get_sel(x['team'],x['round'])==rid)
    @app.get('/artifact/<rid>/<name>')
    def artifact(rid,name):
        x=row(rid)
        if name=='report.pdf':
            role('organizer')
            doc=report_info(rid,True)
            if not doc:abort(404)
            raw=bytes.fromhex(doc['blob'])
            if s.digest(raw)!=doc['sha256']:abort(500,'Report integrity check failed.')
            resp=send_file(io.BytesIO(raw),mimetype='application/octet-stream',as_attachment=True,
                           download_name=rid+'-Technical-Report.pdf',conditional=False,etag=False)
            resp.headers['Content-Security-Policy']="sandbox; default-src 'none'"
            return resp
        if name in {'source','policy','private.json'}:
            role('organizer')
            if name=='private.json':
                y=g.c.execute('SELECT details FROM private_results WHERE id=? AND generation=?',(rid,x['generation'])).fetchone()
                if not y:abort(404)
                data=y[0]; name='organizer-diagnostics.json'
            else:
                rowid,nbytes=g.c.execute('SELECT rowid,length('+name+') FROM uploads WHERE id=?',(rid,)).fetchone()
                etag='"'+x[name+'_sha']+'"'
                start,end=0,nbytes
                code=200
                rhead={'Accept-Ranges':'bytes','ETag':etag}
                if request.headers.get('Range') and request.headers.get('If-Range',etag)==etag:
                    span=request.range
                    interval=span.range_for_length(nbytes) if span is not None and span.units=='bytes' else None
                    if interval is None:
                        return Response(status=416,headers={**rhead,'Content-Range':f'bytes */{nbytes}'})
                    start,end=interval
                    rhead['Content-Range']=f'bytes {start}-{end-1}/{nbytes}'
                    code=206
                def stream_artifact():
                    c=s.db()
                    try:
                        with c.blobopen('uploads',name,rowid,readonly=True) as blob:
                            blob.seek(start)
                            remaining=end-start
                            while remaining:
                                data=blob.read(min(s.BLOB_CHUNK_BYTES,remaining))
                                if not data:break
                                remaining-=len(data)
                                yield data
                    finally:c.close()
                download='source.bin' if name=='source' else 'policy.onnx'
                return Response(stream_artifact(),status=code,mimetype='application/octet-stream',
                    headers={**rhead,'Content-Length':str(end-start),'Content-Disposition':f'attachment; filename="{download}"'})
            return send_file(io.BytesIO(data),mimetype='application/octet-stream',as_attachment=True,download_name=name)
        types={'score.json':('release_json','application/json'),'evaluator.log':('log','text/plain'),'replay.mp4':('replay','video/mp4')}
        if name not in types or x['state']!='scored' or not allowed(x):abort(404)
        col,mime=types[name]
        data=g.c.execute('SELECT '+col+' FROM uploads WHERE id=?',(rid,)).fetchone()[0]
        return send_file(io.BytesIO(data),mimetype=mime,as_attachment=name=='score.json',download_name=name,conditional=True)
    @app.get('/leaderboard')
    def leaderboard():
        r=rnd(); conf=s.config(g.c,r)
        q=request.args.get('q','').upper()[:40].strip()
        if r=='R2':
            role('contestant','organizer')
            # Keep organizer decisions and run counts entirely outside the board query.
            # Rank all four teams before applying search, using the displayed precision.
            visible=s.available(g.c,'R2') and s.released(g.c,'R2')
            entries=[]
            if visible:
                data=g.c.execute("""
                    WITH ranked AS (
                        SELECT u.team,u.score,ROW_NUMBER() OVER (
                            PARTITION BY u.team ORDER BY CASE WHEN u.id=v.id THEN 0 ELSE 1 END,u.n DESC
                        ) AS pos
                        FROM uploads u LEFT JOIN selections v ON v.round=u.round AND v.team=u.team
                        WHERE u.round='R2' AND u.state='scored' AND u.approved=1
                          AND u.score BETWEEN 0 AND 100 AND u.manifest='temple-24-v1'
                    )
                    SELECT t.id,t.name,x.score FROM teams t
                    JOIN decisions d ON d.round='R1' AND d.team=t.id AND d.advanced=1
                    LEFT JOIN ranked x ON x.team=t.id AND x.pos=1
                    ORDER BY x.score DESC,t.id
                """).fetchall()
                rank=None
                previous=None
                for index,row_item in enumerate(data,1):
                    value=format(row_item['score'],'.2f') if row_item['score'] is not None else None
                    if value!=previous:rank=index
                    previous=value
                    if q and q not in row_item['id'] and q not in row_item['name'].upper():continue
                    entries.append(dict(id=row_item['id'],name=row_item['name'],score=value,rank=rank if value else None))
            return page('leader','Leaderboard',entries=entries,conf=conf,q=q,temple_board=True,visible=visible)

        query="""SELECT t.id,t.name,d.rank,d.advanced,d.safety,u.score,u.approved
            FROM teams t LEFT JOIN decisions d ON t.id=d.team AND d.round=?
            LEFT JOIN selections v ON t.id=v.team AND v.round=?
            LEFT JOIN uploads u ON u.id=v.id
            WHERE t.id LIKE ? OR UPPER(t.name) LIKE ?
            ORDER BY CASE WHEN ? THEN COALESCE(d.rank,999) ELSE 999 END,t.id"""
        l=g.c.execute(query,(r,r,'%'+q+'%','%'+q+'%',bool(conf['published']))).fetchall()
        updated=None
        if r=='R1' and not conf['published'] and s.released(g.c,r) and g.u['role'] in ('contestant','organizer'):
            updated,snapshot=strict_board()
            if updated:
                rows=[]
                for t in l:
                    a=snapshot.get(t['id'])
                    x=None
                    if isinstance(a,dict) and isinstance(a.get('id'),str):
                        x=g.c.execute(f"SELECT {FIELDS} FROM uploads WHERE team=? AND id=? AND round='R1'",(t['id'],a['id'])).fetchone()
                    rows.append(dict(t,strict=strict_receipt(x,a)))
                l=sorted(rows,key=lambda t: (-(t['strict']['score'] if t['strict'] else -1),t['id']))
        final=final_scores() if r=='R1' and conf['published'] else {}
        if final:
            l=[dict(t,score=final.get(t['id'],{}).get('score')) for t in l]
        return page('leader','Leaderboard',strict_final=bool(final),entries=l,conf=conf,q=q,updated=updated)

    def publication_timing(r, conf):
        if conf['published']:
            return 'Results have already been published.'
        if s.now(g.c) < dt.datetime.fromisoformat(s.ROUNDS[r]['deadline']):
            return 'Publication opens after the submission deadline.'
        if not s.released(g.c, r):
            return 'The scheduled release time has not arrived.'
        return None

    # An open rehearsal can have selections from teams that did not
    # subsequently advance. Keep their receipts and filter the final slate.
    def finalist_filter():
        if not s.config(g.c,'R1')['published']:
            return ''
        return " AND (v.round!='R2' OR EXISTS (SELECT 1 FROM decisions d WHERE d.round='R1' AND d.advanced=1 AND d.team=v.team))"

    def selected_entries(r):
        return g.c.execute(
            """SELECT u.team,u.id,u.state,u.approved,u.manifest FROM selections v JOIN uploads u ON u.id=v.id
               WHERE v.round=? AND NOT (u.state='rejected' AND EXISTS (
                 SELECT 1 FROM audit WHERE event='exclude-rejected' AND target=u.id
               ))""" + finalist_filter(),
            (r,),
        ).fetchall()

    def publication_review(r, conf, selected):
        if r=='R2':return 'Round 2 uses a provisional leaderboard only.'
        if any(entry['state']=='rejected' for entry in selected):
            return 'Review the rejected selections before publication.'
        if len({entry['manifest'] for entry in selected})>1:
            return 'All entries must be evaluated under one scoring version before publication.'
        if len(selected) < s.ROUNDS[r]['advance']:
            return 'There are too few selected entries to publish this round.'
        if not all(entry['state'] == 'scored' and entry['approved'] for entry in selected):
            return 'Complete the evaluation and review of every selected entry.'
        if r == 'R2':
            advanced = {row[0] for row in g.c.execute("SELECT team FROM decisions WHERE round='R1' AND advanced=1")}
            if not {entry['team'] for entry in selected} <= advanced or not conf['judge_release']:
                return 'Confirm preliminary round advancement and release judging evidence.'
            for entry in selected:
                if g.c.execute('SELECT COUNT(*) FROM judge_marks WHERE id=?', (entry['id'],)).fetchone()[0] < 2:
                    return 'Two independent judge reviews are required for each selected entry.'
        return None

    @app.get('/admin')
    def admin():
        role('organizer');r=rnd(); filt=request.args.get('state','all'); teamfilter=request.args.get('team','all')
        items=g.c.execute(f'SELECT {FIELDS} FROM uploads WHERE round=? ORDER BY ts DESC',(r,)).fetchall()
        counts={k:sum(x['state']==k for x in items) for k in LABELS}
        team_rows=g.c.execute('SELECT * FROM teams ORDER BY id').fetchall()
        machine_rows=[team for team in team_rows if team['machine']]
        workspace_health=[(team, s.team_health(team)) for team in machine_rows]
        reachable=sum(health=='ready' for _, health in workspace_health)
        checked=sum(health!='unknown' for _, health in workspace_health)
        acts=g.c.execute("SELECT * FROM audit WHERE event!='login' ORDER BY i DESC LIMIT 14").fetchall()
        checks={x['item']:x['note'] for x in g.c.execute('SELECT * FROM checks WHERE round=?',(r,))}
        conf=s.config(g.c,r)
        slate=selected_entries(r)
        publication_block='No official Round 2 publication on this portal.' if r=='R2' else publication_timing(r,conf) or publication_review(r,conf,slate)
        closed=s.now(g.c)>=dt.datetime.fromisoformat(s.ROUNDS[r]['deadline'])
        flags={}
        if r=='R2':
            for record in report_reviews():
                flags.setdefault(record['target'],record)
        return page('admin','Evaluation Queue and Results',report_flags=flags,conf=conf,team_checks=safety_rows() if r=='R2' else [],
                    live_open=s.now(g.c)>=s.TEMPLE_LIVE, live_reviews=g.c.execute(
                        "SELECT v.team,j.* FROM judge_marks j JOIN selections v ON v.id=j.id WHERE v.round='R2' ORDER BY v.team,j.judge"
                    ).fetchall() if r=='R2' else [],
                    selected_ids={x['id'] for x in slate},
                    rejected_selections=[x for x in slate if x['state']=='rejected'],
                    may_exclude=closed and not conf['published'],
                    items=[x for x in items if (filt=='all' or filt==x['state']) and (teamfilter=='all' or teamfilter==x['team'])],
                    counts=counts,total=len(items),checker=health_state(),machine_rows=machine_rows,
                    workspace_health=workspace_health,reachable=reachable,checked=checked,
                    team_rows=team_rows,acts=acts,checklist=s.ITEMS,checks=checks,filter_state=filt,teamfilter=teamfilter,
                    weights=s.WEIGHTS[r],opened=eligible(r) and s.open_round(g.c,r),publication_block=publication_block,
                    retry_entries=[x for x in items if x['state'] in {'scored','error'}],
                    latest_incident=next((x['id'] for x in items if x['state']=='error'),''))
    @app.get('/settings')
    def settings():
        role('organizer')
        return page('settings','Round and Team Settings',waiting_for_finalists=not s.finalists_ready(g.c),
                    conf=s.config(g.c,rnd()),team_rows=g.c.execute('SELECT * FROM teams ORDER BY id').fetchall())
    @app.post('/ops/<action>')
    def ops(action):
        role('organizer');r=rnd();f=request.form
        with s.txn(g.c):
            c=s.config(g.c,r)
            if action in {'approve','retry','incident','exclude-rejected'}:
                rid=f.get('id','')
                x=row(rid)
                if x['round']!=r:abort(409)
                note=f.get('note','').strip()[:600]
                if action=='exclude-rejected':
                    # Preserve the selection and receipt. Only an audited exception changes the publication slate.
                    if c['published'] or s.now(g.c)<dt.datetime.fromisoformat(s.ROUNDS[r]['deadline']):
                        abort(409,'Review rejected selections after the deadline and before publication.')
                    if x['state']!='rejected' or not any(u['id']==rid for u in selected_entries(r)):
                        abort(409,'Only a currently selected, rejected ONNX can be excluded.')
                    if not note or f.get('confirm')!=rid:abort(422,'Confirm the receipt and record a reason.')
                elif action=='approve':
                    if x['state']!='scored' or c['published']:abort(409,'Only completed, unpublished evaluations can be approved.')
                    g.c.execute('UPDATE uploads SET approved=1 WHERE id=?',(rid,))
                elif action=='retry':
                    if x['state'] not in {'scored','error'} or not note or c['published']:abort(409,'Provide a reason and select a completed or failed evaluation from an unpublished round.')
                    if r=='R2':
                        if get_sel(x['team'],'R2')==rid:
                            g.c.execute("UPDATE decisions SET safety='pending' WHERE round='R2' AND team=?",(x['team'],))
                        # Preserve review history, but require new marks on a rerun.
                        g.c.execute("CREATE TABLE IF NOT EXISTS judge_mark_history (judge TEXT, id TEXT, generation INTEGER, flow INTEGER, rhythm INTEGER, transitions INTEGER, note TEXT, ts TEXT, PRIMARY KEY(judge,id,generation))")
                        g.c.execute("INSERT INTO judge_mark_history SELECT judge,id,?,flow,rhythm,transitions,note,ts FROM judge_marks WHERE id=?",(x['generation'],rid))
                        g.c.execute('DELETE FROM judge_marks WHERE id=?',(rid,))
                    g.c.execute("UPDATE uploads SET state='queued',reason=NULL,approved=0,generation=generation+1,score=NULL,release_json=NULL,log=NULL,replay=NULL WHERE id=?",(rid,))
                elif not note:abort(422)
                s.audit(g.c,g.u['id'],action,rid,note)
            elif action in {'authorize-final','lock-final'}:
                if r!='R2' or c['published']:abort(409)
                allow=action=='authorize-final'
                if allow and not s.finalists_ready(g.c):
                    abort(409,'Publish Round 1 results and verify the four finalists before releasing Round 2.')
                if allow and (s.now(g.c)>=dt.datetime.fromisoformat(s.ROUNDS[r]['deadline']) or not s.kit_for(r).is_file()):
                    abort(409,'Check the final kit and deadline before opening submissions.')
                g.c.execute("INSERT INTO settings VALUES('temple_authorized',?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",('yes' if allow else 'no',))
                s.audit(g.c,g.u['id'],action,r,'Temple kit and submissions. Scheduled start still applies.')
            elif action=='clock':
                value=f.get('time','')
                # Once the board is released it is immutable even when the staging clock is moved.
                if value:
                    try:t=dt.datetime.fromisoformat(value);assert t.tzinfo
                    except (ValueError,AssertionError):abort(422,'Enter an ISO 8601 date and time with a time-zone offset.')
                    g.c.execute("INSERT INTO settings VALUES('clock',?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",(t.astimezone(s.UTC).isoformat(),))
                else:g.c.execute("DELETE FROM settings WHERE k='clock'")
                s.audit(g.c,g.u['id'],'clock',r,value)
            elif action=='round':
                if c['published']:abort(409)
                try:
                    q=int(f.get('quota',''));assert 1<=q<=20
                    start=dt.datetime.fromisoformat(f['start']) if f.get('start') else None
                    release=dt.datetime.fromisoformat(f['release_at']) if f.get('release_at') else None
                    assert not start or start.tzinfo and start<dt.datetime.fromisoformat(s.ROUNDS[r]['deadline'])
                    assert not release or release.tzinfo
                except (ValueError,AssertionError):abort(422)
                if r=='R2':release=None
                g.c.execute('UPDATE rounds SET quota=?,start=?,release_at=? WHERE id=?',(q,start.astimezone(s.UTC).isoformat() if start else None,release.astimezone(s.UTC).isoformat() if release else None,r))
                s.audit(g.c,g.u['id'],action,r,'staging settings')
            elif action=='team':
                t=f.get('team','');name=f.get('name','').strip()[:80]
                if not name or not re.fullmatch('T(0[1-9]|10)',t):abort(422)
                g.c.execute('UPDATE teams SET name=?,machine=?,connection=?,health=NULL,checked_at=NULL WHERE id=?',(name,f.get('machine','')[:60] or None,f.get('connection','')[:400] or None,t))
                s.audit(g.c,g.u['id'],action,t)
            elif action=='check':
                item=f.get('item','');note=f.get('note','').strip()[:500]
                if item not in s.ITEMS or not note:abort(422)
                g.c.execute('INSERT INTO checks VALUES(?,?,?,?) ON CONFLICT(round,item) DO UPDATE SET note=excluded.note,ts=excluded.ts',(r,item,note,s.utc().isoformat()))
                s.audit(g.c,g.u['id'],'handover_note',r,item)
            elif action=='promote':
                abort(409,'Competition activation requires confirmation of the official hardware profile and evaluation settings.')
            elif action=='judge-release':
                if r!='R2' or c['published']:abort(409)
                if s.now(g.c)<s.TEMPLE_LIVE:abort(409,'Open judging at or after 13:00 ICT on 18 December.')
                g.c.execute('UPDATE rounds SET judge_release=1 WHERE id=?',(r,))
                s.audit(g.c,g.u['id'],action,r,'live artistry judging')
            elif action=='report-review':
                if r!='R2' or c['published']:abort(409)
                rid=f.get('id','')
                entry=row(rid)
                if entry['round']!='R2' or not report_info(rid):abort(409,'The receipt must include a Round 2 report.')
                event=f.get('status','')
                note=f.get('note','').strip()
                if event not in REPORT_STATUSES or not 1<=len(note)<=600:abort(422)
                history=report_reviews(rid)
                last=history[0] if history else None
                if f.get('revision')!=str(last['i'] if last else 0):abort(409,'This review has changed. Reload the receipt.')
                was_flagged=bool(last and last['event']=='report_flagged')
                if (event=='report_flagged')==was_flagged:abort(409,'Flag a discrepancy before recording its outcome.')
                # Record a manual finding only. Never alter a score, a safety decision or a judge mark here.
                s.audit(g.c,g.u['id'],event,rid,note)
            elif action=='safety':
                if r!='R2':abort(409,'Physical robot eligibility applies only to the final round.')
                t=f.get('team','');status=f.get('status','')
                if status not in SAFETY or not re.fullmatch('T(0[1-9]|10)',t) or not f.get('note','').strip():abort(422)
                selected_review=review_state(t)
                if not selected_review:abort(409,'This team did not advance to Round 2.')
                if status=='approved':
                    screen=selected_review['screen']
                    if not screen or not screen['passed']:abort(409,f'Safety review requires a selected entry with at least {TEMPLE_MIN_FINISHES} of 24 complete runs.')
                g.c.execute('INSERT INTO decisions(round,team,safety) VALUES(?,?,?) ON CONFLICT(round,team) DO UPDATE SET safety=excluded.safety',(r,t,status))
                s.audit(g.c,g.u['id'],'safety_decision',t,status+' · '+(selected_review['id'] or 'no entry')+' · '+f['note'][:450])
            elif action=='publish':
                if r=='R2':abort(409,'The simulation leaderboard updates automatically. Organizers contact teams directly.')
                if reason:=publication_timing(r,c):abort(409,reason)
                teams=f.get('ordered_teams','').upper().split()
                if len(teams)<s.ROUNDS[r]['advance'] or len(teams)>10 or len(teams)!=len(set(teams)):abort(422,'Enter a ranking with each team ID listed once.')
                selected=selected_entries(r)
                if set(teams)!={x['team'] for x in selected}:abort(409,'Include every team with a selected entry in the ranking.')
                if reason:=publication_review(r,c,selected):abort(409,reason)
                if r=='R1' and f.get('snapshot')=='strict-r1-01':
                    _,board=strict_board()
                    final={}
                    for team in teams:
                        chosen=get_sel(team,r)
                        checked=strict_receipt(row(chosen),board.get(team))
                        if not checked:abort(409,'Verify each selected strict receipt before publication.')
                        final[team]=dict(checked,id=chosen,final=True)
                    if teams!=sorted(final,key=lambda t:(-final[t]['score'],t)):abort(409,'The order differs from the verified strict scores.')
                    g.c.execute("INSERT INTO settings(k,v) VALUES('strict_r1_final',?)",(json.dumps(final),))
                for i,t in enumerate(teams,1):g.c.execute('INSERT INTO decisions(round,team,rank,advanced) VALUES(?,?,?,?) ON CONFLICT(round,team) DO UPDATE SET rank=excluded.rank,advanced=excluded.advanced',(r,t,i,i<=s.ROUNDS[r]['advance']))
                if r=='R1':
                    # An older rehearsal flag must never trigger release on publication.
                    g.c.execute("UPDATE settings SET v='no' WHERE k='temple_authorized'")
                g.c.execute('UPDATE rounds SET published=? WHERE id=?',(s.utc().isoformat(),r))
                s.audit(g.c,g.u['id'],'published_pilot',r,' '.join(teams))
            else:abort(404)
        if request.headers.get('Accept')=='application/json':return jsonify(ok=True)
        flash('Changes saved.')
        if action=='report-review':return redirect(url_for('result',rid=rid,r='R2')+'#report-review',303)
        if action in {'authorize-final','lock-final','round'}:return redirect(url_for('settings',r=r),303)
        return redirect(url_for('admin',r=r),303)
    def judge_rows():
        if s.now(g.c)<s.TEMPLE_LIVE or not s.config(g.c,'R2')['judge_release']:return []
        approved={x['id'] for x in safety_rows() if x['passed']}
        rows=g.c.execute("""SELECT u.id,u.team,u.generation,u.approved,u.state,j.flow,j.rhythm,j.transitions,
                   'J-' || upper(substr(u.policy_sha,1,3)) || upper(substr(u.source_sha,1,3)) AS unused
            FROM selections v JOIN uploads u ON u.id=v.id
            LEFT JOIN judge_marks j ON j.id=u.id AND j.judge=?
            WHERE v.round='R2' AND u.state='scored' AND u.approved=1""" + finalist_filter() + ' ORDER BY u.ts,u.id',(g.u['id'],)).fetchall()
        return [x for x in rows if x['id'] in approved]
    def blind(r):
        import hmac,hashlib
        identity = r['id'] if not r['generation'] else f"{r['id']}/{r['generation']}"
        return 'J-'+hmac.new(key,identity.encode(),hashlib.sha256).hexdigest()[:12].upper()
    @app.get('/judge')
    def judge():
        role('judge')
        rows=sorted([(blind(x),dict(x)) for x in judge_rows()])
        return page('judge','Final Round Judging',entries=rows,released=s.config(g.c,'R2')['judge_release'],published=s.config(g.c,'R2')['published'])
    @app.post('/judge/<code>')
    def judge_item(code):
        role('judge')
        item=next((x for x in judge_rows() if blind(x)==code),None)
        if not item:abort(404)
        if s.config(g.c,'R2')['published']:abort(409,'Judging is closed because the results have been published.')
        try:
            marks=[int(request.form[k]) for k in ('flow','rhythm','transitions')]
            if not all(0<=x<=5 for x in marks):abort(422)
        except (ValueError,KeyError,AssertionError):abort(422)
        with s.txn(g.c):
            if s.config(g.c,'R2')['published']:abort(409)
            if not any(blind(x)==code for x in judge_rows()):abort(409)
            try:g.c.execute('INSERT INTO judge_marks VALUES(?,?,?,?,?,?,?)',(g.u['id'],item['id'],*marks,'',s.utc().isoformat()))
            except Exception as e:
                if 'UNIQUE constraint' in str(e):abort(409,'You have already submitted a review for this entry.')
                raise
            s.audit(g.c,g.u['id'],'judge_mark',code)
        if request.headers.get('Accept')=='application/json':return jsonify(ok=True)
        return redirect('/judge',303)
    return app
