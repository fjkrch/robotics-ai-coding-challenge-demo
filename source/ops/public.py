import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from flask import request, g, redirect, url_for, abort
from waitress import serve
from portal.app import create_app
from portal import store
if not os.environ.get('DANCE_PUBLIC_HOST', '').strip():
    raise RuntimeError('Configure the HTTPS hostname before starting public mode')
if not store.DB.is_file():
    raise RuntimeError('Initialize the organizer database first')
app=create_app()
app.config["PUBLIC_LOGIN_ONLY"]=True
if not app.config['SESSION_COOKIE_SECURE']:
    raise RuntimeError('Public mode requires secure cookies')
@app.before_request
def public_signin_required():
    if request.endpoint=='login' or g.u:
        return None
    if request.endpoint=='static' and request.view_args.get('filename') in {'style.css','ui.js'}:
        return None
    if request.endpoint=='health' or request.path.startswith('/api/'):
        abort(401)
    return redirect(url_for('login'))
@app.after_request
def public_headers(response):
    response.headers['X-Robots-Tag']='noindex, nofollow, noarchive'
    return response
if __name__ == '__main__':
    serve(app,listen='127.0.0.1:18793',threads=6,max_request_body_size=120000000,
      connection_limit=80,channel_timeout=180,cleanup_interval=15,
      trusted_proxy='127.0.0.1',trusted_proxy_count=1,
      trusted_proxy_headers={'x-forwarded-proto','x-forwarded-for'},
      clear_untrusted_proxy_headers=True,expose_tracebacks=False)
