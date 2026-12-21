"""Store a complete set of operator checks without changing assignments."""
import argparse, datetime as dt, json, os, sys
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from portal import store as s

def record(c, rows):
    if len(rows)!=10 or {x['team'] for x in rows}!={f'T{i:02}' for i in range(1,11)}:
        raise ValueError('Expected one observation per team')
    now=s.utc()
    with s.txn(c):
        for row in rows:
            team, machine, status = row['team'], row['machine'], row['health']
            stamp = dt.datetime.fromisoformat(row['checked_at'])
            if status not in ('ready','unreachable') or not -30 <= (now-stamp).total_seconds() <= 300:
                raise ValueError('Invalid or expired observation')
            old=c.execute('SELECT checked_at FROM teams WHERE id=? AND machine=?',(team,machine)).fetchone()
            if not old or (old['checked_at'] and dt.datetime.fromisoformat(old['checked_at'])>stamp):
                raise ValueError('Assignment changed or newer observation exists for '+team)
            c.execute('UPDATE teams SET health=?,checked_at=? WHERE id=?',(status,stamp.astimezone(s.UTC).isoformat(),team))
            s.audit(c,'operator-probe','team_health',team,status+' verified SSH and GPU check')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',action='store_true',required=True)
    parser.parse_args()
    if os.name=='posix' and os.geteuid()!=0:raise SystemExit('E01 operator required')
    with closing(s.db()) as c:
        record(c,json.load(sys.stdin))
    print('Recorded ten workspace checks.')
