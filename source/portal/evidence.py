"""Approve validated evaluation evidence, independent of ranking, selection and safety."""
import json
from portal import store as s


def approve_evidence(c, rid, generation):
    """Run in the same write transaction as the worker's scored receipt."""
    if not c.in_transaction:
        raise RuntimeError("Approval must be atomic with the audit record")
    row = c.execute("""
        SELECT u.round, u.policy_sha, u.source_sha, u.release_json, u.score
        FROM uploads u JOIN rounds r ON r.id=u.round
        JOIN private_results p ON p.id=u.id AND p.generation=u.generation
        WHERE u.id=? AND u.generation=? AND u.state='scored' AND u.approved=0
          AND r.published IS NULL AND u.reason IS NULL AND u.score BETWEEN 0 AND 100
          AND length(u.log)>0 AND substr(u.replay,5,4)=X'66747970'
          AND length(u.release_json)>0 AND length(p.details)>0
    """, (rid, generation)).fetchone()
    if row is None or row['round'] not in s.ROUNDS:
        return False
    try:
        data = json.loads(row['release_json'])
        lineage = data['lineage']
        if (lineage['round'] != row['round'] or lineage['policy_sha256'] != row['policy_sha']
                or lineage['source_sha256'] != row['source_sha']
                or type(data['technical']) not in (int, float) or data['technical'] != row['score']):
            return False
    except (TypeError, ValueError, KeyError):
        return False
    changed = c.execute("""UPDATE uploads SET approved=1
        WHERE id=? AND generation=? AND state='scored' AND approved=0""", (rid, generation))
    if changed.rowcount != 1:
        return False
    s.audit(c, 'auto-evidence', 'approve', rid, f"Validated evaluation evidence, generation={generation}")
    return True
