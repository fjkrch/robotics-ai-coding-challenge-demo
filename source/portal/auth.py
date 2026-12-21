"""Server-side sessions and login throttling stored in the portal database."""

import secrets
from contextlib import closing

from . import store

SESSION_SECONDS = 8 * 60 * 60
LOGIN_WINDOW_SECONDS = 5 * 60
LOGIN_CLIENT_LIMIT = 60
LOGIN_ACCOUNT_LIMIT = 10


def initialize():
    with closing(store.db()) as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS auth_sessions(
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                password_stamp TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS auth_session_expiry ON auth_sessions(expires_at);
            CREATE TABLE IF NOT EXISTS login_limits(
                scope TEXT PRIMARY KEY,
                attempts INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS login_limit_expiry ON login_limits(expires_at);
        """)


def _epoch():
    return int(store.utc().timestamp())


def _fingerprint(value):
    return store.digest(value.encode("utf8"))


def account(connection, token):
    if not token:
        return None
    user = connection.execute(
        """SELECT u.id, u.role, u.team, u.hash, a.password_stamp
           FROM auth_sessions a JOIN users u ON u.id = a.user_id
           WHERE a.token_hash = ? AND a.expires_at > ?""",
        (_fingerprint(token), _epoch()),
    ).fetchone()
    if user and secrets.compare_digest(user["password_stamp"], _fingerprint(user["hash"])):
        return user
    return None


def revoke(connection, token):
    if token:
        connection.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (_fingerprint(token),))


def start(connection, user, previous_token):
    token = secrets.token_urlsafe(32)
    now = _epoch()
    with store.txn(connection):
        revoke(connection, previous_token)
        connection.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
        connection.execute(
            "INSERT INTO auth_sessions VALUES (?, ?, ?, ?)",
            (_fingerprint(token), user["id"], _fingerprint(user["hash"]), now + SESSION_SECONDS),
        )
        connection.execute("DELETE FROM login_limits WHERE scope = ?", (_account_scope(user["id"]),))
        store.audit(connection, user["id"], "login")
    return token


def _account_scope(username):
    return "user:" + _fingerprint(username)


def reserve_login(connection, address, username):
    """Count an attempt before password verification, including concurrent attempts."""
    now = _epoch()
    client_scope = "client:" + _fingerprint(address or "")
    account_scope = _account_scope(username)
    with store.txn(connection):
        connection.execute("DELETE FROM login_limits WHERE expires_at <= ?", (now,))
        rows = connection.execute(
            "SELECT scope, attempts, expires_at FROM login_limits WHERE scope IN (?, ?)",
            (client_scope, account_scope),
        )
        limits = {client_scope: LOGIN_CLIENT_LIMIT, account_scope: LOGIN_ACCOUNT_LIMIT}
        retry_after = max(
            (row["expires_at"] - now for row in rows if row["attempts"] >= limits[row["scope"]]),
            default=0,
        )
        if retry_after:
            return retry_after
        connection.executemany(
            """INSERT INTO login_limits VALUES (?, 1, ?)
               ON CONFLICT(scope) DO UPDATE SET attempts = attempts + 1""",
            [(scope, now + LOGIN_WINDOW_SECONDS) for scope in limits],
        )
    return 0
