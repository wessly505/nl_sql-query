from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3

from database.health_monitor import redact_sensitive_db_info
from database.sql_safety import is_read_only_select, parse_generated_write


ROLE_ADMIN = "administrator"
ROLE_DBA = "database_administrator"
ROLE_ANALYST = "analyst"
ROLE_READ_ONLY = "read_only"

VALID_ROLES = (ROLE_ADMIN, ROLE_DBA, ROLE_ANALYST, ROLE_READ_ONLY)

ROLE_PERMISSIONS = {
    ROLE_ADMIN: frozenset({
        "select", "insert", "update", "delete", "ddl",
        "manage_users", "view_audit_log",
    }),
    ROLE_DBA: frozenset({
        "select", "insert", "update", "delete", "ddl",
        "view_audit_log",
    }),
    ROLE_ANALYST: frozenset({"select"}),
    ROLE_READ_ONLY: frozenset({"select"}),
}

DEFAULT_RBAC_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "rbac_access.db"


def _utc_now():
    return datetime.now(timezone.utc)


def _utc_iso(dt=None):
    return (dt or _utc_now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def hash_password(password, iterations=200_000):
    """Hash a password with a per-user random salt using PBKDF2-HMAC-SHA256."""
    if not isinstance(password, str) or len(password) < 4:
        raise ValueError("Password must be at least 4 characters long.")
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password, stored_hash):
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash in constant time."""
    if not password or not stored_hash:
        return False
    try:
        algo, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except Exception:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


@dataclass
class AuthContext:
    """Verified backend user identity, role, and effective table/operation permissions."""

    username: str
    role: str
    allowed_operations: frozenset = field(default_factory=frozenset)
    allowed_tables: list | None = None  # None or ["*"] => all non-denied tables
    denied_tables: list = field(default_factory=list)
    session_token: str = ""

    def has_operation(self, operation):
        return str(operation or "").lower() in self.allowed_operations

    def is_table_allowed(self, table_name):
        tl = (table_name or "").strip().lower()
        if not tl:
            return False
        denied = {t.lower() for t in (self.denied_tables or [])}
        if tl in denied:
            return False
        if self.allowed_tables is None:
            return True
        allowed = {t.lower() for t in self.allowed_tables}
        if "*" in allowed:
            return True
        return tl in allowed

    def filter_schema(self, schema):
        """Return a copy of schema containing only tables this user is authorized to access."""
        if not schema:
            return {}
        return {
            tbl: list(cols)
            for tbl, cols in schema.items()
            if self.is_table_allowed(tbl)
        }

    def db_privilege_tier(self):
        """Return 'read_write' only when user has write/DDL rights, else 'read_only'."""
        if any(op in self.allowed_operations for op in ("insert", "update", "delete", "ddl")):
            return "read_write"
        return "read_only"


def _extract_sql_operation_and_tables(sql, full_schema=None):
    """Determine SQL operation category and all referenced table names."""
    candidate = (sql or "").strip().rstrip(";").strip()
    if not candidate:
        return "invalid", []

    cleaned = re.sub(r"'(?:''|[^'])*'", "''", candidate)

    if is_read_only_select(candidate):
        cte_names = {
            m.group(1).lower()
            for m in re.finditer(r"\b(?:WITH|,)\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s+AS\s*\(", cleaned, re.IGNORECASE)
        }
        tables = []
        for m in re.finditer(r"\b(?:FROM|JOIN)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", cleaned, re.IGNORECASE):
            tbl = m.group(1)
            if tbl.lower() not in cte_names and tbl not in tables:
                tables.append(tbl)
        return "select", tables

    # Write or DDL
    if full_schema is not None:
        try:
            op = parse_generated_write(candidate, full_schema)
            op_name = op.get("operation", "")
            tbl = op.get("table")
            tables = [tbl] if tbl else []
            if op_name == "INSERT":
                return "insert", tables
            if op_name == "UPDATE":
                return "update", tables
            if op_name == "DELETE":
                return "delete", tables
            if op_name in {"CREATE_TABLE", "DROP_TABLE", "ADD_COLUMN", "DROP_COLUMN", "RENAME_COLUMN"}:
                return "ddl", tables
        except Exception:
            pass

    # Regex fallback for raw/unparsed write or DDL statements so authorization still catches them
    first = cleaned.split(maxsplit=1)[0].upper() if cleaned.split() else ""
    if first == "INSERT":
        m = re.match(r"^INSERT\s+INTO\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", cleaned, re.IGNORECASE)
        return "insert", ([m.group(1)] if m else [])
    if first == "UPDATE":
        m = re.match(r"^UPDATE\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", cleaned, re.IGNORECASE)
        return "update", ([m.group(1)] if m else [])
    if first == "DELETE":
        m = re.match(r"^DELETE\s+FROM\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", cleaned, re.IGNORECASE)
        return "delete", ([m.group(1)] if m else [])
    if first in {"CREATE", "ALTER", "DROP", "TRUNCATE", "RENAME"}:
        m = re.search(r"\bTABLE\s+(?:IF\s+(?:NOT\s+)?EXISTS\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?", cleaned, re.IGNORECASE)
        return "ddl", ([m.group(1)] if m else [])
    return "invalid", []


def authorize_sql(sql, auth_ctx, full_schema=None):
    """Verify that auth_ctx is permitted to execute the SQL operation and touch all referenced tables."""
    if auth_ctx is None:
        return False, "Authentication is required before executing database operations.", "invalid", []

    op_type, tables = _extract_sql_operation_and_tables(sql, full_schema=full_schema)
    if op_type == "invalid":
        return False, "SQL statement is not a recognized or permitted operation.", op_type, tables

    if not auth_ctx.has_operation(op_type):
        return (
            False,
            f"Access denied: role '{auth_ctx.role}' is not permitted to perform '{op_type.upper()}' operations.",
            op_type,
            tables,
        )

    for tbl in tables:
        if not auth_ctx.is_table_allowed(tbl):
            return (
                False,
                f"Access denied: user '{auth_ctx.username}' is not authorized to access table '{tbl}'.",
                op_type,
                tables,
            )

    return True, "", op_type, tables


class RBACManager:
    """SQLite-backed Role-Based Access Management with PBKDF2 auth, sessions, and audit logs."""

    def __init__(self, db_path=None, session_ttl_minutes=480):
        self.db_path = Path(db_path) if db_path else DEFAULT_RBAC_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_ttl_minutes = int(session_ttl_minutes)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self):
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS rbac_users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    allowed_tables_json TEXT NOT NULL DEFAULT '["*"]',
                    denied_tables_json TEXT NOT NULL DEFAULT '[]',
                    custom_ops_json TEXT,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rbac_sessions (
                    session_token TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (username) REFERENCES rbac_users(username) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS rbac_audit_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    table_names TEXT NOT NULL DEFAULT '',
                    sql_preview TEXT NOT NULL DEFAULT '',
                    outcome TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT ''
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    def count_users(self):
        conn = self._connect()
        try:
            row = conn.execute("SELECT COUNT(*) FROM rbac_users").fetchone()
            return int(row[0])
        finally:
            conn.close()

    def _build_auth_context(self, row, session_token=""):
        role = row["role"]
        allowed_tables = json.loads(row["allowed_tables_json"] or '["*"]')
        denied_tables = json.loads(row["denied_tables_json"] or "[]")
        custom_ops = json.loads(row["custom_ops_json"]) if row["custom_ops_json"] else None
        ops = frozenset(custom_ops) if custom_ops is not None else ROLE_PERMISSIONS.get(role, frozenset())
        return AuthContext(
            username=row["username"],
            role=role,
            allowed_operations=ops,
            allowed_tables=allowed_tables,
            denied_tables=denied_tables,
            session_token=session_token,
        )

    def create_user(
        self,
        username,
        password,
        role=ROLE_READ_ONLY,
        allowed_tables=None,
        denied_tables=None,
        custom_operations=None,
        acting_user=None,
    ):
        """Create a new RBAC user; requires administrator permission once users exist."""
        if self.count_users() > 0:
            if acting_user is None or not acting_user.has_operation("manage_users"):
                raise PermissionError("Administrator privileges are required to create users.")

        clean_user = (username or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9_.-]{2,40}", clean_user):
            raise ValueError("Username must be 2-40 characters (letters, digits, _, ., -).")
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported role '{role}'. Must be one of: {', '.join(VALID_ROLES)}.")

        pw_hash = hash_password(password)
        now = _utc_iso()
        allowed_json = json.dumps(list(allowed_tables) if allowed_tables is not None else ["*"])
        denied_json = json.dumps(list(denied_tables) if denied_tables is not None else [])
        ops_json = json.dumps(sorted(custom_operations)) if custom_operations is not None else None

        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO rbac_users (
                    username, password_hash, role, allowed_tables_json,
                    denied_tables_json, custom_ops_json, is_active, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (clean_user, pw_hash, role, allowed_json, denied_json, ops_json, now, now),
            )
            conn.commit()
        finally:
            conn.close()

        actor = acting_user.username if acting_user else "bootstrap"
        actor_role = acting_user.role if acting_user else ROLE_ADMIN
        self.log_audit(
            username=actor,
            role=actor_role,
            action="USER_CREATED",
            outcome="allowed",
            detail=f"Created user '{clean_user}' with role '{role}'.",
        )
        return clean_user

    def authenticate(self, username, password):
        """Authenticate credentials and issue a time-bounded session token."""
        clean_user = (username or "").strip().lower()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM rbac_users WHERE username = ?",
                (clean_user,),
            ).fetchone()
            if row is None or not row["is_active"] or not verify_password(password, row["password_hash"]):
                self.log_audit(
                    username=clean_user or "unknown",
                    role=row["role"] if row is not None else "unknown",
                    action="LOGIN_FAILED",
                    outcome="denied",
                    detail="Invalid username, password, or inactive account.",
                )
                return None

            token = secrets.token_urlsafe(32)
            now = _utc_now()
            expires = now + timedelta(minutes=self.session_ttl_minutes)
            conn.execute(
                """
                INSERT INTO rbac_sessions (session_token, username, created_at, expires_at, revoked)
                VALUES (?, ?, ?, ?, 0)
                """,
                (token, clean_user, _utc_iso(now), _utc_iso(expires)),
            )
            conn.commit()
            ctx = self._build_auth_context(row, session_token=token)
        finally:
            conn.close()

        self.log_audit(
            username=ctx.username,
            role=ctx.role,
            action="LOGIN_SUCCESS",
            outcome="allowed",
            detail="Session authenticated.",
        )
        return ctx

    def validate_session(self, session_token):
        """Return verified AuthContext for an active, unexpired session token, else None."""
        if not session_token:
            return None
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT u.*, s.expires_at, s.revoked
                FROM rbac_sessions s
                JOIN rbac_users u ON u.username = s.username
                WHERE s.session_token = ?
                """,
                (session_token,),
            ).fetchone()
            if row is None or row["revoked"] or not row["is_active"]:
                return None
            expires_dt = datetime.strptime(row["expires_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            if _utc_now() >= expires_dt:
                return None
            return self._build_auth_context(row, session_token=session_token)
        finally:
            conn.close()

    def logout(self, session_token):
        if not session_token:
            return False
        ctx = self.validate_session(session_token)
        conn = self._connect()
        try:
            cur = conn.execute(
                "UPDATE rbac_sessions SET revoked = 1 WHERE session_token = ?",
                (session_token,),
            )
            conn.commit()
            revoked = cur.rowcount > 0
        finally:
            conn.close()
        if ctx is not None:
            self.log_audit(
                username=ctx.username,
                role=ctx.role,
                action="LOGOUT",
                outcome="allowed",
                detail="Session terminated.",
            )
        return revoked

    def update_user_permissions(
        self,
        acting_user,
        target_username,
        role=None,
        allowed_tables=None,
        denied_tables=None,
        custom_operations=None,
        is_active=None,
    ):
        """Update role, table scope, or active status for a user (administrator only)."""
        if acting_user is None or not acting_user.has_operation("manage_users"):
            raise PermissionError("Administrator privileges are required to modify permissions.")

        clean_target = (target_username or "").strip().lower()
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM rbac_users WHERE username = ?",
                (clean_target,),
            ).fetchone()
            if row is None:
                raise ValueError(f"User '{clean_target}' not found.")

            new_role = role if role is not None else row["role"]
            if new_role not in VALID_ROLES:
                raise ValueError(f"Unsupported role '{new_role}'.")
            new_allowed = json.dumps(list(allowed_tables)) if allowed_tables is not None else row["allowed_tables_json"]
            new_denied = json.dumps(list(denied_tables)) if denied_tables is not None else row["denied_tables_json"]
            if custom_operations is not None:
                new_ops = json.dumps(sorted(custom_operations))
            elif role is not None:
                new_ops = None
            else:
                new_ops = row["custom_ops_json"]
            new_active = int(bool(is_active)) if is_active is not None else row["is_active"]

            conn.execute(
                """
                UPDATE rbac_users
                SET role = ?, allowed_tables_json = ?, denied_tables_json = ?,
                    custom_ops_json = ?, is_active = ?, updated_at = ?
                WHERE username = ?
                """,
                (new_role, new_allowed, new_denied, new_ops, new_active, _utc_iso(), clean_target),
            )
            conn.commit()
        finally:
            conn.close()

        self.log_audit(
            username=acting_user.username,
            role=acting_user.role,
            action="PERMISSION_UPDATED",
            outcome="allowed",
            detail=f"Updated '{clean_target}' (role={new_role}, active={bool(new_active)}).",
        )
        return True

    def list_users(self, acting_user):
        if acting_user is None or not acting_user.has_operation("manage_users"):
            raise PermissionError("Administrator privileges are required to list users.")
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT username, role, allowed_tables_json, denied_tables_json,
                       custom_ops_json, is_active, created_at, updated_at
                FROM rbac_users
                ORDER BY username ASC
                """
            ).fetchall()
            out = []
            for r in rows:
                out.append({
                    "username": r["username"],
                    "role": r["role"],
                    "allowed_tables": json.loads(r["allowed_tables_json"] or '["*"]'),
                    "denied_tables": json.loads(r["denied_tables_json"] or "[]"),
                    "custom_operations": json.loads(r["custom_ops_json"]) if r["custom_ops_json"] else None,
                    "is_active": bool(r["is_active"]),
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                })
            return out
        finally:
            conn.close()

    def log_audit(
        self,
        username,
        role,
        action,
        outcome="allowed",
        table_names=None,
        sql_preview="",
        detail="",
    ):
        tables_txt = ", ".join(table_names) if isinstance(table_names, (list, tuple, set)) else str(table_names or "")
        safe_sql = redact_sensitive_db_info(" ".join(str(sql_preview or "").split()))[:200]
        safe_detail = redact_sensitive_db_info(detail)[:300]
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO rbac_audit_logs (
                    timestamp, username, role, action, table_names, sql_preview, outcome, detail
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (_utc_iso(), str(username or "unknown"), str(role or "unknown"), action, tables_txt, safe_sql, outcome, safe_detail),
            )
            conn.commit()
        finally:
            conn.close()

    def get_audit_logs(self, acting_user, limit=100):
        if acting_user is None or not acting_user.has_operation("view_audit_log"):
            raise PermissionError("Administrator or DBA privileges are required to view audit logs.")
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT log_id, timestamp, username, role, action, table_names, sql_preview, outcome, detail
                FROM rbac_audit_logs
                ORDER BY log_id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def ensure_demo_accounts(self):
        """Bootstrap standard demo accounts when the RBAC user table is empty."""
        if self.count_users() > 0:
            return False
        admin_pw = os.environ.get("NL_SQL_ADMIN_PASSWORD", "Admin@1234")
        dba_pw = os.environ.get("NL_SQL_DBA_PASSWORD", "Dba@1234")
        analyst_pw = os.environ.get("NL_SQL_ANALYST_PASSWORD", "Analyst@1234")
        viewer_pw = os.environ.get("NL_SQL_VIEWER_PASSWORD", "Viewer@1234")

        self.create_user("admin", admin_pw, role=ROLE_ADMIN, allowed_tables=["*"])
        admin_ctx = self.authenticate("admin", admin_pw)
        self.create_user("dba_user", dba_pw, role=ROLE_DBA, allowed_tables=["*"], acting_user=admin_ctx)
        self.create_user(
            "analyst_user",
            analyst_pw,
            role=ROLE_ANALYST,
            allowed_tables=["*"],
            denied_tables=["employees"],
            acting_user=admin_ctx,
        )
        self.create_user(
            "viewer_user",
            viewer_pw,
            role=ROLE_READ_ONLY,
            allowed_tables=["products", "orders"],
            acting_user=admin_ctx,
        )
        if admin_ctx:
            self.logout(admin_ctx.session_token)
        return True
