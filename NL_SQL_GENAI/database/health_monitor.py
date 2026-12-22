from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time

from database import db as sqlite_db
from database import mysql_db


_LOGGER = logging.getLogger("nl_sql.db_health")
if not _LOGGER.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    _LOGGER.addHandler(_handler)
    _LOGGER.setLevel(logging.INFO)


def redact_sensitive_db_info(text):
    """Scrub passwords, connection strings, tokens, and environment secrets from text."""
    msg = str(text or "")
    # Redact URI credentials (e.g. mysql://user:pass@host:3306/db)
    msg = re.sub(
        r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^:@\s]+):([^@\s]+)@",
        r"\1[REDACTED]:[REDACTED]@",
        msg,
    )
    # Redact key=value secrets
    msg = re.sub(
        r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key|dsn|connection[_-]?string)\s*[:=]\s*['\"]?[^\s,'\";}]+['\"]?",
        r"\1=[REDACTED]",
        msg,
    )
    # Redact exact MYSQL_PASSWORD value if set in env
    env_pw = os.environ.get("MYSQL_PASSWORD", "")
    if env_pw and len(env_pw) >= 2:
        msg = msg.replace(env_pw, "[REDACTED]")
    return msg


def classify_database_error(exc, stage=None):
    """Distinguish connectivity errors from SQL generation, validation, and runtime query errors."""
    if stage in {"sql_validation", "sql_generation"}:
        return stage
    if exc is None:
        return ""

    msg = str(exc).lower()
    exc_type = type(exc).__name__.lower()

    if "sql execution blocked" in msg or "validation failed" in msg or "only one read-only select" in msg:
        return "sql_validation"

    if isinstance(exc, PermissionError) and ("not authorized" in msg or "role " in msg or "permission" in msg):
        return "authorization"

    connectivity_cues = (
        "can't connect",
        "cannot connect",
        "connection refused",
        "lost connection",
        "timed out",
        "timeout",
        "unknown mysql server host",
        "access denied",
        "unable to open database file",
        "database file not found",
        "no such file",
        "set mysql_database",
        "set mysql_user",
        "set mysql_password",
        "server has gone away",
        "broken pipe",
        "interfaceerror",
        "network",
    )
    if (
        isinstance(exc, (FileNotFoundError, ConnectionError, TimeoutError, OSError))
        or "interfaceerror" in exc_type
        or "connection" in exc_type
        or any(cue in msg for cue in connectivity_cues)
    ):
        return "connectivity"

    if isinstance(exc, ValueError) and any(
        cue in msg for cue in ("unknown table", "unknown column", "syntax", "blocked", "select", "limit")
    ):
        return "sql_validation"

    return "query_execution"


@dataclass
class HealthConfig:
    """Configurable thresholds and intervals for database health monitoring."""

    slow_query_threshold_ms: float = 500.0
    check_interval_seconds: int = 30
    failure_alert_threshold: int = 3
    max_query_history: int = 100
    max_log_entries: int = 50


@dataclass
class QueryMetricRecord:
    """Recorded execution latency and outcome for a single database query."""

    sql_preview: str
    duration_ms: float
    success: bool
    slow: bool = False
    error_category: str = ""
    error_message: str = ""
    recorded_at: str = ""

    def to_dict(self):
        return {
            "sql_preview": self.sql_preview,
            "duration_ms": round(float(self.duration_ms), 2),
            "success": self.success,
            "slow": self.slow,
            "error_category": self.error_category,
            "error_message": self.error_message,
            "recorded_at": self.recorded_at,
        }


@dataclass
class HealthCheckResult:
    """Result of an on-demand or scheduled database health probe."""

    status: str  # healthy | degraded | unhealthy
    backend: str
    dialect: str
    checked_at: str
    connect_ms: float = 0.0
    query_ms: float = 0.0
    total_ms: float = 0.0
    table_count: int | None = None
    indicators: dict = field(default_factory=dict)
    error_category: str = ""
    error_message: str = ""
    repeated_failure_alert: bool = False
    alert_message: str = ""
    summary: str = ""

    def to_dict(self):
        return {
            "status": self.status,
            "backend": self.backend,
            "dialect": self.dialect,
            "checked_at": self.checked_at,
            "connect_ms": round(float(self.connect_ms), 2),
            "query_ms": round(float(self.query_ms), 2),
            "total_ms": round(float(self.total_ms), 2),
            "table_count": self.table_count,
            "indicators": dict(self.indicators),
            "error_category": self.error_category,
            "error_message": self.error_message,
            "repeated_failure_alert": self.repeated_failure_alert,
            "alert_message": self.alert_message,
            "summary": self.summary,
        }


class DatabaseHealthMonitor:
    """Monitors MySQL/SQLite connectivity, latency, slow queries, and sanitized error logs."""

    def __init__(self, config=None):
        self.config = config or HealthConfig()
        self._lock = threading.Lock()
        self._consecutive_conn_failures = 0
        self._total_checks = 0
        self._failed_checks = 0
        self._total_queries = 0
        self._failed_queries = 0
        self._slow_queries = 0
        self._query_history = deque(maxlen=self.config.max_query_history)
        self._logs = deque(maxlen=self.config.max_log_entries)
        self._last_check = None
        self._stop_event = None
        self._bg_thread = None

    def _append_log(self, level, category, message):
        safe_msg = redact_sensitive_db_info(message)
        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "level": level,
            "category": category,
            "message": safe_msg,
        }
        with self._lock:
            self._logs.append(entry)
        if level == "ERROR":
            _LOGGER.error("[%s] %s", category, safe_msg)
        elif level == "WARNING":
            _LOGGER.warning("[%s] %s", category, safe_msg)
        else:
            _LOGGER.info("[%s] %s", category, safe_msg)

    def _collect_sqlite_indicators(self, conn, sqlite_path):
        indicators = {}
        try:
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            indicators["table_count"] = int(cur.fetchone()[0])
            cur.execute("PRAGMA journal_mode")
            jm = cur.fetchone()
            if jm:
                indicators["journal_mode"] = str(jm[0])
            cur.execute("PRAGMA page_count")
            pc = cur.fetchone()
            cur.execute("PRAGMA page_size")
            ps = cur.fetchone()
            if pc and ps:
                indicators["db_size_kb"] = round((int(pc[0]) * int(ps[0])) / 1024.0, 2)
            target = Path(sqlite_path) if sqlite_path else sqlite_db.DB_PATH
            if target.exists():
                indicators["file_size_kb"] = round(target.stat().st_size / 1024.0, 2)
        except Exception as exc:
            indicators["permissions_note"] = redact_sensitive_db_info(f"Partial indicators only: {exc}")
        return indicators

    def _collect_mysql_indicators(self, conn):
        indicators = {}
        try:
            cur = conn.cursor()
            cur.execute("SELECT VERSION()")
            ver = cur.fetchone()
            if ver:
                indicators["server_version"] = str(ver[0])
            cur.execute(
                "SELECT COUNT(*) FROM INFORMATION_SCHEMA.TABLES "
                "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_TYPE = 'BASE TABLE'"
            )
            tc = cur.fetchone()
            if tc:
                indicators["table_count"] = int(tc[0])
            for var_name in ("Threads_connected", "Uptime", "Queries", "Slow_queries", "Aborted_connects"):
                try:
                    cur.execute(f"SHOW GLOBAL STATUS LIKE '{var_name}'")
                    row = cur.fetchone()
                    if row and len(row) >= 2:
                        indicators[var_name.lower()] = row[1]
                except Exception:
                    indicators.setdefault("permissions_note", "Some global status metrics unavailable due to privileges.")
        except Exception as exc:
            indicators["permissions_note"] = redact_sensitive_db_info(f"Partial indicators only: {exc}")
        return indicators

    def check_health(self, adapter):
        """Run an on-demand connectivity, latency, and indicator probe against SQLite or MySQL."""
        checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        backend = getattr(adapter, "backend", "unknown") if adapter is not None else "none"
        dialect = getattr(adapter, "dialect", "Unknown") if adapter is not None else "Unknown"

        if adapter is None:
            with self._lock:
                self._total_checks += 1
                self._failed_checks += 1
                self._consecutive_conn_failures += 1
                consec = self._consecutive_conn_failures
            alert = consec >= self.config.failure_alert_threshold
            alert_msg = (
                f"Repeated connection failures ({consec} consecutive)."
                if alert
                else ""
            )
            res = HealthCheckResult(
                status="unhealthy",
                backend=backend,
                dialect=dialect,
                checked_at=checked_at,
                error_category="connectivity",
                error_message="No active database adapter configured.",
                repeated_failure_alert=alert,
                alert_message=alert_msg,
                summary="Database unreachable: no active adapter configured.",
            )
            self._append_log("ERROR", "connectivity", res.error_message)
            with self._lock:
                self._last_check = res
            return res

        t0 = time.perf_counter()
        conn = None
        connect_ms = 0.0
        query_ms = 0.0
        try:
            if backend == "sqlite":
                target = Path(adapter.sqlite_path) if adapter.sqlite_path else sqlite_db.DB_PATH
                if not target.exists():
                    raise FileNotFoundError("SQLite database file not found.")
                conn = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True, timeout=5.0)
                connect_ms = (time.perf_counter() - t0) * 1000.0
                tq = time.perf_counter()
                cur = conn.cursor()
                cur.execute("SELECT 1")
                cur.fetchone()
                query_ms = (time.perf_counter() - tq) * 1000.0
                indicators = self._collect_sqlite_indicators(conn, adapter.sqlite_path)
            elif backend == "mysql":
                conn = mysql_db.get_connection()
                connect_ms = (time.perf_counter() - t0) * 1000.0
                tq = time.perf_counter()
                cur = conn.cursor()
                cur.execute("SELECT 1")
                cur.fetchone()
                query_ms = (time.perf_counter() - tq) * 1000.0
                indicators = self._collect_mysql_indicators(conn)
            else:
                raise ValueError(f"Unsupported backend: {backend}")

            total_ms = (time.perf_counter() - t0) * 1000.0
            is_slow = query_ms >= self.config.slow_query_threshold_ms or connect_ms >= self.config.slow_query_threshold_ms
            status = "degraded" if is_slow else "healthy"
            table_count = indicators.get("table_count")
            summary = (
                f"{dialect} connection {status} "
                f"(connect={connect_ms:.1f}ms, probe={query_ms:.1f}ms"
                + (f", tables={table_count}" if table_count is not None else "")
                + ")."
            )
            with self._lock:
                self._total_checks += 1
                self._consecutive_conn_failures = 0
                res = HealthCheckResult(
                    status=status,
                    backend=backend,
                    dialect=dialect,
                    checked_at=checked_at,
                    connect_ms=connect_ms,
                    query_ms=query_ms,
                    total_ms=total_ms,
                    table_count=table_count,
                    indicators=indicators,
                    summary=summary,
                )
                self._last_check = res
            if is_slow:
                self._append_log("WARNING", "performance", summary)
            return res
        except Exception as exc:
            total_ms = (time.perf_counter() - t0) * 1000.0
            category = classify_database_error(exc) or "connectivity"
            safe_err = redact_sensitive_db_info(exc)
            with self._lock:
                self._total_checks += 1
                self._failed_checks += 1
                if category == "connectivity":
                    self._consecutive_conn_failures += 1
                consec = self._consecutive_conn_failures
            alert = consec >= self.config.failure_alert_threshold
            alert_msg = (
                f"Repeated database connection failures detected ({consec} consecutive failed checks). Verify database service and credentials."
                if alert
                else ""
            )
            summary = f"{dialect} health check failed ({category}): {safe_err}"
            res = HealthCheckResult(
                status="unhealthy",
                backend=backend,
                dialect=dialect,
                checked_at=checked_at,
                connect_ms=connect_ms,
                query_ms=query_ms,
                total_ms=total_ms,
                error_category=category,
                error_message=safe_err,
                repeated_failure_alert=alert,
                alert_message=alert_msg,
                summary=summary,
            )
            self._append_log("ERROR", category, safe_err)
            with self._lock:
                self._last_check = res
            return res
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def record_query_execution(self, sql, duration_ms, success=True, exc=None, stage=None):
        """Record query latency and classify any failure without polluting connectivity health with SQL errors."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        sql_clean = redact_sensitive_db_info(" ".join(str(sql or "").split()))[:160]
        is_slow = float(duration_ms) >= self.config.slow_query_threshold_ms
        category = "" if success else classify_database_error(exc, stage=stage)
        err_msg = "" if success else redact_sensitive_db_info(exc)

        rec = QueryMetricRecord(
            sql_preview=sql_clean,
            duration_ms=float(duration_ms),
            success=bool(success),
            slow=is_slow,
            error_category=category,
            error_message=err_msg,
            recorded_at=now,
        )
        with self._lock:
            self._total_queries += 1
            if not success:
                self._failed_queries += 1
                if category == "connectivity":
                    self._consecutive_conn_failures += 1
            else:
                self._consecutive_conn_failures = 0
            if is_slow:
                self._slow_queries += 1
            self._query_history.append(rec)

        if not success:
            self._append_log("ERROR", category or "query_execution", f"{err_msg} | sql={sql_clean}")
        elif is_slow:
            self._append_log(
                "WARNING",
                "slow_query",
                f"Slow query detected ({duration_ms:.1f}ms >= {self.config.slow_query_threshold_ms:.0f}ms): {sql_clean}",
            )
        return rec

    def get_health_summary(self):
        """Return aggregated health metrics, slow query list, active alerts, and sanitized logs."""
        with self._lock:
            history = list(self._query_history)
            logs = list(self._logs)
            last_check = self._last_check
            consec = self._consecutive_conn_failures
            total_checks = self._total_checks
            failed_checks = self._failed_checks
            total_queries = self._total_queries
            failed_queries = self._failed_queries
            slow_queries = self._slow_queries

        durations = [q.duration_ms for q in history]
        avg_ms = (sum(durations) / len(durations)) if durations else 0.0
        max_ms = max(durations) if durations else 0.0
        slow_list = [q.to_dict() for q in history if q.slow][-10:]
        repeated_alert = consec >= self.config.failure_alert_threshold
        overall_status = (
            last_check.status
            if last_check is not None
            else ("unhealthy" if repeated_alert else "unknown")
        )
        if overall_status == "healthy" and slow_queries > 0 and history and history[-1].slow:
            overall_status = "degraded"

        return {
            "status": overall_status,
            "last_check": last_check.to_dict() if last_check else None,
            "consecutive_connection_failures": consec,
            "repeated_failure_alert": repeated_alert,
            "alert_message": (
                f"Repeated database connection failures ({consec} consecutive)."
                if repeated_alert
                else ""
            ),
            "total_checks": total_checks,
            "failed_checks": failed_checks,
            "total_queries": total_queries,
            "failed_queries": failed_queries,
            "slow_queries_count": slow_queries,
            "avg_query_ms": round(avg_ms, 2),
            "max_query_ms": round(max_ms, 2),
            "slow_query_threshold_ms": self.config.slow_query_threshold_ms,
            "slow_queries": slow_list,
            "recent_logs": logs[-15:],
            "background_monitoring_active": self.is_background_running(),
            "check_interval_seconds": self.config.check_interval_seconds,
        }

    def is_background_running(self):
        return self._bg_thread is not None and self._bg_thread.is_alive()

    def start_background_monitoring(self, adapter, interval_seconds=None):
        """Start a lightweight daemon loop polling database health at the configured interval."""
        self.stop_background_monitoring()
        interval = max(1, int(interval_seconds or self.config.check_interval_seconds))
        self.config.check_interval_seconds = interval
        stop_ev = threading.Event()
        self._stop_event = stop_ev

        def _worker():
            while not stop_ev.is_set():
                self.check_health(adapter)
                if stop_ev.wait(interval):
                    break

        t = threading.Thread(target=_worker, name="db-health-monitor", daemon=True)
        self._bg_thread = t
        t.start()
        return True

    def stop_background_monitoring(self):
        if self._stop_event is not None:
            self._stop_event.set()
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=2.0)
        self._stop_event = None
        self._bg_thread = None
