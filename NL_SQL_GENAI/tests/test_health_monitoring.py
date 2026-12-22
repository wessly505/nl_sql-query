import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import AgentOrchestrator
from database import (
    DatabaseHealthMonitor,
    HealthConfig,
    classify_database_error,
    redact_sensitive_db_info,
)
from database.adapter import DatabaseAdapter


class _FakeMySQLCursor:
    def __init__(self, deny_global_status=False):
        self._deny_global_status = deny_global_status
        self._last = None

    def execute(self, sql):
        low = sql.strip().lower()
        if low == "select 1":
            self._last = (1,)
        elif low == "select version()":
            self._last = ("9.1.0-MySQL",)
        elif "information_schema.tables" in low:
            self._last = (4,)
        elif "show global status" in low:
            if self._deny_global_status:
                raise PermissionError("Access denied; you need PROCESS privilege")
            self._last = ("Threads_connected", "3")
        else:
            self._last = None

    def fetchone(self):
        return self._last


class _FakeMySQLConn:
    def __init__(self, deny_global_status=False):
        self._deny = deny_global_status
        self.closed = False

    def cursor(self):
        return _FakeMySQLCursor(deny_global_status=self._deny)

    def close(self):
        self.closed = True


class DatabaseHealthMonitoringTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "health_test.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE products (
                    product_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    price REAL NOT NULL
                );
                INSERT INTO products VALUES (1, 'Laptop', 1200.0);
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_sqlite_health_check_measures_latency_and_indicators(self):
        monitor = DatabaseHealthMonitor()
        res = monitor.check_health(self.adapter)

        self.assertEqual(res.status, "healthy")
        self.assertEqual(res.backend, "sqlite")
        self.assertEqual(res.dialect, "SQLite")
        self.assertGreaterEqual(res.connect_ms, 0.0)
        self.assertGreaterEqual(res.query_ms, 0.0)
        self.assertEqual(res.table_count, 1)
        self.assertIn("journal_mode", res.indicators)
        self.assertIn("db_size_kb", res.indicators)
        self.assertFalse(res.repeated_failure_alert)
        self.assertIn("healthy", res.summary.lower())

    def test_mysql_health_check_and_permission_tolerant_indicators(self):
        mysql_adapter = DatabaseAdapter(backend="mysql")
        monitor = DatabaseHealthMonitor()

        with patch("database.mysql_db.get_connection", return_value=_FakeMySQLConn(deny_global_status=True)):
            res = monitor.check_health(mysql_adapter)

        self.assertEqual(res.status, "healthy")
        self.assertEqual(res.dialect, "MySQL")
        self.assertEqual(res.table_count, 4)
        self.assertEqual(res.indicators.get("server_version"), "9.1.0-MySQL")
        self.assertIn("privileges", res.indicators.get("permissions_note", "").lower())

    def test_repeated_connection_failures_trigger_alert_and_redact_secrets(self):
        missing_adapter = DatabaseAdapter(backend="sqlite", sqlite_path=Path(self.tmpdir.name) / "missing.db")
        monitor = DatabaseHealthMonitor(config=HealthConfig(failure_alert_threshold=3))

        r1 = monitor.check_health(missing_adapter)
        r2 = monitor.check_health(missing_adapter)
        self.assertEqual(r1.status, "unhealthy")
        self.assertFalse(r1.repeated_failure_alert)
        self.assertFalse(r2.repeated_failure_alert)

        r3 = monitor.check_health(missing_adapter)
        self.assertEqual(r3.status, "unhealthy")
        self.assertTrue(r3.repeated_failure_alert)
        self.assertIn("3 consecutive", r3.alert_message)

        # Verify password & URI redaction
        with patch.dict(os.environ, {"MYSQL_PASSWORD": "SuperSecretPassword123"}):
            raw = "Can't connect to mysql://admin:SuperSecretPassword123@db.internal:3306/prod password=SuperSecretPassword123"
            redacted = redact_sensitive_db_info(raw)
            self.assertNotIn("SuperSecretPassword123", redacted)
            self.assertIn("[REDACTED]", redacted)

        # Recovery resets consecutive failure counter
        ok_res = monitor.check_health(self.adapter)
        self.assertEqual(ok_res.status, "healthy")
        self.assertFalse(ok_res.repeated_failure_alert)
        self.assertEqual(monitor.get_health_summary()["consecutive_connection_failures"], 0)

    def test_distinguishes_connectivity_from_sql_validation_and_tracks_slow_queries(self):
        monitor = DatabaseHealthMonitor(config=HealthConfig(slow_query_threshold_ms=50.0))
        orch = AgentOrchestrator(health_monitor=monitor)

        # Valid fast query
        exec_res = orch.execute_read("SELECT * FROM products", self.adapter, approved=True)
        self.assertEqual(len(exec_res.rows), 1)

        # SQL validation failure must NOT increment consecutive connection failures
        with self.assertRaises(ValueError):
            orch.execute_read("SELECT * FROM nonexistent_table", self.adapter, approved=True)

        summary = monitor.get_health_summary()
        self.assertEqual(summary["total_queries"], 2)
        self.assertEqual(summary["failed_queries"], 1)
        self.assertEqual(summary["consecutive_connection_failures"], 0)
        self.assertEqual(
            classify_database_error(ValueError("SQL execution blocked: unknown table")),
            "sql_validation",
        )
        self.assertEqual(
            classify_database_error(ConnectionError("Can't connect to MySQL server on '127.0.0.1'")),
            "connectivity",
        )

        # Slow query tracking
        monitor.record_query_execution("SELECT * FROM products", duration_ms=120.0, success=True)
        summary2 = monitor.get_health_summary()
        self.assertEqual(summary2["slow_queries_count"], 1)
        self.assertEqual(len(summary2["slow_queries"]), 1)

    def test_configurable_background_monitoring_starts_and_stops(self):
        monitor = DatabaseHealthMonitor(config=HealthConfig(check_interval_seconds=1))
        monitor.start_background_monitoring(self.adapter, interval_seconds=1)
        try:
            self.assertTrue(monitor.is_background_running())
            time.sleep(0.15)
            summary = monitor.get_health_summary()
            self.assertGreaterEqual(summary["total_checks"], 1)
            self.assertEqual(summary["status"], "healthy")
        finally:
            monitor.stop_background_monitoring()
        self.assertFalse(monitor.is_background_running())


if __name__ == "__main__":
    unittest.main()
