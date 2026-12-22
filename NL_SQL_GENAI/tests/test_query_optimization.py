import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import AgentOrchestrator, QueryOptimizationAgent
from database import RBACManager, ROLE_READ_ONLY
from database.adapter import DatabaseAdapter


class _FakeMySQLExplainCursor:
    def __init__(self, deny=False):
        self._deny = deny
        self.description = [("id",), ("select_type",), ("table",), ("type",), ("key",), ("rows",), ("Extra",)]

    def execute(self, sql):
        if self._deny:
            raise PermissionError("EXPLAIN command denied to user")

    def fetchall(self):
        return [(1, "SIMPLE", "orders", "ALL", None, 2500, "Using where; Using filesort")]


class _FakeMySQLExplainConn:
    def __init__(self, deny=False):
        self._deny = deny

    def cursor(self):
        return _FakeMySQLExplainCursor(deny=self._deny)

    def close(self):
        pass


class IntelligentQueryOptimizationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "opt_test.db"
        self.rbac_path = Path(self.tmpdir.name) / "opt_rbac.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL
                );
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    order_date TEXT NOT NULL
                );
                INSERT INTO customers VALUES
                    (1, 'Ravi', 'Chennai'),
                    (2, 'Anu', 'Bangalore'),
                    (3, 'Karthik', 'Mumbai');
                INSERT INTO orders VALUES
                    (101, 1, 500.0, '2026-01-10'),
                    (102, 1, 700.0, '2026-02-15'),
                    (103, 2, 900.0, '2026-03-01');
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.schema = self.adapter.get_schema()
        self.orchestrator = AgentOrchestrator()
        self.opt_agent = QueryOptimizationAgent()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_orchestrator_attaches_pre_execution_optimization_analysis(self):
        resp = self.orchestrator.run(
            "Show all customers",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertTrue(resp.validation_passed)
        self.assertFalse(resp.execution_allowed)
        self.assertIsNotNone(resp.optimization)
        opt = resp.optimization
        self.assertEqual(opt["plan_backend"], "SQLite")
        self.assertTrue(opt["execution_plan"])
        categories = {f["category"] for f in opt["findings"]}
        self.assertIn("projection", categories)  # SELECT * detected
        self.assertFalse(opt["has_optimized_alternative"])
        self.assertIn("no automated rewrite", opt["comparison_summary"].lower())

    def test_rewrites_correlated_subquery_and_in_subquery_preserving_semantics_and_no_auto_index(self):
        # Correlated scalar subquery -> LEFT JOIN + GROUP BY
        corr_sql = (
            "SELECT customers.customer_id, customers.name, "
            "(SELECT COUNT(*) FROM orders WHERE orders.customer_id = customers.customer_id) AS order_count "
            "FROM customers"
        )
        rep = self.opt_agent.analyze(
            "Show customer details with their total order count",
            corr_sql,
            self.schema,
            adapter=self.adapter,
        )
        self.assertEqual(rep.status, "ok")
        self.assertTrue(rep.has_optimized_alternative)
        self.assertTrue(rep.optimized_validated)
        self.assertIn("LEFT JOIN", rep.optimized_sql.upper())
        self.assertIn("GROUP BY", rep.optimized_sql.upper())

        # Verify identical semantics & measured comparison
        bench = self.orchestrator.compare_query_performance(
            corr_sql,
            rep.optimized_sql,
            self.adapter,
            approved=True,
        )
        self.assertEqual(bench["original_rows"], 3)
        self.assertEqual(bench["optimized_rows"], 3)
        self.assertIsNotNone(bench["original_duration_ms"])
        self.assertIsNotNone(bench["optimized_duration_ms"])
        self.assertIn("Measured:", bench["comparison_summary"])

        # Advisory index suggestions never create indexes automatically
        _, orig_indexes = self.adapter.execute_query(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name IN ('customers', 'orders')"
        )
        in_sql = "SELECT * FROM customers WHERE customer_id IN (SELECT customer_id FROM orders)"
        rep_in = self.opt_agent.analyze("Show customers with orders", in_sql, self.schema, adapter=self.adapter)
        self.assertTrue(rep_in.has_optimized_alternative)
        self.assertIn("INNER JOIN", rep_in.optimized_sql.upper())
        self.assertTrue(any("Advisory (not auto-created)" in s for s in rep_in.index_suggestions))
        _, after_indexes = self.adapter.execute_query(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name IN ('customers', 'orders')"
        )
        self.assertEqual(orig_indexes, after_indexes)

    def test_detects_non_sargable_filters_repeated_calcs_and_mysql_explain(self):
        bad_sql = (
            "SELECT name, city FROM customers WHERE name LIKE '%ar%'"
        )
        rep = self.opt_agent.analyze("Find customers", bad_sql, self.schema, adapter=self.adapter)
        self.assertTrue(any("LIKE" in f.message for f in rep.findings))

        year_sql = "SELECT order_id, amount FROM orders WHERE YEAR(order_date) = 2026"
        rep_yr = self.opt_agent.analyze("Orders in 2026", year_sql, self.schema, adapter=self.adapter)
        self.assertTrue(rep_yr.has_optimized_alternative)
        self.assertIn("2026-01-01", rep_yr.optimized_sql)
        self.assertIn("2027-01-01", rep_yr.optimized_sql)

        # MySQL EXPLAIN supported when permitted, and degrades cleanly when denied
        mysql_adapter = DatabaseAdapter(backend="mysql")
        with patch("database.mysql_db.get_connection", return_value=_FakeMySQLExplainConn(deny=False)), \
             patch("database.mysql_db.validate_select_sql", return_value=None):
            rep_my = self.opt_agent.analyze(
                "Orders",
                "SELECT order_id, amount FROM orders WHERE customer_id = 1 ORDER BY amount",
                self.schema,
                adapter=mysql_adapter,
            )
            self.assertEqual(rep_my.plan_backend, "MySQL")
            self.assertTrue(any("type=ALL" in f.message for f in rep_my.findings))
            self.assertTrue(any("filesort" in f.message for f in rep_my.findings))

        with patch("database.mysql_db.get_connection", return_value=_FakeMySQLExplainConn(deny=True)):
            rep_denied = self.opt_agent.analyze(
                "Orders",
                "SELECT order_id FROM orders",
                self.schema,
                adapter=mysql_adapter,
            )
            self.assertIn("unavailable", rep_denied.plan_note.lower())

    def test_benchmark_enforces_approval_and_rbac(self):
        rbac = RBACManager(db_path=self.rbac_path)
        rbac.create_user("admin", "Admin!123", role="administrator", allowed_tables=["*"])
        admin_ctx = rbac.authenticate("admin", "Admin!123")
        rbac.create_user("viewer", "Viewer!123", role=ROLE_READ_ONLY, allowed_tables=["customers"], acting_user=admin_ctx)
        viewer_ctx = rbac.authenticate("viewer", "Viewer!123")

        with self.assertRaises(PermissionError):
            self.orchestrator.compare_query_performance(
                "SELECT customer_id FROM customers",
                "SELECT customer_id FROM customers",
                self.adapter,
                approved=False,
            )

        with self.assertRaises(PermissionError):
            self.orchestrator.compare_query_performance(
                "SELECT order_id FROM orders",
                "SELECT order_id FROM orders",
                self.adapter,
                approved=True,
                auth_ctx=viewer_ctx,
                rbac_manager=rbac,
            )


if __name__ == "__main__":
    unittest.main()
