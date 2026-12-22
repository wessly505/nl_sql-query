import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents import (
    AgentOrchestrator,
    AnomalyConfig,
    AnomalyDetectionAgent,
    INTENT_SQL_EXPLANATION,
    QueryExecutionResult,
)
from database.adapter import DatabaseAdapter
from memory import ConversationMemoryManager, ConversationStore


class AnomalyDetectionTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "anomaly_test.db"
        self.mem_path = Path(self.tmpdir.name) / "anomaly_mem.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE daily_sales (
                    sale_date TEXT PRIMARY KEY,
                    sales REAL NOT NULL
                );
                INSERT INTO daily_sales VALUES
                    ('2026-03-01', 10000.0),
                    ('2026-03-02', 12500.0),
                    ('2026-03-03', 15000.0),
                    ('2026-03-04', 18000.0),
                    ('2026-03-05', 20000.0),
                    ('2026-03-06', 200000.0),
                    ('2026-03-07', 14000.0);
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.store = ConversationStore(db_path=self.mem_path)
        self.memory_mgr = ConversationMemoryManager(store=self.store)
        self.conn_key = f"sqlite:{self.db_path}"
        self.orchestrator = AgentOrchestrator()
        self.agent = AnomalyDetectionAgent()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_detects_daily_sales_spike_explains_evidence_and_never_modifies_db(self):
        conv = self.memory_mgr.start_conversation("alice", self.conn_key, dialect="SQLite")
        cid = conv["conversation_id"]

        resp = self.orchestrator.run(
            "Show all daily_sales",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(resp.status, "ok")

        exec_res = self.orchestrator.execute_read(
            resp.sql,
            self.adapter,
            approved=True,
            response=resp,
            question="Show all daily_sales",
            memory_manager=self.memory_mgr,
            user_id="alice",
            connection_key=self.conn_key,
        )

        self.assertIsNotNone(exec_res.anomalies)
        self.assertEqual(exec_res.anomalies["status"], "anomalies_detected")
        flagged = exec_res.anomalies["anomalies"]
        self.assertGreaterEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["value"], 200000.0)
        self.assertEqual(flagged[0]["entity_label"], "2026-03-06")
        self.assertIn("200,000", flagged[0]["reason"])
        self.assertIn("not a confirmed data error or fraudulent activity", flagged[0]["disclaimer"])

        # Verify database records were NOT modified or deleted
        _, remaining = self.adapter.execute_query("SELECT COUNT(*) FROM daily_sales")
        self.assertEqual(remaining[0][0], 7)

        # Follow-up question investigating flagged record
        follow = self.orchestrator.run(
            "Explain the previous SQL query and anomalies",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(follow.intent, INTENT_SQL_EXPLANATION)
        self.assertIn("200,000", follow.text_response)

    def test_supports_configurable_thresholds_and_methods(self):
        rows = [(f"item_{i}", 100.0 + (i % 3) * 5.0) for i in range(35)]
        rows.append(("item_outlier", 180.0))
        res = QueryExecutionResult(
            columns=["item", "amount"],
            rows=rows,
            truncated=False,
            row_limit=500,
        )

        # Strict Z-score catches 180.0
        strict = self.agent.analyze(
            "Show amounts",
            "SELECT * FROM items",
            res,
            config=AnomalyConfig(method="zscore", z_threshold=2.0),
        )
        self.assertEqual(strict.status, "anomalies_detected")
        self.assertEqual(strict.anomalies[0].method, "zscore")

        # Very permissive Z-score ignores 180.0
        loose = self.agent.analyze(
            "Show amounts",
            "SELECT * FROM items",
            res,
            config=AnomalyConfig(method="zscore", z_threshold=10.0),
        )
        self.assertEqual(loose.status, "no_anomalies_detected")

    def test_handles_missing_values_and_insufficient_data_safely(self):
        small_res = QueryExecutionResult(
            columns=["day", "sales"],
            rows=[("d1", 100.0), ("d2", 200.0)],
            truncated=False,
            row_limit=500,
        )
        small_report = self.agent.analyze("Show sales", "SELECT * FROM sales", small_res)
        self.assertEqual(small_report.status, "insufficient_data")

        # Missing values + uniform baseline -> no crash and no false positive
        uniform_with_nulls = QueryExecutionResult(
            columns=["day", "sales"],
            rows=[("d1", 100.0), ("d2", None), ("d3", 100.0), ("d4", 100.0), ("d5", 100.0)],
            truncated=False,
            row_limit=500,
        )
        uniform_report = self.agent.analyze("Show sales", "SELECT * FROM sales", uniform_with_nulls)
        self.assertEqual(uniform_report.status, "no_anomalies_detected")


if __name__ == "__main__":
    unittest.main()
