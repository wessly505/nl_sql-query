import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents import (
    AgentOrchestrator,
    DataInsightAgent,
    INTENT_SQL_EXPLANATION,
    QueryExecutionResult,
)
from database.adapter import DatabaseAdapter
from memory import ConversationMemoryManager, ConversationStore


class AutomatedDataInsightTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "insights_test.db"
        self.mem_path = Path(self.tmpdir.name) / "insights_mem.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE monthly_sales (
                    month TEXT NOT NULL,
                    sales REAL NOT NULL
                );
                INSERT INTO monthly_sales VALUES
                    ('2026-01', 1000.0),
                    ('2026-02', 1500.0),
                    ('2026-03', 1200.0),
                    ('2026-04', 2200.0);

                CREATE TABLE regional_products (
                    region TEXT NOT NULL,
                    revenue REAL NOT NULL,
                    units_sold INTEGER NOT NULL
                );
                INSERT INTO regional_products VALUES
                    ('South', 4000.0, 40),
                    ('North', 1000.0, 10),
                    ('West', 2000.0, 20),
                    ('East', 3000.0, 30);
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
        self.insight_agent = DataInsightAgent()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_monthly_sales_discovers_extremes_totals_average_and_changes(self):
        conv = self.memory_mgr.start_conversation("alice", self.conn_key, dialect="SQLite")
        cid = conv["conversation_id"]

        resp = self.orchestrator.run(
            "Show all monthly_sales",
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
            question="Show all monthly_sales",
            memory_manager=self.memory_mgr,
            user_id="alice",
            connection_key=self.conn_key,
        )

        self.assertIsNotNone(exec_res.insights)
        items = exec_res.insights["insights"]
        types = {i["insight_type"] for i in items}
        self.assertIn("extreme", types)
        self.assertIn("summary", types)
        self.assertIn("trend", types)

        extreme = next(i for i in items if i["insight_type"] == "extreme")
        self.assertEqual(extreme["metrics"]["max_period"], "2026-04")
        self.assertEqual(extreme["metrics"]["max_value"], 2200.0)
        self.assertEqual(extreme["metrics"]["min_period"], "2026-01")
        self.assertEqual(extreme["metrics"]["min_value"], 1000.0)

        summary = next(i for i in items if i["insight_type"] == "summary")
        self.assertEqual(summary["metrics"]["total"], 5900.0)
        self.assertEqual(summary["metrics"]["average"], 1475.0)

        trend = next(i for i in items if i["insight_type"] == "trend")
        self.assertEqual(trend["metrics"]["net_change"], 1200.0)
        self.assertEqual(trend["metrics"]["max_gain"], 1000.0)
        self.assertEqual(trend["metrics"]["max_drop"], -300.0)
        # Possible explanation is separated from factual observation
        self.assertTrue(trend["possible_explanation"])

        # Follow-up question about discovered insights uses recorded insight metadata
        follow = self.orchestrator.run(
            "Explain the key insights from those results",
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
        self.assertEqual(follow.answer_type, "text")
        self.assertIn("2026-04", follow.text_response)
        self.assertIn("5,900", follow.text_response)

    def test_group_comparisons_and_correlation_separate_fact_from_causation(self):
        exec_res = self.orchestrator.execute_read(
            "SELECT region, revenue, units_sold FROM regional_products",
            self.adapter,
            approved=True,
            question="Compare regional revenue and units sold",
        )
        items = exec_res.insights["insights"]
        comp = next(i for i in items if i["insight_type"] == "comparison")
        self.assertEqual(comp["metrics"]["top_group"], "South")
        self.assertEqual(comp["metrics"]["top_share_pct"], 40.0)
        self.assertEqual(comp["metrics"]["bottom_group"], "North")

        rel = next(i for i in items if i["insight_type"] == "relationship")
        self.assertGreaterEqual(rel["metrics"]["pearson_r"], 0.99)
        self.assertIn("does not prove causation", rel["possible_explanation"])

    def test_handles_empty_missing_duplicate_and_truncated_datasets(self):
        # Empty dataset
        empty_res = QueryExecutionResult(
            columns=["month", "sales"],
            rows=[],
            truncated=False,
            row_limit=500,
        )
        empty_report = self.insight_agent.analyze("Show sales", "SELECT * FROM monthly_sales", empty_res)
        self.assertEqual(empty_report.data_profile["row_count"], 0)
        self.assertIn("0 rows", empty_report.narrative)

        # Missing values + duplicate rows + truncation
        messy_rows = [
            ("South", 100.0),
            ("South", 100.0),  # duplicate
            ("North", None),   # missing numeric
            ("West", 300.0),
        ] + [("East", float(i)) for i in range(1, 51)]
        messy_res = QueryExecutionResult(
            columns=["region", "sales"],
            rows=messy_rows,
            truncated=True,
            row_limit=500,
        )
        messy_report = self.insight_agent.analyze("Show sales", "SELECT * FROM sales", messy_res)
        self.assertEqual(messy_report.data_profile["missing_cells"], 1)
        self.assertEqual(messy_report.data_profile["duplicate_rows"], 1)
        self.assertTrue(messy_report.data_profile["truncated"])
        quality_item = next(i for i in messy_report.insights if i.insight_type == "quality")
        self.assertIn("missing/NULL", quality_item.observation)
        self.assertIn("duplicate row", quality_item.observation)
        self.assertIn("capped at 500", quality_item.observation)


if __name__ == "__main__":
    unittest.main()
