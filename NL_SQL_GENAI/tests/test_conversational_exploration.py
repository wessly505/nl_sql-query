import sqlite3
import tempfile
import unittest
from pathlib import Path

from agents import (
    AgentOrchestrator,
    ConversationalExplorationAgent,
    INTENT_FOLLOW_UP,
)
from database.adapter import DatabaseAdapter
from memory import ConversationMemoryManager, ConversationStore


class ConversationalExplorationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "explore_test.db"
        self.mem_path = Path(self.tmpdir.name) / "explore_mem.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE sales_records (
                    sale_id INTEGER PRIMARY KEY,
                    sale_date TEXT NOT NULL,
                    region TEXT NOT NULL,
                    category TEXT NOT NULL,
                    sales REAL NOT NULL
                );
                INSERT INTO sales_records VALUES
                    (1, '2026-01-10', 'South', 'Electronics', 12000.0),
                    (2, '2026-02-12', 'South', 'Electronics', 15000.0),
                    (3, '2026-03-15', 'South', 'Audio', 17500.0),
                    (4, '2026-01-11', 'North', 'Electronics', 8000.0),
                    (5, '2026-02-14', 'North', 'Audio', 9500.0),
                    (6, '2026-03-18', 'West', 'Accessories', 4000.0);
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
        self.exp_agent = ConversationalExplorationAgent()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _run_and_exec(self, question, cid, last_meta=None):
        resp = self.orchestrator.run(
            question,
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
            last_result_meta=last_meta,
        )
        self.assertTrue(resp.validation_passed, f"Validation failed for '{question}': {resp.text_response}")
        exec_res = self.orchestrator.execute_read(
            resp.sql,
            self.adapter,
            approved=True,
            response=resp,
            question=question,
            memory_manager=self.memory_mgr,
        )
        top_row = {}
        if exec_res.rows and exec_res.columns:
            top_row = {
                str(col): (val if isinstance(val, (int, float)) else str(val))
                for col, val in zip(exec_res.columns, exec_res.rows[0])
                if val is not None
            }
        next_meta = {
            "sql": resp.sql,
            "row_count": len(exec_res.rows),
            "columns": list(exec_res.columns),
            "top_row": top_row,
        }
        return resp, exec_res, next_meta

    def test_multi_step_example_workflow_total_to_region_to_top_to_monthly(self):
        conv = self.memory_mgr.start_conversation("alice", self.conn_key, dialect="SQLite")
        cid = conv["conversation_id"]

        # Step 1: Broad database question
        r1, e1, meta1 = self._run_and_exec("Show total sales from sales_records", cid)
        self.assertEqual(e1.rows[0][0], 66000.0)
        self.assertTrue(r1.drill_down_suggestions)

        # Step 2: Break it down by region
        r2, e2, meta2 = self._run_and_exec("Break it down by region.", cid, last_meta=meta1)
        self.assertEqual(r2.intent, INTENT_FOLLOW_UP)
        self.assertIn("GROUP BY", r2.sql.upper())
        self.assertEqual(e2.rows[0][0], "South")
        self.assertIsNotNone(e2.visualization)
        self.assertEqual(e2.visualization["chart_type"], "bar")

        # Step 3: Show the highest-performing region
        r3, e3, meta3 = self._run_and_exec("Show the highest-performing region.", cid, last_meta=meta2)
        self.assertEqual(r3.intent, INTENT_FOLLOW_UP)
        self.assertEqual(len(e3.rows), 1)
        self.assertEqual(e3.rows[0][0], "South")

        # Step 4: Show its monthly performance
        r4, e4, meta4 = self._run_and_exec("Show its monthly performance.", cid, last_meta=meta3)
        self.assertEqual(r4.intent, INTENT_FOLLOW_UP)
        self.assertIn("South", r4.sql)
        self.assertEqual(len(e4.rows), 3)
        self.assertEqual([row[0] for row in e4.rows], ["2026-01", "2026-02", "2026-03"])
        self.assertEqual(e4.visualization["chart_type"], "line")

        # Step 5: Drill down to detailed records for that region
        r5, e5, _ = self._run_and_exec("Show its detailed records.", cid, last_meta=meta3)
        self.assertEqual(r5.intent, INTENT_FOLLOW_UP)
        self.assertNotIn("GROUP BY", r5.sql.upper())
        self.assertEqual(len(e5.rows), 3)

        # Step 6: Return to previous exploration stage
        r6, _, _ = self._run_and_exec("Go back to the previous step.", cid, last_meta=meta4)
        self.assertEqual(r6.intent, INTENT_FOLLOW_UP)
        self.assertEqual(r6.sql, r4.sql)

    def test_compare_multiple_groups_and_permission_boundaries(self):
        conv = self.memory_mgr.start_conversation("alice", self.conn_key, dialect="SQLite")
        cid = conv["conversation_id"]

        _, _, meta1 = self._run_and_exec("Show total sales from sales_records", cid)
        r_cmp, e_cmp, _ = self._run_and_exec("Compare North and South", cid, last_meta=meta1)
        self.assertEqual(r_cmp.intent, INTENT_FOLLOW_UP)
        self.assertIn("IN ('North', 'South')", r_cmp.sql)
        regions = {row[0] for row in e_cmp.rows}
        self.assertEqual(regions, {"North", "South"})

        # Cannot access unauthorized/non-existent tables
        bad_resp = self.orchestrator.run(
            "Break it down by password from secret_users",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertFalse(bad_resp.execution_allowed)
        self.assertFalse(bad_resp.validation_passed)


if __name__ == "__main__":
    unittest.main()
