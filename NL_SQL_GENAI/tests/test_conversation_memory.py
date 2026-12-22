import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import AgentOrchestrator
from database.adapter import DatabaseAdapter
from memory import (
    ConversationMemoryManager,
    ConversationStore,
    MemoryConfig,
    build_connection_key,
    resolve_user_id,
)


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.memory_db_path = Path(self.temp_dir.name) / "memory.db"
        self.app_db_path = Path(self.temp_dir.name) / "app.db"

        conn = sqlite3.connect(self.app_db_path)
        try:
            conn.execute(
                "CREATE TABLE employees (employee_id INTEGER PRIMARY KEY, name TEXT, department TEXT, salary REAL, city TEXT)"
            )
            conn.executemany(
                "INSERT INTO employees VALUES (?, ?, ?, ?, ?)",
                [
                    (101, "Arun", "IT", 60000, "Chennai"),
                    (102, "Priya", "HR", 45000, "Bangalore"),
                    (103, "Kumar", "IT", 75000, "Chennai"),
                ],
            )
            conn.execute(
                "CREATE TABLE products (product_id INTEGER PRIMARY KEY, product_name TEXT, sales REAL)"
            )
            conn.execute("INSERT INTO products VALUES (1, 'Laptop', 12000)")
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.app_db_path)
        self.conn_key = build_connection_key(self.adapter)
        self.store = ConversationStore(db_path=self.memory_db_path)
        self.manager = ConversationMemoryManager(store=self.store)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_conversation_crud_and_compact_metadata_only(self):
        conv1 = self.manager.start_conversation("alice", self.conn_key, dialect="SQLite")
        conv2 = self.manager.start_conversation("alice", self.conn_key, dialect="SQLite")
        self.assertNotEqual(conv1["conversation_id"], conv2["conversation_id"])

        cid, tid = self.manager.record_turn(
            conversation_id=conv1["conversation_id"],
            user_id="alice",
            connection_key=self.conn_key,
            question="Show employees from Chennai",
            intent="text_to_sql",
            answer_type="sql",
            assistant_response="Selects employees in Chennai.",
            sql_query="SELECT * FROM `employees` WHERE `city` = 'Chennai'",
            engine="Deterministic Schema Rules",
            execution_status="generated",
            result_metadata={
                "row_count": 2,
                "columns": ["employee_id", "name"],
                "raw_rows_should_be_dropped": [("huge", "payload")] * 100,
            },
        )
        self.assertEqual(cid, conv1["conversation_id"])
        self.assertIsNotNone(tid)

        # Auto-titled from first question, and raw rows were stripped from stored metadata
        loaded = self.manager.get_conversation(cid, "alice", self.conn_key)
        self.assertEqual(loaded["title"], "Show employees from Chennai")
        turns = self.manager.get_conversation_turns(cid, "alice", self.conn_key)
        self.assertEqual(len(turns), 1)
        self.assertNotIn("raw_rows_should_be_dropped", turns[0]["result_metadata"])
        self.assertEqual(turns[0]["result_metadata"]["row_count"], 2)

        # Rename and delete
        self.assertTrue(
            self.manager.rename_conversation(cid, "Chennai Staff Analysis", "alice", self.conn_key)
        )
        self.assertEqual(
            self.manager.get_conversation(cid, "alice", self.conn_key)["title"],
            "Chennai Staff Analysis",
        )
        self.assertTrue(self.manager.delete_conversation(conv2["conversation_id"], "alice", self.conn_key))
        self.assertIsNone(self.manager.get_conversation(conv2["conversation_id"], "alice", self.conn_key))

    def test_persistence_across_restart_and_follow_up_resumption(self):
        # Session 1: Run query, approve execution, then discard in-memory objects (simulating restart)
        orch1 = AgentOrchestrator()
        conv = self.manager.start_conversation("alice", self.conn_key, dialect="SQLite")
        resp1 = orch1.run(
            "Show employees from Chennai",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.manager,
            conversation_id=conv["conversation_id"],
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(resp1.answer_type, "sql")
        self.assertIsNotNone(resp1.turn_id)

        exec_res = orch1.execute_read(
            resp1.sql,
            self.adapter,
            approved=True,
            response=resp1,
            question="Show employees from Chennai",
            memory_manager=self.manager,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(len(exec_res.rows), 2)

        # Simulate full application restart with fresh store, manager, and orchestrator
        restarted_store = ConversationStore(db_path=self.memory_db_path)
        restarted_manager = ConversationMemoryManager(store=restarted_store)
        restarted_orch = AgentOrchestrator()

        # Resume conversation and ask a context-dependent follow-up WITHOUT passing in-memory history
        resp2 = restarted_orch.run(
            "sort those by salary descending",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=restarted_manager,
            conversation_id=conv["conversation_id"],
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(resp2.intent, "follow_up")
        self.assertIn("FROM `employees`", resp2.sql)
        self.assertIn("`city` = 'Chennai'", resp2.sql)
        self.assertIn("ORDER BY `salary` DESC", resp2.sql)
        self.assertEqual(resp2.memory_hits["short_term"], 1)

        # Follow-up explanation should use persisted result metadata from Session 1
        resp3 = restarted_orch.run(
            "explain the last query and results",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=restarted_manager,
            conversation_id=conv["conversation_id"],
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(resp3.intent, "sql_explanation")
        self.assertEqual(resp3.answer_type, "text")
        self.assertIn("employees", resp3.text_response)

    def test_strict_isolation_between_users_and_database_connections(self):
        other_conn_key = "mysql:127.0.0.1:3306/other_db:alice"

        conv_alice = self.manager.start_conversation("alice", self.conn_key, title="Alice Employees")
        self.manager.record_turn(
            conversation_id=conv_alice["conversation_id"],
            user_id="alice",
            connection_key=self.conn_key,
            question="Show employees salary above 50000",
            intent="text_to_sql",
            answer_type="sql",
            sql_query="SELECT * FROM `employees` WHERE `salary` > 50000",
            execution_status="executed",
            result_summary="Returned 2 high-salary employees.",
        )

        # Different user cannot list, read, rename, delete, or retrieve Alice's memory
        self.assertEqual(self.manager.list_conversations("bob", self.conn_key), [])
        self.assertIsNone(self.manager.get_conversation(conv_alice["conversation_id"], "bob", self.conn_key))
        self.assertFalse(self.manager.delete_conversation(conv_alice["conversation_id"], "bob", self.conn_key))

        bob_ctx = self.manager.build_memory_context(
            "Show employees salary",
            conversation_id=None,
            user_id="bob",
            connection_key=self.conn_key,
            schema=self.adapter.get_schema(),
        )
        self.assertEqual(bob_ctx.long_term_turns, [])

        # Same user on a different DB connection cannot retrieve memory from the first DB connection
        other_db_ctx = self.manager.build_memory_context(
            "Show employees salary",
            conversation_id=None,
            user_id="alice",
            connection_key=other_conn_key,
            schema=self.adapter.get_schema(),
        )
        self.assertEqual(self.manager.list_conversations("alice", other_conn_key), [])
        self.assertEqual(other_db_ctx.long_term_turns, [])

    def test_long_term_memory_retrieval_and_llm_prompt_injection(self):
        # Previous session about employees salary
        past_conv = self.manager.start_conversation("alice", self.conn_key, title="Past Salary Review")
        self.manager.record_turn(
            conversation_id=past_conv["conversation_id"],
            user_id="alice",
            connection_key=self.conn_key,
            question="Find IT employees with salary over 60000",
            intent="text_to_sql",
            answer_type="sql",
            sql_query="SELECT * FROM `employees` WHERE `department` = 'IT' AND `salary` > 60000",
            execution_status="executed",
            result_summary="Found 1 senior IT employee (Kumar).",
        )
        # Unrelated failed turn should NOT be retrieved
        self.manager.record_turn(
            conversation_id=past_conv["conversation_id"],
            user_id="alice",
            connection_key=self.conn_key,
            question="Show bogus table",
            intent="text_to_sql",
            answer_type="error",
            sql_query="SELECT * FROM `bogus`",
            execution_status="rejected",
        )

        # New session asking a related question should retrieve the past IT salary turn
        new_conv = self.manager.start_conversation("alice", self.conn_key)
        captured_prompts = []

        def fake_llm(system_prompt, user_prompt, llm_config):
            captured_prompts.append(user_prompt)
            return '{"sql": "SELECT AVG(`salary`) FROM `employees` WHERE `department` = \'IT\'", "explanation": "Avg IT salary"}'

        orch = AgentOrchestrator()
        with patch("agents.generation_agent.generate_sql_with_llm", wraps=__import__("model.llm_engine", fromlist=["generate_sql_with_llm"]).generate_sql_with_llm), \
             patch("model.llm_engine._call_chat_llm", side_effect=fake_llm):
            resp = orch.run(
                "What is the average salary in the IT department?",
                adapter=self.adapter,
                mode="llm",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
                dialect="SQLite",
                memory_manager=self.manager,
                conversation_id=new_conv["conversation_id"],
                user_id="alice",
                connection_key=self.conn_key,
            )

        self.assertEqual(resp.status, "ok")
        self.assertEqual(resp.memory_hits["long_term"], 1)
        self.assertTrue(captured_prompts)
        self.assertIn("Relevant Past Session Memory:", captured_prompts[0])
        self.assertIn("Find IT employees with salary over 60000", captured_prompts[0])
        self.assertNotIn("Show bogus table", captured_prompts[0])

    def test_compaction_and_pruning_remove_outdated_or_failed_context(self):
        cfg = MemoryConfig(short_term_limit=3, long_term_limit=2, max_active_turns=4, max_age_days=30)
        mgr = ConversationMemoryManager(store=self.store, config=cfg)
        conv = mgr.start_conversation("alice", self.conn_key)
        cid = conv["conversation_id"]

        for idx in range(7):
            status = "failed" if idx == 0 else "executed"
            mgr.record_turn(
                conversation_id=cid,
                user_id="alice",
                connection_key=self.conn_key,
                question=f"Show employees step {idx}",
                intent="text_to_sql",
                answer_type="sql",
                sql_query=f"SELECT * FROM `employees` LIMIT {idx + 1}",
                execution_status=status,
            )

        # Compaction keeps only max_active_turns=4 active turns and folds earlier valid turns into summary
        active_turns = mgr.get_conversation_turns(cid, "alice", self.conn_key)
        self.assertEqual(len(active_turns), 4)
        conv_after = mgr.get_conversation(cid, "alice", self.conn_key)
        self.assertIn("Show employees step 1", conv_after["summary"])
        self.assertNotIn("Show employees step 0", conv_after["summary"])

        # Pruning removes archived / stale failed turns
        removed = mgr.prune_outdated_context("alice", self.conn_key, max_age_days=30, keep_recent_turns=4)
        self.assertGreaterEqual(removed, 3)

    def test_user_id_and_connection_key_helpers(self):
        self.assertEqual(resolve_user_id("custom_user"), "custom_user")
        self.assertTrue(build_connection_key(self.adapter).startswith("sqlite:"))
        with patch.dict("os.environ", {"MYSQL_HOST": "localhost", "MYSQL_PORT": "3306", "MYSQL_DATABASE": "sales_db", "MYSQL_USER": "analyst"}):
            key = build_connection_key(backend="mysql")
            self.assertEqual(key, "mysql:localhost:3306/sales_db:analyst")


if __name__ == "__main__":
    unittest.main()
