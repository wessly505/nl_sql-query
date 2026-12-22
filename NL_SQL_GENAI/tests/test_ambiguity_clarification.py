import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents import (
    AgentOrchestrator,
    AmbiguityDetectionAgent,
    DatabaseSchemaAgent,
    INTENT_AMBIGUOUS,
)
from database.adapter import DatabaseAdapter
from memory import ConversationMemoryManager, ConversationStore


class AmbiguityAndClarificationTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "amb_test.db"
        self.mem_path = Path(self.tmpdir.name) / "amb_mem.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE employees (
                    employee_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    salary INTEGER NOT NULL,
                    bonus INTEGER NOT NULL,
                    city TEXT NOT NULL
                );
                INSERT INTO employees (employee_id, name, department, salary, bonus, city) VALUES
                    (1, 'Asha', 'IT', 72000, 5000, 'Chennai'),
                    (2, 'Vikram', 'HR', 48000, 2000, 'Mumbai');

                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL
                );
                INSERT INTO customers (customer_id, name, city) VALUES
                    (1, 'Ravi', 'Chennai'),
                    (2, 'Meena', 'Chennai'),
                    (3, 'Kiran', 'Mumbai');

                CREATE TABLE products (
                    product_id INTEGER PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    price REAL NOT NULL,
                    sales REAL NOT NULL
                );
                INSERT INTO products (product_id, product_name, price, sales) VALUES
                    (1, 'Laptop', 1200, 2400),
                    (2, 'Mouse', 25, 300),
                    (3, 'Monitor', 450, 900);

                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    product_id INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    order_date TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
                    FOREIGN KEY (product_id) REFERENCES products(product_id)
                );
                INSERT INTO orders (order_id, customer_id, product_id, amount, order_date) VALUES
                    (1, 1, 1, 1200, DATE('now', '-2 days')),
                    (2, 1, 3, 450, DATE('now', '-5 days')),
                    (3, 2, 1, 1300, DATE('now', '-45 days'));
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

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_highest_sales_asks_clarification_and_resumes_on_selection(self):
        # Prompt 3 exact scenario:
        # User: Show the highest sales.
        resp1 = self.orchestrator.run(
            "Show the highest sales.",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp1.intent, INTENT_AMBIGUOUS)
        self.assertEqual(resp1.answer_type, "clarification")
        self.assertEqual(resp1.status, "needs_clarification")
        self.assertFalse(resp1.execution_allowed)
        self.assertEqual(resp1.sql, "")
        self.assertIn("highest individual sale", resp1.text_response.lower())
        self.assertIn("customer with the highest total sales", resp1.text_response.lower())
        self.assertEqual(len(resp1.clarification_options), 2)
        self.assertIsNotNone(resp1.pending_clarification)

        # User: Customer with the highest total sales.
        resp2 = self.orchestrator.run(
            "Customer with the highest total sales.",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            pending_clarification=resp1.pending_clarification,
        )
        self.assertEqual(resp2.status, "ok")
        self.assertEqual(resp2.answer_type, "sql")
        self.assertTrue(resp2.validation_passed)
        self.assertIn("INNER JOIN `orders`", resp2.sql)
        self.assertIn("SUM(`orders`.`amount`)", resp2.sql)
        self.assertIn("GROUP BY `customers`.`name`", resp2.sql)
        self.assertIn("ORDER BY total_value DESC LIMIT 1", resp2.sql)

        exec_res = self.orchestrator.execute_read(
            resp2.sql, self.adapter, approved=True, response=resp2
        )
        # Ravi has 1200 + 450 = 1650 > Meena (1300)
        self.assertEqual(exec_res.rows[0][0], "Ravi")
        self.assertEqual(float(exec_res.rows[0][1]), 1650.0)

    def test_detects_multi_table_and_multi_column_ambiguity_without_guessing(self):
        # Both `employees` and `customers` have `name` and `city`
        resp_tbl = self.orchestrator.run(
            "Show names from Chennai",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_tbl.answer_type, "clarification")
        self.assertEqual(resp_tbl.status, "needs_clarification")
        self.assertIn("employees", resp_tbl.text_response)
        self.assertIn("customers", resp_tbl.text_response)

        # User picks "customers" -> resumes cleanly
        resp_tbl_res = self.orchestrator.run(
            "customers",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            pending_clarification=resp_tbl.pending_clarification,
        )
        self.assertEqual(resp_tbl_res.status, "ok")
        self.assertIn("FROM `customers`", resp_tbl_res.sql)
        self.assertIn("`city` = 'Chennai'", resp_tbl_res.sql)

        # `employees` has both `salary` and `bonus` matching "pay"
        resp_col = self.orchestrator.run(
            "Show employees ordered by pay",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_col.answer_type, "clarification")
        self.assertIn("salary", resp_col.text_response)
        self.assertIn("bonus", resp_col.text_response)

        resp_col_res = self.orchestrator.run(
            "1",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            pending_clarification=resp_col.pending_clarification,
        )
        self.assertEqual(resp_col_res.status, "ok")
        self.assertIn("ORDER BY `salary`", resp_col_res.sql)

    def test_detects_undefined_time_vague_filter_and_incomplete_conditions(self):
        # 1. Undefined time window ("recent orders")
        resp_time = self.orchestrator.run(
            "Show recent orders",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_time.answer_type, "clarification")
        self.assertIn("recent", resp_time.text_response.lower())

        resp_time_res = self.orchestrator.run(
            "Last 7 days",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            pending_clarification=resp_time.pending_clarification,
        )
        self.assertEqual(resp_time_res.status, "ok")
        self.assertIn("`order_date` >= DATE('now', '-7 days')", resp_time_res.sql)
        rows = self.orchestrator.execute_read(
            resp_time_res.sql, self.adapter, approved=True, response=resp_time_res
        ).rows
        self.assertEqual(len(rows), 2)  # Only orders 1 and 2 are within 7 days

        # 2. Vague qualitative filter ("expensive products")
        resp_vague = self.orchestrator.run(
            "Show expensive products",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_vague.answer_type, "clarification")
        self.assertIn("expensive", resp_vague.text_response.lower())

        resp_vague_res = self.orchestrator.run(
            "2",  # Above average price
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            pending_clarification=resp_vague.pending_clarification,
        )
        self.assertEqual(resp_vague_res.status, "ok")
        self.assertIn("(SELECT AVG(`price`) FROM `products`)", resp_vague_res.sql)

        # 3. Incomplete condition ("Show employees where salary >")
        resp_inc = self.orchestrator.run(
            "Show employees where salary >",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(resp_inc.answer_type, "clarification")
        resp_inc_res = self.orchestrator.run(
            "60000",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            pending_clarification=resp_inc.pending_clarification,
        )
        self.assertEqual(resp_inc_res.status, "ok")
        self.assertEqual(resp_inc_res.sql, "SELECT * FROM `employees` WHERE `salary` > 60000")

    def test_preserves_conversation_context_and_never_repeats_same_clarification(self):
        conv = self.memory_mgr.start_conversation("alice", self.conn_key, dialect="SQLite")
        cid = conv["conversation_id"]

        # Prior established turn in conversation
        turn1 = self.orchestrator.run(
            "Show employees from Chennai",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(turn1.status, "ok")

        # Ambiguous question within same conversation
        amb = self.orchestrator.run(
            "Show expensive products",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(amb.answer_type, "clarification")
        # Prior history was preserved inside pending_clarification
        self.assertTrue(amb.pending_clarification["preserved_history"])
        self.assertEqual(
            amb.pending_clarification["preserved_history"][0]["sql"],
            turn1.sql,
        )

        # Even if AmbiguityDetectionAgent is called again with the exact same asked signature,
        # it refuses to loop / re-ask the same clarification question.
        schema_ctx = DatabaseSchemaAgent().run("Show expensive products", adapter=self.adapter)
        second_check = AmbiguityDetectionAgent().analyze(
            "Show expensive products",
            schema_ctx,
            asked_signatures=amb.pending_clarification["asked_signatures"],
            adapter=self.adapter,
        )
        self.assertFalse(second_check.is_ambiguous)

    def test_clear_specific_questions_bypass_clarification_and_work_with_llm(self):
        # Clear query mentioning non-shared column `salary` + `name` resolves directly to `employees`
        clear_resp = self.orchestrator.run(
            "Find names and salary above 50000",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
        )
        self.assertEqual(clear_resp.status, "ok")
        self.assertIn("FROM `employees`", clear_resp.sql)

        # Missing entity clarification -> LLM mode resumes seamlessly
        amb_missing = self.orchestrator.run(
            "Show top 5 records",
            adapter=self.adapter,
            mode="llm",
            llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
            dialect="SQLite",
        )
        self.assertEqual(amb_missing.answer_type, "clarification")

        with patch(
            "agents.generation_agent.generate_sql_with_llm",
            return_value={
                "sql": "SELECT * FROM `orders` ORDER BY `amount` DESC LIMIT 5",
                "explanation": "Top 5 orders by amount",
                "attempts": 1,
                "provider": "ollama",
                "model": "qwen2.5-coder:7b",
            },
        ):
            resumed = self.orchestrator.run(
                "orders",
                adapter=self.adapter,
                mode="llm",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
                dialect="SQLite",
                pending_clarification=amb_missing.pending_clarification,
            )
        self.assertEqual(resumed.status, "ok")
        self.assertEqual(resumed.sql, "SELECT * FROM `orders` ORDER BY `amount` DESC LIMIT 5")


if __name__ == "__main__":
    unittest.main()
