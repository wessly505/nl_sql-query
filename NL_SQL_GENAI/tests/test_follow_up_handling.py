import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from agents import (
    AgentOrchestrator,
    INTENT_AMBIGUOUS,
    INTENT_FOLLOW_UP,
    INTENT_TEXT_TO_SQL,
    IntentDetectionAgent,
)
from database.adapter import DatabaseAdapter
from memory import ConversationMemoryManager, ConversationStore, build_connection_key
from model.transformer import Transformer
from tokenizer.custom_tokenizer import CustomTokenizer


class ContextAwareFollowUpTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "followup_test.db"
        self.mem_path = Path(self.temp_dir.name) / "memory.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    age INTEGER,
                    city TEXT
                );
                CREATE TABLE products (
                    product_id INTEGER PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    price REAL
                );
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    product_id INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    order_date TEXT NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
                    FOREIGN KEY (product_id) REFERENCES products(product_id)
                );
                CREATE TABLE employees (
                    employee_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    department TEXT,
                    salary REAL,
                    city TEXT
                );
                INSERT INTO customers VALUES
                    (1, 'Ravi', 28, 'Chennai'),
                    (2, 'Anu', 34, 'Bangalore'),
                    (3, 'Karthik', 24, 'Chennai'),
                    (4, 'Meena', 40, 'Mumbai'),
                    (5, 'Suresh', 31, 'Chennai'),
                    (6, 'Divya', 29, 'Mumbai');
                INSERT INTO products VALUES
                    (1, 'Laptop', 65000),
                    (2, 'Phone', 32000);
                INSERT INTO orders VALUES
                    (101, 1, 1, 65000, '2026-11-10'),
                    (102, 1, 2, 32000, '2026-11-15'),
                    (103, 3, 2, 32000, '2026-11-18'),
                    (104, 2, 1, 65000, '2026-10-05'),
                    (105, 4, 1, 65000, '2026-11-20'),
                    (106, 5, 2, 32000, '2026-11-22');
                INSERT INTO employees VALUES
                    (1, 'Arun', 'IT', 60000, 'Chennai'),
                    (2, 'Priya', 'HR', 45000, 'Bangalore');
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.conn_key = build_connection_key(self.adapter)
        self.memory_mgr = ConversationMemoryManager(store=ConversationStore(db_path=self.mem_path))
        self.orchestrator = AgentOrchestrator()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_distinguishes_new_independent_question_from_follow_up(self):
        intent_agent = IntentDetectionAgent()
        history = [
            {
                "question": "Show customers from Chennai",
                "sql": "SELECT * FROM `customers` WHERE `city` = 'Chennai'",
            }
        ]
        schema = self.adapter.get_schema()

        self.assertEqual(
            intent_agent.run("Show only the top 5", schema=schema, history=history).intent,
            INTENT_FOLLOW_UP,
        )
        self.assertEqual(
            intent_agent.run("What about Chennai?", schema=schema, history=history).intent,
            INTENT_FOLLOW_UP,
        )
        self.assertEqual(
            intent_agent.run("Show all products", schema=schema, history=history).intent,
            INTENT_TEXT_TO_SQL,
        )
        self.assertEqual(
            intent_agent.run(
                "Change Viswa's department to aids",
                schema=schema,
                history=history,
            ).intent,
            INTENT_TEXT_TO_SQL,
        )

        response = self.orchestrator.run(
            "Change Viswa's department to aids",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            history=history,
            enable_input_understanding=False,
        )
        self.assertEqual(response.intent, INTENT_TEXT_TO_SQL)
        self.assertNotIn("department = 'sales'", response.text_response)

    def test_top_10_to_top_5_to_chennai_consecutive_workflow_with_execution(self):
        conv = self.memory_mgr.start_conversation("alice", self.conn_key, dialect="SQLite")
        cid = conv["conversation_id"]

        # Turn 1: Base ranking query across customers & orders
        history = [
            {
                "question": "Show the top 10 customers by total orders.",
                "sql": (
                    "SELECT `customers`.`name`, COUNT(*) AS total_orders "
                    "FROM `customers` INNER JOIN `orders` "
                    "ON `customers`.`customer_id` = `orders`.`customer_id` "
                    "GROUP BY `customers`.`name` ORDER BY total_orders DESC LIMIT 10"
                ),
            }
        ]
        self.memory_mgr.record_turn(
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
            question=history[0]["question"],
            intent="text_to_sql",
            answer_type="sql",
            sql_query=history[0]["sql"],
            execution_status="executed",
        )

        # Turn 2: "Show only the top 5." -> preserves JOIN, GROUP BY, ORDER BY, updates LIMIT 5
        resp2 = self.orchestrator.run(
            "Show only the top 5.",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(resp2.intent, INTENT_FOLLOW_UP)
        self.assertEqual(resp2.status, "ok")
        self.assertIn("INNER JOIN `orders`", resp2.sql)
        self.assertIn("GROUP BY `customers`.`name`", resp2.sql)
        self.assertIn("ORDER BY total_orders DESC", resp2.sql)
        self.assertTrue(resp2.sql.endswith("LIMIT 5"))
        res2 = self.orchestrator.execute_read(resp2.sql, self.adapter, approved=True, response=resp2)
        self.assertGreaterEqual(len(res2.rows), 1)

        # Turn 3: "What about Chennai?" -> preserves top-5 ranking & JOIN, applies city = 'Chennai'
        resp3 = self.orchestrator.run(
            "What about Chennai?",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            memory_manager=self.memory_mgr,
            conversation_id=cid,
            user_id="alice",
            connection_key=self.conn_key,
        )
        self.assertEqual(resp3.intent, INTENT_FOLLOW_UP)
        self.assertEqual(resp3.status, "ok")
        self.assertIn("INNER JOIN `orders`", resp3.sql)
        self.assertIn("`customers`.`city` = 'Chennai'", resp3.sql)
        self.assertIn("ORDER BY total_orders DESC", resp3.sql)
        self.assertTrue(resp3.sql.endswith("LIMIT 5"))

        res3 = self.orchestrator.execute_read(resp3.sql, self.adapter, approved=True, response=resp3)
        returned_names = {row[0] for row in res3.rows}
        self.assertEqual(returned_names, {"Ravi", "Karthik", "Suresh"})

    def test_preserves_unrelated_conditions_when_modifying_one_condition(self):
        history = [
            {
                "question": "Show customers from Mumbai with age > 25 ordered by age desc",
                "sql": "SELECT * FROM `customers` WHERE `city` = 'Mumbai' AND `age` > 25 ORDER BY `age` DESC",
            }
        ]
        resp = self.orchestrator.run(
            "Show the same for Chennai",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            history=history,
        )
        self.assertEqual(resp.intent, INTENT_FOLLOW_UP)
        self.assertEqual(resp.status, "ok")
        self.assertIn("`city` = 'Chennai'", resp.sql)
        self.assertIn("`age` > 25", resp.sql)
        self.assertNotIn("'Mumbai'", resp.sql)
        self.assertIn("ORDER BY `age` DESC", resp.sql)

    def test_previous_select_followed_by_earning_filter_preserves_context(self):
        history = [
            {
                "question": "Show employees from Chennai",
                "sql": "SELECT * FROM `employees` WHERE `city` = 'Chennai'",
            }
        ]
        resp = self.orchestrator.run(
            "Show only those earning above 50000.",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            history=history,
        )

        self.assertEqual(resp.intent, INTENT_FOLLOW_UP)
        self.assertEqual(resp.status, "ok")
        self.assertIn("`city` = 'Chennai'", resp.sql)
        self.assertIn("`salary` > 50000", resp.sql)

    def test_previous_select_followed_by_new_update_drops_old_filter(self):
        history = [
            {
                "question": "Show employees from Chennai",
                "sql": "SELECT * FROM `employees` WHERE `city` = 'Chennai'",
            }
        ]
        understanding = {
            "normalized_question": (
                "Update employees set department = 'sales' "
                "where employee_id = 6"
            ),
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "employee_id"],
            "assignments": {"department": "sales"},
            "conditions": [
                {"column": "employee_id", "operator": "=", "value": 6}
            ],
            "is_ambiguous": False,
        }

        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=json.dumps(understanding),
        ):
            resp = self.orchestrator.run(
                "Change department to sales for employee id 6.",
                adapter=self.adapter,
                mode="rules",
                llm_config={},
                preprocess_llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
                dialect="SQLite",
                history=history,
            )

        self.assertEqual(resp.intent, INTENT_TEXT_TO_SQL)
        self.assertEqual(resp.status, "ok")
        self.assertEqual(
            resp.sql,
            "UPDATE `employees` SET `department` = 'sales' "
            "WHERE `employee_id` = 6",
        )
        self.assertNotIn("Chennai", resp.sql)

    def test_anaphoric_relationship_follow_up_their_total_orders(self):
        history = [
            {
                "question": "Show customers from Chennai",
                "sql": "SELECT * FROM `customers` WHERE `city` = 'Chennai'",
            }
        ]
        resp = self.orchestrator.run(
            "Show their total orders",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            history=history,
        )
        self.assertEqual(resp.intent, INTENT_FOLLOW_UP)
        self.assertEqual(resp.status, "ok")
        self.assertIn("INNER JOIN `orders`", resp.sql)
        self.assertIn("`customers`.`city` = 'Chennai'", resp.sql)
        self.assertIn("GROUP BY", resp.sql)
        res = self.orchestrator.execute_read(resp.sql, self.adapter, approved=True, response=resp)
        self.assertEqual({r[0] for r in res.rows}, {"Ravi", "Karthik", "Suresh"})

    def test_time_period_follow_up_applies_filter_or_requests_clarification(self):
        # 1. Table with order_date -> applies last month date filter
        history_orders = [
            {"question": "Show all orders", "sql": "SELECT * FROM `orders` ORDER BY `amount` DESC"}
        ]
        resp_orders = self.orchestrator.run(
            "What about last month?",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            history=history_orders,
        )
        self.assertEqual(resp_orders.status, "ok")
        self.assertIn("`order_date` >=", resp_orders.sql)
        self.assertIn("ORDER BY `amount` DESC", resp_orders.sql)

        # 2. Table without any date/time column -> asks clarification instead of guessing
        history_emp = [
            {"question": "Show all employees", "sql": "SELECT * FROM `employees`"}
        ]
        resp_emp = self.orchestrator.run(
            "What about last month?",
            adapter=self.adapter,
            mode="rules",
            llm_config={},
            dialect="SQLite",
            history=history_emp,
        )
        self.assertEqual(resp_emp.answer_type, "clarification")
        self.assertEqual(resp_emp.status, "needs_clarification")
        self.assertIn("date/time column", resp_emp.text_response)

    def test_insufficient_context_without_history_asks_clarification(self):
        for prompt in ("Show only the top 5", "What about Chennai?"):
            with self.subTest(prompt=prompt):
                resp = self.orchestrator.run(
                    prompt,
                    adapter=self.adapter,
                    mode="auto",
                    llm_config={},
                    dialect="SQLite",
                    history=[],
                )
                self.assertEqual(resp.intent, INTENT_AMBIGUOUS)
                self.assertEqual(resp.answer_type, "clarification")
                self.assertEqual(resp.sql, "")
                self.assertFalse(resp.execution_allowed)

    def test_follow_up_works_with_transformer_and_ollama_llm_modes(self):
        history = [
            {
                "question": "Show customers from Mumbai",
                "sql": "SELECT * FROM `customers` WHERE `city` = 'Mumbai'",
            }
        ]
        # 1. Local Transformer mode (loads saved_model.pt if present or uses minimal Transformer)
        root = Path(__file__).resolve().parents[1]
        model_path = root / "saved_model.pt"
        vocab_path = root / "data" / "processed" / "vocab.json"
        if model_path.exists() and vocab_path.exists():
            tok = CustomTokenizer()
            tok.load(vocab_path)
            ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
            model = Transformer(vocab_size=ckpt["vocab_size"], **ckpt["config"])
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            neural_resp = self.orchestrator.run(
                "Show only the top 2 by age",
                adapter=self.adapter,
                model=model,
                tokenizer=tok,
                device="cpu",
                mode="neural",
                llm_config={},
                dialect="SQLite",
                history=history,
            )
            self.assertEqual(neural_resp.status, "ok")
            self.assertIn("FROM `customers`", neural_resp.sql)

        # 2. Ollama / External LLM mode receives active follow-up context + history
        captured = []

        def fake_llm(system_prompt, user_prompt, llm_config):
            captured.append(user_prompt)
            return '{"sql": "SELECT * FROM `customers` WHERE `city` = \'Chennai\'", "explanation": "Filtered to Chennai"}'

        with patch("model.llm_engine._call_chat_llm", side_effect=fake_llm):
            llm_resp = self.orchestrator.run(
                "What about Chennai?",
                adapter=self.adapter,
                mode="llm",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
                dialect="SQLite",
                history=history,
            )
        self.assertEqual(llm_resp.status, "ok")
        self.assertEqual(llm_resp.sql, "SELECT * FROM `customers` WHERE `city` = 'Chennai'")
        self.assertTrue(captured)
        self.assertIn("Active Follow-Up Context:", captured[0])
        self.assertIn("Previous SQL: SELECT * FROM `customers` WHERE `city` = 'Mumbai'", captured[0])


if __name__ == "__main__":
    unittest.main()
