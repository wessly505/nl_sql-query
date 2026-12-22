import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from agents import (
    AIInputUnderstandingAgent,
    AgentOrchestrator,
    INTENT_AMBIGUOUS,
)
from agents.schema_agent import SchemaContext
from database.adapter import DatabaseAdapter
from model.transformer import Transformer
from tokenizer.custom_tokenizer import CustomTokenizer


class AIInputUnderstandingTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "iu_test.db"

        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    salary REAL NOT NULL,
                    city TEXT NOT NULL
                );
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL
                );
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    amount REAL NOT NULL,
                    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
                );
                INSERT INTO employees VALUES
                    (1, 'Arun', 'IT', 60000, 'Chennai'),
                    (2, 'Priya', 'HR', 45000, 'Bangalore'),
                    (6, 'Kumar', 'IT', 75000, 'Chennai');
                INSERT INTO customers VALUES (10, 'Ravi', 'Chennai'), (11, 'Anu', 'Mumbai');
                INSERT INTO orders VALUES (101, 10, 5000), (102, 10, 7000), (103, 11, 3000);
                """
            )
            conn.commit()
        finally:
            conn.close()

        self.adapter = DatabaseAdapter(backend="sqlite", sqlite_path=self.db_path)
        self.orchestrator = AgentOrchestrator()
        self.pre_cfg = {"provider": "gemini", "api_key": "dummy-key", "model": "gemini-2.5-flash"}

        root = Path(__file__).resolve().parents[1]
        ckpt = torch.load(root / "saved_model.pt", map_location="cpu", weights_only=True)
        self.tokenizer = CustomTokenizer()
        self.tokenizer.load(root / "data" / "processed" / "vocab.json")
        self.model = Transformer(vocab_size=ckpt["vocab_size"], **ckpt["config"]).to("cpu")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.device = torch.device("cpu")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_ten_diverse_and_typo_requests_across_operations_and_test_db(self):
        cases = [
            # 1. Prompt's exact UPDATE example with typo & assignment/condition separation
            {
                "raw": "chagne the deprtment to aids whose id=6",
                "llm_json": {
                    "normalized_question": "Update employees set department = 'aids' where id = 6",
                    "intent": "text_to_sql",
                    "operation": "UPDATE",
                    "tables": ["employees"],
                    "columns": ["department", "id"],
                    "assignments": {"department": "aids"},
                    "conditions": [{"column": "id", "operator": "=", "value": 6}],
                    "is_ambiguous": False,
                },
                "mode": "rules",
                "sql_contains": ["UPDATE `employees`", "SET `department` = 'aids'", "WHERE `id` = 6"],
                "exec_write": True,
                "verify_sql": "SELECT department FROM employees WHERE id = 6",
                "expected_val": "aids",
            },
            # 2. SELECT with typos (uses real local PyTorch Transformer!)
            {
                "raw": "shwo me all employess from chenai",
                "llm_json": {
                    "normalized_question": "Show employees from Chennai",
                    "intent": "text_to_sql",
                    "operation": "SELECT",
                    "tables": ["employees"],
                    "columns": ["city"],
                    "conditions": [{"column": "city", "operator": "=", "value": "Chennai"}],
                    "is_ambiguous": False,
                },
                "mode": "neural",
                "sql_contains": ["SELECT", "`employees`", "Chennai"],
            },
            # 3. Aggregation with typos (uses real local PyTorch Transformer!)
            {
                "raw": "wat is totl salry by deprtment in employess",
                "llm_json": {
                    "normalized_question": "Show total salary per department in employees",
                    "intent": "text_to_sql",
                    "operation": "SELECT",
                    "tables": ["employees"],
                    "columns": ["department", "salary"],
                    "group_by": ["department"],
                    "aggregations": ["SUM(salary)"],
                    "is_ambiguous": False,
                },
                "mode": "neural",
                "sql_contains": ["SUM(`salary`)", "GROUP BY `department`"],
            },
            # 4. Numeric filtering with typos (uses real local PyTorch Transformer!)
            {
                "raw": "findd employees whoes salry > 60000",
                "llm_json": {
                    "normalized_question": "Find employees whose salary is greater than 60000",
                    "intent": "text_to_sql",
                    "operation": "SELECT",
                    "tables": ["employees"],
                    "columns": ["salary"],
                    "conditions": [{"column": "salary", "operator": ">", "value": 60000}],
                    "is_ambiguous": False,
                },
                "mode": "neural",
                "sql_contains": ["SELECT", "`employees`", "`salary` > 60000"],
            },
            # 5. INSERT with informal phrasing + test DB execution
            {
                "raw": "add new employ id 10 name Sam dept IT salary 50000 city Pune",
                "llm_json": {
                    "normalized_question": "Insert a row into employees with id = 10, name = 'Sam', department = 'IT', salary = 50000, city = 'Pune'",
                    "intent": "text_to_sql",
                    "operation": "INSERT",
                    "tables": ["employees"],
                    "columns": ["id", "name", "department", "salary", "city"],
                    "assignments": {"id": 10, "name": "Sam", "department": "IT", "salary": 50000, "city": "Pune"},
                    "is_ambiguous": False,
                },
                "mode": "rules",
                "sql_contains": ["INSERT INTO `employees`", "'Sam'"],
                "exec_write": True,
                "verify_sql": "SELECT name FROM employees WHERE id = 10",
                "expected_val": "Sam",
            },
            # 6. DELETE with typos + test DB execution
            {
                "raw": "delet employ where id = 2",
                "llm_json": {
                    "normalized_question": "Delete from employees where id = 2",
                    "intent": "text_to_sql",
                    "operation": "DELETE",
                    "tables": ["employees"],
                    "columns": ["id"],
                    "conditions": [{"column": "id", "operator": "=", "value": 2}],
                    "is_ambiguous": False,
                },
                "mode": "rules",
                "sql_contains": ["DELETE FROM `employees`", "WHERE `id` = 2"],
                "exec_write": True,
                "verify_sql": "SELECT COUNT(*) FROM employees WHERE id = 2",
                "expected_val": 0,
            },
            # 7. JOIN across orders and customers
            {
                "raw": "showw customr name and order amnt",
                "llm_json": {
                    "normalized_question": "Show customers name and orders amount",
                    "intent": "text_to_sql",
                    "operation": "SELECT",
                    "tables": ["customers", "orders"],
                    "columns": ["name", "amount"],
                    "joins": ["orders.customer_id = customers.customer_id"],
                    "is_ambiguous": False,
                },
                "mode": "rules",
                "sql_contains": ["JOIN", "`customers`", "`orders`"],
            },
            # 8. Paraphrased ranking (uses real local PyTorch Transformer!)
            {
                "raw": "who r the top 3 highest paid workers in employees",
                "llm_json": {
                    "normalized_question": "Show top 3 employees by salary",
                    "intent": "text_to_sql",
                    "operation": "SELECT",
                    "tables": ["employees"],
                    "columns": ["salary"],
                    "order_by": ["salary DESC"],
                    "limit": 3,
                    "is_ambiguous": False,
                },
                "mode": "neural",
                "sql_contains": ["ORDER BY `salary` DESC", "LIMIT 3"],
            },
            # 9. Follow-up question using conversation history
            {
                "raw": "wat about IT deprtment?",
                "history": [{"question": "Show employees from Chennai", "sql": "SELECT * FROM `employees` WHERE `city` = 'Chennai'"}],
                "llm_json": {
                    "normalized_question": "Show employees where city = 'Chennai' and department = 'IT'",
                    "intent": "follow_up",
                    "operation": "SELECT",
                    "tables": ["employees"],
                    "columns": ["city", "department"],
                    "conditions": [
                        {"column": "city", "operator": "=", "value": "Chennai"},
                        {"column": "department", "operator": "=", "value": "IT"},
                    ],
                    "is_ambiguous": False,
                },
                "mode": "rules",
                "sql_contains": ["`employees`", "'IT'"],
            },
            # 10. Ambiguous request asks for clarification instead of guessing
            {
                "raw": "updt the salary pls",
                "llm_json": {
                    "normalized_question": "Update salary in employees",
                    "intent": "ambiguous",
                    "operation": "UPDATE",
                    "tables": ["employees"],
                    "columns": ["salary"],
                    "is_ambiguous": True,
                    "ambiguities": ["Missing target employee condition and new salary value."],
                    "missing_information": ["new salary value", "WHERE condition"],
                    "clarification_question": "Which employee should be updated and what should the new salary be?",
                },
                "mode": "neural",
                "expect_clarification": True,
            },
        ]

        for idx, case in enumerate(cases, start=1):
            with self.subTest(case=idx, raw=case["raw"]):
                with patch("agents.input_understanding_agent._call_chat_llm", return_value=json.dumps(case["llm_json"])):
                    resp = self.orchestrator.run(
                        case["raw"],
                        adapter=self.adapter,
                        model=self.model,
                        tokenizer=self.tokenizer,
                        device=self.device,
                        mode=case["mode"],
                        llm_config={},  # Main SQL generation stays offline/independent of preprocessing provider!
                        preprocess_llm_config=self.pre_cfg,
                        dialect="SQLite",
                        history=case.get("history"),
                    )
                self.assertIsNotNone(resp.input_understanding)
                self.assertTrue(resp.input_understanding["used_llm"])

                if case.get("expect_clarification"):
                    self.assertEqual(resp.intent, INTENT_AMBIGUOUS)
                    self.assertEqual(resp.answer_type, "clarification")
                    self.assertFalse(resp.execution_allowed)
                    continue

                self.assertTrue(resp.validation_passed, f"Case {idx} failed validation: {resp.text_response}")
                for snippet in case["sql_contains"]:
                    self.assertIn(snippet.lower(), resp.sql.lower())

                if case.get("exec_write"):
                    affected = self.orchestrator.execute_write(
                        resp.sql,
                        self.adapter,
                        approved=True,
                        write_enabled=True,
                        response=resp,
                    )
                    self.assertGreaterEqual(affected, 1)
                    _, rows = self.adapter.execute_query(case["verify_sql"])
                    self.assertEqual(rows[0][0], case["expected_val"])

    def test_semantic_validation_rejects_swapped_update_and_correction_repairs_it(self):
        # Simulate Transformer returning swapped/wrong UPDATE SQL while understanding captured exact SET & WHERE
        iu_payload = {
            "normalized_question": "Update employees set department = 'aids' where id = 6",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "id"],
            "assignments": {"department": "aids"},
            "conditions": [{"column": "id", "operator": "=", "value": 6}],
            "is_ambiguous": False,
        }
        with patch("agents.input_understanding_agent._call_chat_llm", return_value=json.dumps(iu_payload)), \
             patch("agents.generation_agent._generate_with_local_transformer", return_value="UPDATE `employees` SET `department` = '6' WHERE `id` = 'aids'"):
            resp = self.orchestrator.run(
                "change the department to aids whose id=6",
                adapter=self.adapter,
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
                mode="neural",
                llm_config={},
                preprocess_llm_config=self.pre_cfg,
                dialect="SQLite",
            )
        self.assertTrue(resp.validation_passed)
        self.assertEqual(resp.sql, "UPDATE `employees` SET `department` = 'aids' WHERE `id` = 6")

    def test_schema_verification_strips_hallucinated_tables_and_columns(self):
        iu = AIInputUnderstandingAgent()
        schema_ctx = SchemaContext(
            full_schema={"employees": ["id", "name", "department"]},
            relevant_schema={"employees": ["id", "name", "department"]},
        )
        fake_llm = json.dumps({
            "normalized_question": "Show employees",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["employees", "nonexistent_secret_table"],
            "columns": ["name", "fake_column"],
            "assignments": {"fake_column": "x", "department": "IT"},
            "conditions": [{"column": "fake_cond", "operator": "=", "value": 1}],
            "is_ambiguous": False,
        })
        with patch("agents.input_understanding_agent._call_chat_llm", return_value=fake_llm):
            res = iu.run("show employees", schema_ctx, llm_config=self.pre_cfg)
        self.assertEqual(res.tables, ["employees"])
        self.assertEqual(res.columns, ["name"])
        self.assertEqual(res.assignments, {"department": "IT"})
        self.assertEqual(res.conditions, [])


if __name__ == "__main__":
    unittest.main()
