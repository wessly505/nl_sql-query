import time
import unittest
from unittest.mock import MagicMock, patch

from agents import (
    AgentConfig,
    AgentOrchestrator,
    DatabaseSchemaAgent,
    INTENT_AMBIGUOUS,
    INTENT_FOLLOW_UP,
    INTENT_GENERAL_QUESTION,
    INTENT_SQL_EXPLANATION,
    INTENT_TEXT_TO_SQL,
    INTENT_UNSUPPORTED,
    IntentDetectionAgent,
    SQLValidationAgent,
)
from agents.base import sanitize_log_message


SCHEMA = {
    "employees": ["employee_id", "name", "age", "department", "salary", "city"],
    "customers": ["customer_id", "name", "age", "city"],
    "orders": ["order_id", "customer_id", "product_id", "quantity", "amount"],
    "products": ["product_id", "product_name", "category", "price", "sales"],
}


class IntentDetectionTests(unittest.TestCase):
    def setUp(self):
        self.agent = IntentDetectionAgent()

    def test_classifies_all_intent_categories(self):
        cases = [
            ("Show all employees earning over 50000", None, INTENT_TEXT_TO_SQL),
            ("Sort those by salary descending", [{"question": "Show employees", "sql": "SELECT * FROM `employees`"}], INTENT_FOLLOW_UP),
            ("Explain that SQL query", [{"question": "Show employees", "sql": "SELECT * FROM `employees`"}], INTENT_SQL_EXPLANATION),
            ("What is normalization in DBMS?", None, INTENT_GENERAL_QUESTION),
            ("Hello, how are you?", None, INTENT_GENERAL_QUESTION),
            ("Show it", None, INTENT_AMBIGUOUS),
            ("GRANT ALL PRIVILEGES ON employees TO user1", None, INTENT_UNSUPPORTED),
        ]
        for prompt, history, expected in cases:
            with self.subTest(prompt=prompt):
                res = self.agent.run(prompt, schema=SCHEMA, history=history)
                self.assertEqual(res.intent, expected)


class OrchestratorRoutingAndSafetyTests(unittest.TestCase):
    def test_general_question_never_generates_or_executes_sql(self):
        mock_adapter = MagicMock()
        mock_adapter.get_schema.return_value = SCHEMA
        mock_adapter.get_foreign_keys.return_value = []
        mock_adapter.format_rich_schema.return_value = ""

        orch = AgentOrchestrator()
        with patch("agents.generation_agent._call_chat_llm", return_value="Normalization reduces data redundancy.") as mock_llm:
            resp = orch.run(
                "What is normalization in databases?",
                schema=SCHEMA,
                adapter=mock_adapter,
                mode="auto",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
            )

        self.assertEqual(resp.intent, INTENT_GENERAL_QUESTION)
        self.assertEqual(resp.answer_type, "text")
        self.assertEqual(resp.sql, "")
        self.assertFalse(resp.execution_allowed)
        self.assertIn("Normalization", resp.text_response)
        mock_llm.assert_called_once()
        mock_adapter.execute_query.assert_not_called()
        mock_adapter.execute_generated_write.assert_not_called()

    def test_neural_mode_explains_rather_than_silently_switching_on_general_question(self):
        orch = AgentOrchestrator()
        with patch("agents.generation_agent._call_chat_llm") as mock_llm:
            resp = orch.run(
                "What is the capital of France?",
                schema=SCHEMA,
                mode="neural",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
            )
        self.assertEqual(resp.answer_type, "error")
        self.assertEqual(resp.status, "rejected")
        self.assertIn("Local Transformer mode", resp.text_response)
        mock_llm.assert_not_called()

    def test_ambiguous_and_unsupported_prompts_request_clarification_or_reject(self):
        orch = AgentOrchestrator()
        amb = orch.run("show it", schema=SCHEMA, mode="auto", llm_config={})
        self.assertEqual(amb.intent, INTENT_AMBIGUOUS)
        self.assertEqual(amb.answer_type, "clarification")
        self.assertFalse(amb.execution_allowed)

        unsup = orch.run("TRUNCATE TABLE employees", schema=SCHEMA, mode="auto", llm_config={})
        self.assertEqual(unsup.intent, INTENT_UNSUPPORTED)
        self.assertEqual(unsup.answer_type, "error")
        self.assertEqual(unsup.status, "rejected")
        self.assertFalse(unsup.execution_allowed)

    def test_auto_mode_uses_transformer_first_and_falls_back_to_ollama(self):
        mock_model = object()
        mock_tok = object()
        orch = AgentOrchestrator()

        # Case 1: Transformer succeeds -> Ollama is NOT called
        with patch("agents.generation_agent._generate_with_local_transformer", return_value="SELECT * FROM `employees`") as mock_tr, \
             patch("agents.generation_agent.generate_sql_with_llm") as mock_llm:
            resp = orch.run(
                "Show all employees",
                schema=SCHEMA,
                model=mock_model,
                tokenizer=mock_tok,
                device="cpu",
                mode="auto",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
            )
        self.assertEqual(resp.answer_type, "sql")
        self.assertIn("Transformer", resp.engine)
        mock_tr.assert_called_once()
        mock_llm.assert_not_called()

        # Case 2: Transformer raises -> Automatic mode falls back to Ollama
        with patch("agents.generation_agent._generate_with_local_transformer", side_effect=ValueError("Too complex")), \
             patch("agents.generation_agent.generate_sql_with_llm", return_value={"sql": "SELECT * FROM `employees` WHERE `salary` > (SELECT AVG(`salary`) FROM `employees`)", "explanation": "Above avg", "attempts": 1, "provider": "ollama", "model": "qwen2.5-coder:7b"}) as mock_llm:
            resp2 = orch.run(
                "List employees earning above the average salary",
                schema=SCHEMA,
                model=mock_model,
                tokenizer=mock_tok,
                device="cpu",
                mode="auto",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
            )
        self.assertEqual(resp2.answer_type, "sql")
        self.assertIn("LLM Fallback", resp2.engine)
        mock_llm.assert_called_once()

    def test_follow_up_preserves_prior_table_and_filter_context(self):
        history = [
            {"question": "Show employees from Chennai", "sql": "SELECT * FROM `employees` WHERE `city` = 'Chennai'"}
        ]
        orch = AgentOrchestrator()
        resp = orch.run(
            "sort those by salary descending",
            schema=SCHEMA,
            mode="rules",
            history=history,
            llm_config={},
        )
        self.assertEqual(resp.intent, INTENT_FOLLOW_UP)
        self.assertEqual(resp.answer_type, "sql")
        self.assertIn("FROM `employees`", resp.sql)
        self.assertIn("`city` = 'Chennai'", resp.sql)
        self.assertIn("ORDER BY `salary` DESC", resp.sql)

    def test_sql_explanation_intent_explains_query_and_results(self):
        history = [
            {"question": "Count employees per department", "sql": "SELECT `department`, COUNT(*) FROM `employees` GROUP BY `department`"}
        ]
        orch = AgentOrchestrator()
        resp = orch.run(
            "Explain the last SQL query and results",
            schema=SCHEMA,
            mode="rules",
            history=history,
            last_result_meta={"row_count": 4, "columns": ["department", "COUNT(*)"]},
            llm_config={},
        )
        self.assertEqual(resp.intent, INTENT_SQL_EXPLANATION)
        self.assertEqual(resp.answer_type, "text")
        self.assertIn("employees", resp.text_response)
        self.assertIn("4 row(s)", resp.text_response)
        self.assertFalse(resp.execution_allowed)

    def test_validation_and_correction_agent_revalidates_and_blocks_unsafe_sql(self):
        orch = AgentOrchestrator()
        # LLM initially produces invalid column, CorrectionAgent repairs it, ValidationAgent revalidates
        with patch(
            "agents.generation_agent.generate_sql_with_llm",
            return_value={"sql": "SELECT * FROM `employees` WHERE `nonexistent` > 10", "explanation": "bad", "attempts": 1, "provider": "ollama", "model": "qwen2.5-coder:7b"},
        ), patch(
            "agents.correction_agent._call_chat_llm",
            return_value='{"sql": "SELECT * FROM `employees` WHERE `salary` > 50000", "explanation": "fixed"}',
        ):
            resp = orch.run(
                "Show employees with salary over 50000",
                schema=SCHEMA,
                mode="llm",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
                config=AgentConfig(max_correction_attempts=2),
            )
        self.assertEqual(resp.status, "ok")
        self.assertTrue(resp.validation_passed)
        self.assertEqual(resp.sql, "SELECT * FROM `employees` WHERE `salary` > 50000")
        self.assertEqual(resp.attempts, 2)

        # Unsafe unscoped DELETE must never pass validation even after correction attempts
        with patch(
            "agents.generation_agent.generate_sql_with_llm",
            return_value={"sql": "DELETE FROM `employees`", "explanation": "unsafe", "attempts": 1, "provider": "ollama", "model": "qwen2.5-coder:7b"},
        ), patch(
            "agents.correction_agent._call_chat_llm",
            return_value='{"sql": "DELETE FROM `employees`", "explanation": "still unsafe"}',
        ):
            unsafe_resp = orch.run(
                "Delete from employees",
                schema=SCHEMA,
                mode="llm",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
                config=AgentConfig(max_correction_attempts=2),
            )
        self.assertEqual(unsafe_resp.status, "rejected")
        self.assertFalse(unsafe_resp.validation_passed)
        self.assertFalse(unsafe_resp.execution_allowed)

    def test_agent_timeout_handling(self):
        slow_intent = IntentDetectionAgent()

        def slow_run(*args, **kwargs):
            time.sleep(0.25)
            return IntentDetectionAgent().run(*args, **kwargs)

        slow_intent.run = slow_run
        orch = AgentOrchestrator(intent_agent=slow_intent)
        resp = orch.run(
            "Show all employees",
            schema=SCHEMA,
            config=AgentConfig(timeout_seconds=0.05),
        )
        self.assertEqual(resp.answer_type, "error")
        self.assertIn("timed out", resp.text_response.lower())

    def test_orchestrator_never_auto_executes_sql_and_sanitizes_logs(self):
        mock_adapter = MagicMock()
        mock_adapter.get_schema.return_value = SCHEMA
        mock_adapter.get_foreign_keys.return_value = []
        mock_adapter.format_rich_schema.return_value = ""
        mock_adapter.validate_select_sql.return_value = None

        orch = AgentOrchestrator()
        resp = orch.run(
            "Update employees set city = 'Chennai' where employee_id = 101",
            schema=SCHEMA,
            adapter=mock_adapter,
            mode="rules",
            llm_config={},
        )
        self.assertEqual(resp.answer_type, "sql")
        self.assertTrue(resp.requires_confirmation)
        self.assertFalse(resp.execution_allowed)
        mock_adapter.execute_query.assert_not_called()
        mock_adapter.execute_generated_write.assert_not_called()

        scrubbed = sanitize_log_message("api_key=AIzaSyDummySecretKey1234567890 password=mysecret")
        self.assertNotIn("AIzaSyDummySecretKey", scrubbed)
        self.assertNotIn("mysecret", scrubbed)

    def test_schema_agent_filters_relevant_tables_and_fks(self):
        agent = DatabaseSchemaAgent()
        fks = [{"from_table": "orders", "from_column": "customer_id", "to_table": "customers", "to_column": "customer_id"}]
        ctx = agent.run("Show orders amount", schema=SCHEMA, foreign_keys=fks)
        self.assertIn("orders", ctx.relevant_schema)
        self.assertIn("customers", ctx.relevant_schema)
        self.assertNotIn("employees", ctx.relevant_schema)

    def test_equivalent_phrasings_produce_valid_sql(self):
        orch = AgentOrchestrator()
        phrasings = [
            "Show employees with salary greater than 50000",
            "Find employees whose salary is above 50000",
            "List employees where salary > 50000",
        ]
        for q in phrasings:
            with self.subTest(question=q):
                resp = orch.run(q, schema=SCHEMA, mode="rules", llm_config={})
                self.assertEqual(resp.sql, "SELECT * FROM `employees` WHERE `salary` > 50000")

    def test_validation_agent_rejects_unknown_table_and_column(self):
        val = SQLValidationAgent()
        res_bad_tbl = val.run("SELECT * FROM `nonexistent`", SCHEMA)
        self.assertFalse(res_bad_tbl.is_valid)

        res_bad_col = val.run("SELECT `orders`.`bogus` FROM `orders`", SCHEMA)
        self.assertFalse(res_bad_col.is_valid)


if __name__ == "__main__":
    unittest.main()
