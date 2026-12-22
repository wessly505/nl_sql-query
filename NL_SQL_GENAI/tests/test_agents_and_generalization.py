import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agents import (
    AgentConfig,
    AgentContext,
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
from agents.context_agent import ConversationContextManager
from agents.generation_agent import _build_transformer_input
from agents.base import sanitize_log_message
from model.llm_engine import OLLAMA_REQUEST_TIMEOUT_SECONDS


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
    def test_pipeline_trace_contains_required_user_and_validation_facts(self):
        understanding = {
            "normalized_question": "Show employees from Chennai",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["employees"],
            "columns": ["city"],
            "conditions": [{"column": "city", "operator": "=", "value": "Chennai"}],
            "is_ambiguous": False,
        }
        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=json.dumps(understanding),
        ):
            response = AgentOrchestrator().run(
                "shwo employess from chenai",
                schema=SCHEMA,
                mode="rules",
                llm_config={},
                preprocess_llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
            )

        trace = "\n".join(entry.detail for entry in response.agent_trace)
        self.assertIn("original_input=shwo employess from chenai", trace)
        self.assertIn("reclassified_after_preprocessing=text_to_sql", trace)
        self.assertIn("context_retrieval=not_used", trace)
        self.assertIn("schema_retrieval=ok", trace)
        self.assertIn("provider=ollama:test-model", trace)
        self.assertIn("normalized_instruction=Show employees from Chennai", trace)
        self.assertIn("structured_intent=", trace)
        self.assertIn("selected_engine=Deterministic Schema Rules", trace)
        self.assertIn("generated_sql=", trace)
        self.assertIn("syntax=passed", trace)
        self.assertIn("safety=passed", trace)
        self.assertIn("semantic=passed", trace)

    def test_semantic_validation_rejects_unrelated_filter_and_explanation_contradiction(self):
        validator = SQLValidationAgent()
        understanding = {
            "used_llm": True,
            "operation": "SELECT",
            "tables": ["employees"],
            "conditions": [],
            "value_types": {},
            "normalized_question": "Show all employees",
        }

        unrelated_filter = validator.run(
            "SELECT * FROM `employees` WHERE `city` = 'Chennai'",
            SCHEMA,
            question="Show all employees",
            dialect="SQLite",
            understanding=understanding,
            generated_explanation="Shows all employees from Chennai.",
        )
        self.assertFalse(unrelated_filter.is_valid)
        self.assertIn("WHERE conditions", unrelated_filter.error_message)

        contradiction = validator.run(
            "SELECT * FROM `employees`",
            SCHEMA,
            question="Show all employees",
            dialect="SQLite",
            understanding=understanding,
            generated_explanation="Deletes employees.",
        )
        self.assertFalse(contradiction.is_valid)
        self.assertIn("explanation", contradiction.error_message.lower())

    def test_neural_pipeline_passes_structured_understanding_to_transformer(self):
        understanding = {
            "normalized_question": "Update employees set department = 'aids' where employee_id = 6",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "employee_id"],
            "assignments": {"department": "aids"},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 6}],
            "is_ambiguous": False,
            "confidence": 0.95,
        }
        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=json.dumps(understanding),
        ), patch(
            "agents.generation_agent._generate_with_local_transformer",
            return_value="UPDATE `employees` SET `department` = 'aids' WHERE `employee_id` = 6",
        ) as transformer:
            response = AgentOrchestrator().run(
                "change the department to aids where employee_id=6",
                schema=SCHEMA,
                model=object(),
                tokenizer=object(),
                device="cpu",
                mode="neural",
                llm_config={},
                preprocess_llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
            )

        self.assertEqual(response.answer_type, "sql")
        transformer_input = transformer.call_args.args[0]
        structured_intent = transformer.call_args.kwargs["structured_intent"]
        self.assertIn("Original user input:", transformer_input)
        self.assertIn("AI-normalized instruction:", transformer_input)
        self.assertEqual(structured_intent["operation"], "UPDATE")
        self.assertEqual(structured_intent["assignments"], {"department": "aids"})
        self.assertEqual(structured_intent["conditions"][0]["column"], "employee_id")

    def test_transformer_input_contains_original_normalized_structured_and_follow_up_context(self):
        ctx = AgentContext(
            question="Update Viswa's department to aids.",
            effective_question="Update employees set department = 'aids' where name = 'Viswa'",
            follow_up_base_sql="SELECT * FROM `employees` WHERE `department` = 'sales'",
            memory_context=SimpleNamespace(
                prompt_context_text="Previous request: Show employees working in sales."
            ),
            input_understanding={
                "original_question": "Change Viswa's department to aids.",
                "normalized_question": "Update Viswa's department to aids.",
                "operation": "UPDATE",
                "table": "employees",
                "assignments": {"department": "aids"},
                "conditions": [{"column": "name", "operator": "=", "value": "Viswa"}],
            },
        )

        transformer_input = _build_transformer_input(
            ctx,
            ctx.effective_question,
        )

        self.assertIn("Original user input: Change Viswa's department to aids.", transformer_input)
        self.assertIn("AI-normalized instruction:", transformer_input)
        self.assertIn("Relevant conversation context:", transformer_input)
        self.assertIn("Previous request: Show employees working in sales.", transformer_input)

    def test_transformer_input_omits_memory_for_independent_request(self):
        ctx = AgentContext(
            question="Change Viswa's department to aids.",
            effective_question="Change Viswa's department to aids.",
            memory_context=SimpleNamespace(
                prompt_context_text="Previous request: Show employees working in sales."
            ),
            input_understanding={
                "original_question": "Change Viswa's department to aids.",
                "intent": "text_to_sql",
                "operation": "UPDATE",
                "table": "employees",
            },
        )

        transformer_input = _build_transformer_input(
            ctx,
            ctx.effective_question,
        )

        self.assertNotIn("Relevant conversation context:", transformer_input)
        self.assertNotIn("Show employees working in sales.", transformer_input)

    def test_agent_timeout_exceeds_ollama_request_timeout(self):
        self.assertGreater(
            AgentConfig().timeout_seconds,
            OLLAMA_REQUEST_TIMEOUT_SECONDS,
        )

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

    def test_neural_mode_answers_database_questions_without_an_external_llm(self):
        orch = AgentOrchestrator()
        with patch(
            "agents.generation_agent._generate_local_database_answer",
            return_value="A primary key uniquely identifies each row.",
        ) as local_answer, patch("agents.generation_agent._call_chat_llm") as mock_llm:
            resp = orch.run(
                "What is a primary key?",
                schema=SCHEMA,
                mode="neural",
                llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
            )
        self.assertEqual(resp.answer_type, "text")
        self.assertEqual(resp.status, "ok")
        self.assertEqual(resp.text_response, "A primary key uniquely identifies each row.")
        self.assertEqual(resp.engine, "Local PyTorch Transformer")
        self.assertFalse(resp.execution_allowed)
        local_answer.assert_called_once()
        mock_llm.assert_not_called()

    def test_neural_mode_refuses_unrelated_general_knowledge(self):
        orch = AgentOrchestrator()
        resp = orch.run(
            "What is the capital of France?",
            schema=SCHEMA,
            mode="neural",
            llm_config={"provider": "ollama", "model": "qwen2.5-coder:7b"},
        )

        self.assertEqual(resp.answer_type, "text")
        self.assertFalse(resp.execution_allowed)
        self.assertIn("trained for SQL and database topics", resp.text_response)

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

    def test_explicit_insert_assignments_use_schema_grounded_values(self):
        orch = AgentOrchestrator()
        question = (
            'insert into students table with student_id = 1, name = "Alice", age = 20'
        )
        student_schema = {"students": ["student_id", "name", "age"]}

        with patch(
            "agents.generation_agent._generate_with_local_transformer",
            return_value=(
                "INSERT INTO `students` (`student_id`, `name`, `age`) "
                "VALUES (1, 'Alice', 'Female')"
            ),
        ) as transformer:
            response = orch.run(
                question,
                schema=student_schema,
                mode="auto",
                model=object(),
                tokenizer=object(),
                device="cpu",
                llm_config={},
            )

        self.assertEqual(response.answer_type, "sql")
        self.assertEqual(
            response.sql,
            "INSERT INTO `students` (`student_id`, `name`, `age`) VALUES (1, 'Alice', 20)",
        )
        self.assertIn("Deterministic Schema Rules", response.engine)
        transformer.assert_not_called()

    def test_explicit_insert_rejects_columns_missing_from_schema(self):
        orch = AgentOrchestrator()
        response = orch.run(
            'insert into students table with student_id = 1, name = "Alice", '
            'age = 20, gender = "Female"',
            schema={"students": ["student_id", "name", "age"]},
            mode="auto",
            llm_config={},
        )

        self.assertEqual(response.answer_type, "error")
        self.assertFalse(response.validation_passed)
        self.assertFalse(response.execution_allowed)
        self.assertIn("Unknown column 'gender'", response.text_response)

    def test_positional_insert_uses_schema_order_and_skips_auto_increment_column(self):
        adapter = MagicMock()
        adapter.get_table_metadata.return_value = {
            "students": [
                {
                    "name": "student_id",
                    "data_type": "int",
                    "nullable": False,
                    "default": None,
                    "extra": "auto_increment",
                    "key": "PRI",
                },
                {
                    "name": "name",
                    "data_type": "varchar",
                    "nullable": False,
                    "default": None,
                    "extra": "",
                    "key": "",
                },
                {
                    "name": "age",
                    "data_type": "int",
                    "nullable": False,
                    "default": None,
                    "extra": "",
                    "key": "",
                },
                {
                    "name": "gender",
                    "data_type": "varchar",
                    "nullable": False,
                    "default": None,
                    "extra": "",
                    "key": "",
                },
            ]
        }
        response = AgentOrchestrator().run(
            "insert new values into students table of (Charlie, 30, male)",
            schema={
                "students": ["student_id", "name", "age", "gender"],
            },
            adapter=adapter,
            rich_schema="",
            foreign_keys=[],
            mode="auto",
            llm_config={},
        )

        self.assertEqual(response.answer_type, "sql")
        self.assertEqual(
            response.sql,
            "INSERT INTO `students` (`name`, `age`, `gender`) "
            "VALUES ('Charlie', 30, 'male')",
        )
        adapter.get_table_metadata.assert_called_once_with()

    def test_positional_insert_rejects_values_that_conflict_with_column_types(self):
        adapter = MagicMock()
        adapter.get_table_metadata.return_value = {
            "students": [
                {"name": "name", "data_type": "varchar", "nullable": False},
                {"name": "age", "data_type": "int", "nullable": False},
                {"name": "gender", "data_type": "varchar", "nullable": False},
            ]
        }
        response = AgentOrchestrator().run(
            "insert new values into students table of (Charlie, male, 30)",
            schema={"students": ["name", "age", "gender"]},
            adapter=adapter,
            rich_schema="",
            foreign_keys=[],
            mode="auto",
            llm_config={},
        )

        self.assertEqual(response.answer_type, "error")
        self.assertIn("do not match the ordered column types", response.text_response)

    def test_insert_accepts_wrapped_assignments_and_plural_table_id_alias(self):
        response = AgentOrchestrator().run(
            "insert into students table of "
            "values(students_id=4,name='David',age=50,gender='male')",
            schema={
                "students": ["student_id", "name", "age", "gender"],
            },
            mode="auto",
            llm_config={},
        )

        self.assertEqual(response.answer_type, "sql")
        self.assertEqual(
            response.sql,
            "INSERT INTO `students` (`student_id`, `name`, `age`, `gender`) "
            "VALUES (4, 'David', 50, 'male')",
        )

    def test_spelled_out_numeric_filter_bypasses_transformer_guess(self):
        orch = AgentOrchestrator()
        with patch(
            "agents.generation_agent._generate_with_local_transformer",
            return_value=(
                "SELECT * FROM `employees` WHERE `salary` > "
                "(SELECT AVG(`salary`) FROM `employees`)"
            ),
        ) as transformer:
            response = orch.run(
                "return the employees whose salary greater than one thousand",
                schema=SCHEMA,
                mode="auto",
                model=object(),
                tokenizer=object(),
                device="cpu",
                llm_config={},
            )

        self.assertEqual(response.answer_type, "sql")
        self.assertEqual(
            response.sql,
            "SELECT * FROM `employees` WHERE `salary` > 1000",
        )
        self.assertIn("Deterministic Schema Rules", response.engine)
        transformer.assert_not_called()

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
        self.assertFalse(resp.execution_allowed)
        self.assertIn("FROM `employees`", resp.sql)
        self.assertIn("`city` = 'Chennai'", resp.sql)
        self.assertIn("ORDER BY `salary` DESC", resp.sql)
        self.assertIn(
            "ConversationContextManager",
            [entry.agent for entry in resp.agent_trace],
        )

    def test_follow_up_id_change_uses_old_id_as_update_condition(self):
        history = [
            {"question": "Show all employees", "sql": "SELECT * FROM `employees`"}
        ]
        with patch(
            "agents.generation_agent._generate_with_local_transformer"
        ) as transformer:
            response = AgentOrchestrator().run(
                "change id of 5 into 3",
                schema=SCHEMA,
                mode="neural",
                history=history,
                llm_config={},
            )

        self.assertEqual(response.intent, INTENT_FOLLOW_UP)
        self.assertEqual(response.answer_type, "sql")
        self.assertEqual(
            response.sql,
            "UPDATE `employees` SET `employee_id` = 3 WHERE `employee_id` = 5",
        )
        self.assertTrue(response.requires_confirmation)
        self.assertFalse(response.execution_allowed)
        transformer.assert_not_called()

    def test_context_manager_only_attaches_result_metadata_for_its_sql(self):
        history = [
            {
                "question": "Show employees from Chennai",
                "sql": "SELECT * FROM `employees` WHERE `city` = 'Chennai'",
            }
        ]
        schema_ctx = DatabaseSchemaAgent().run(
            "sort those by salary",
            schema=SCHEMA,
            history=history,
        )
        context = ConversationContextManager().run(
            "sort those by salary",
            schema_ctx,
            history=history,
            last_result_meta={
                "sql": "SELECT * FROM `customers`",
                "row_count": 3,
                "columns": ["name"],
            },
            is_follow_up=True,
        )

        self.assertIn("employees", context.question)
        self.assertEqual(context.prior_where, "`city` = 'Chennai'")
        self.assertIsNone(context.last_result_meta)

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

    def test_validation_exception_is_reported_in_the_agent_trace(self):
        validator = MagicMock()
        validator.name = "SQLValidationAgent"
        validator.run.side_effect = RuntimeError("validator unavailable")
        response = AgentOrchestrator(validation_agent=validator).run(
            "Show all employees",
            schema=SCHEMA,
            mode="rules",
            llm_config={},
        )

        self.assertEqual(response.answer_type, "error")
        self.assertIn("validator unavailable", response.text_response)
        validation_log = next(
            entry for entry in response.agent_trace
            if entry.agent == "SQLValidationAgent"
        )
        self.assertEqual(validation_log.status, "error")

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
