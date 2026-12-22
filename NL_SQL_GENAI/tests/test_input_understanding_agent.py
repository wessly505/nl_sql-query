import json
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from agents import AgentOrchestrator
from agents.input_understanding_agent import (
    AIInputUnderstandingAgent,
    InputUnderstandingResult,
    _extract_json_object,
    _resolve_table_name,
    _resolve_column_name,
)
from model.llm_engine import detect_llm_config


class TestInputUnderstandingDataModel(unittest.TestCase):
    """Test the InputUnderstandingResult dataclass and its serialization."""

    def test_to_dict_includes_all_fields(self):
        """Verify all fields are included in to_dict output."""
        res = InputUnderstandingResult(
            original_question="Test question",
            normalized_question="Normalized question",
            intent="text_to_sql",
            operation="SELECT",
            tables=["employees"],
            columns=["name", "salary"],
            assignments={"department": "sales"},
            conditions=[{"column": "id", "operator": "=", "value": 6}],
            joins=["JOIN departments ON employees.dept_id = departments.id"],
            group_by=["department"],
            order_by=["salary DESC"],
            aggregations=["AVG(salary)"],
            limit=10,
            is_ambiguous=False,
            ambiguities=[],
            missing_information=[],
            clarification_question="",
            structured_instruction="OPERATION=SELECT | TABLES=employees",
            used_llm=True,
            provider="ollama:qwen2.5-coder:7b",
            error="",
            confidence=0.9,
            schema_references={"tables": [{"raw": "employees", "verified": "employees", "matched": True}]},
            conversation_context_used=True,
            value_types={"department": "string", "id": "number"},
            raw_llm_response='{"normalized_question": "..."}',
        )
        d = res.to_dict()
        self.assertEqual(d["original_question"], "Test question")
        self.assertEqual(d["confidence"], 0.9)
        self.assertEqual(d["schema_references"]["tables"][0]["matched"], True)
        self.assertEqual(d["conversation_context_used"], True)
        self.assertEqual(d["value_types"]["department"], "string")
        self.assertEqual(d["raw_llm_response"], '{"normalized_question": "..."}')


class TestExtractJsonObject(unittest.TestCase):
    """Test the _extract_json_object utility function."""

    def test_plain_json(self):
        text = '{"key": "value"}'
        result = _extract_json_object(text)
        self.assertEqual(result, {"key": "value"})

    def test_json_in_code_fence(self):
        text = '```json\n{"key": "value"}\n```'
        result = _extract_json_object(text)
        self.assertEqual(result, {"key": "value"})

    def test_json_in_code_fence_no_lang(self):
        text = '```\n{"key": "value"}\n```'
        result = _extract_json_object(text)
        self.assertEqual(result, {"key": "value"})

    def test_json_embedded_in_text(self):
        text = 'Some text before {"key": "value"} and after'
        result = _extract_json_object(text)
        self.assertEqual(result, {"key": "value"})

    def test_invalid_json_raises(self):
        with self.assertRaises(ValueError):
            _extract_json_object("not json at all")


class TestResolveTableName(unittest.TestCase):
    """Test table name resolution against schema."""

    def setUp(self):
        self.schema = {
            "employees": ["id", "name", "department"],
            "departments": ["id", "name"],
        }

    def test_exact_match(self):
        result = _resolve_table_name("employees", self.schema)
        self.assertEqual(result, "employees")

    def test_case_insensitive(self):
        result = _resolve_table_name("EMPLOYEES", self.schema)
        self.assertEqual(result, "employees")

    def test_strips_backticks(self):
        result = _resolve_table_name("`employees`", self.schema)
        self.assertEqual(result, "employees")

    def test_no_match_returns_none(self):
        result = _resolve_table_name("nonexistent", self.schema)
        self.assertIsNone(result)


class TestResolveColumnName(unittest.TestCase):
    """Test column name resolution against schema."""

    def setUp(self):
        self.schema = {
            "employees": ["id", "name", "department", "salary"],
            "departments": ["id", "name", "manager_id"],
        }

    def test_exact_match_in_verified_tables(self):
        result = _resolve_column_name("name", ["employees"], self.schema)
        self.assertEqual(result, "name")

    def test_case_insensitive(self):
        result = _resolve_column_name("NAME", ["employees"], self.schema)
        self.assertEqual(result, "name")

    def test_strips_backticks(self):
        result = _resolve_column_name("`salary`", ["employees"], self.schema)
        self.assertEqual(result, "salary")

    def test_handles_table_prefix(self):
        result = _resolve_column_name("employees.name", ["employees"], self.schema)
        self.assertEqual(result, "name")

    def test_fallback_to_any_table(self):
        result = _resolve_column_name("name", [], self.schema)
        self.assertEqual(result, "name")  # Matches first occurrence

    def test_no_match_returns_none(self):
        result = _resolve_column_name("nonexistent", ["employees"], self.schema)
        self.assertIsNone(result)


class TestAIInputUnderstandingAgent(unittest.TestCase):
    """Test the AIInputUnderstandingAgent with mocked LLM responses."""

    def setUp(self):
        self.agent = AIInputUnderstandingAgent()
        self.schema_ctx = MagicMock()
        self.schema_ctx.full_schema = {
            "employees": ["employee_id", "name", "department", "salary", "city"],
            "departments": ["department_id", "name", "manager_id"],
        }
        self.schema_ctx.rich_schema = ""

    @contextmanager
    def _mock_llm_response(self, response_json):
        """Helper to mock LLM response."""
        with patch("agents.input_understanding_agent._call_chat_llm") as mock_llm:
            mock_llm.return_value = response_json
            with patch("agents.input_understanding_agent.detect_llm_config") as mock_detect:
                mock_detect.return_value = {"provider": "ollama", "model": "qwen2.5-coder:7b"}
                yield

    def test_update_department_by_id(self):
        """Test: 'change the department to aids whose id=6'"""
        with self._mock_llm_response('''{
            "normalized_question": "Update the department column of the employees table to the string value 'aids' for the employee whose id is 6.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "employee_id"],
            "assignments": {"department": "aids"},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 6}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.95,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "department", "verified": "department", "table": "employees", "matched": true}],
                "assignments": [{"raw": "department", "verified": "department", "matched": true}],
                "conditions": [{"raw": "employee_id", "verified": "employee_id", "matched": true}]
            },
            "value_types": {"department": "string", "employee_id": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "change the department to aids whose id=6",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "UPDATE")
        self.assertEqual(result.tables, ["employees"])
        self.assertEqual(result.assignments.get("department"), "aids")
        self.assertEqual(len(result.conditions), 1)
        self.assertEqual(result.conditions[0]["column"], "employee_id")
        self.assertEqual(result.conditions[0]["value"], 6)
        self.assertFalse(result.is_ambiguous)
        self.assertGreaterEqual(result.confidence, 0.9)
        self.assertIn("department", result.value_types)
        self.assertEqual(result.value_types["department"], "string")

    def test_update_by_name_requires_unique_identifier(self):
        response = json.dumps({
            "normalized_question": "Update Viswa's department to aids.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "name"],
            "assignments": {"department": "aids"},
            "conditions": [{"column": "name", "operator": "=", "value": "Viswa"}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": None,
            "is_ambiguous": False,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.95,
        })
        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=response,
        ):
            result = self.agent.run(
                "Change Viswa's department to aids.",
                self.schema_ctx,
                dialect="MySQL",
                llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
                table_metadata={
                    "employees": [
                        {"name": "employee_id", "data_type": "int", "key": "PRI"},
                        {"name": "name", "data_type": "varchar", "key": ""},
                        {"name": "department", "data_type": "varchar", "key": ""},
                    ],
                },
            )

        self.assertTrue(result.is_ambiguous)
        self.assertEqual(result.table, "employees")
        self.assertEqual(result.assignments, {"department": "aids"})
        self.assertEqual(result.conditions[0]["column"], "name")
        self.assertIn("unique identifier", result.clarification_question.lower())

    def test_change_department_for_employee_id_uses_numeric_where(self):
        response = json.dumps({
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
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": None,
            "is_ambiguous": False,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.95,
        })
        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=response,
        ):
            result = self.agent.run(
                "Change department to sales for employee id 6.",
                self.schema_ctx,
                dialect="MySQL",
                llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
                table_metadata={
                    "employees": [
                        {"name": "employee_id", "data_type": "int", "key": "PRI"},
                        {"name": "name", "data_type": "varchar", "key": ""},
                        {"name": "department", "data_type": "varchar", "key": ""},
                    ],
                },
            )

        self.assertEqual(result.operation, "UPDATE")
        self.assertEqual(result.table, "employees")
        self.assertEqual(result.assignments, {"department": "sales"})
        self.assertEqual(
            result.conditions,
            [{"column": "employee_id", "operator": "=", "value": 6}],
        )
        self.assertFalse(result.is_ambiguous)

    def test_set_employee_department_variation(self):
        """Test: 'set employee number 6 department as sales'"""
        with self._mock_llm_response('''{
            "normalized_question": "Update the department column of the employees table to 'sales' for the employee with employee_id 6.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "employee_id"],
            "assignments": {"department": "sales"},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 6}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.9,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "department", "verified": "department", "table": "employees", "matched": true}],
                "assignments": [{"raw": "department", "verified": "department", "matched": true}],
                "conditions": [{"raw": "employee_id", "verified": "employee_id", "matched": true}]
            },
            "value_types": {"department": "string", "employee_id": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "set employee number 6 department as sales",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "UPDATE")
        self.assertEqual(result.assignments.get("department"), "sales")
        self.assertEqual(result.conditions[0]["value"], 6)

    def test_make_department_sales_variation(self):
        """Test: 'make the department of employee 6 sales'"""
        with self._mock_llm_response('''{
            "normalized_question": "Update the department column of the employees table to 'sales' for employee_id 6.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "employee_id"],
            "assignments": {"department": "sales"},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 6}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.88,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "department", "verified": "department", "table": "employees", "matched": true}],
                "assignments": [{"raw": "department", "verified": "department", "matched": true}],
                "conditions": [{"raw": "employee_id", "verified": "employee_id", "matched": true}]
            },
            "value_types": {"department": "string", "employee_id": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "make the department of employee 6 sales",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "UPDATE")
        self.assertEqual(result.assignments.get("department"), "sales")

    def test_show_employees_in_sales(self):
        """Test: 'show me employees who are working in sales'"""
        with self._mock_llm_response('''{
            "normalized_question": "Select all employees where department is 'sales'.",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["employees"],
            "columns": ["*"],
            "assignments": {},
            "conditions": [{"column": "department", "operator": "=", "value": "sales"}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.92,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "department", "verified": "department", "table": "employees", "matched": true}],
                "assignments": [],
                "conditions": [{"raw": "department", "verified": "department", "matched": true}]
            },
            "value_types": {"department": "string"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "show me employees who are working in sales",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "SELECT")
        self.assertEqual(result.conditions[0]["column"], "department")
        self.assertEqual(result.conditions[0]["value"], "sales")

    def test_find_employees_salary_greater_than(self):
        """Test: 'find employees having salary greater than 50000'"""
        with self._mock_llm_response('''{
            "normalized_question": "Select all employees where salary is greater than 50000.",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["employees"],
            "columns": ["*"],
            "assignments": {},
            "conditions": [{"column": "salary", "operator": ">", "value": 50000}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.95,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "salary", "verified": "salary", "table": "employees", "matched": true}],
                "assignments": [],
                "conditions": [{"raw": "salary", "verified": "salary", "matched": true}]
            },
            "value_types": {"salary": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "find employees having salary greater than 50000",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "SELECT")
        self.assertEqual(result.conditions[0]["operator"], ">")
        self.assertEqual(result.conditions[0]["value"], 50000)
        self.assertEqual(result.value_types.get("salary"), "number")

    def test_top_five_customers_by_orders(self):
        """Test: 'give top five customers based on total orders'"""
        # Create a schema with customers and orders tables for this test
        schema_ctx = MagicMock()
        schema_ctx.full_schema = {
            "employees": ["employee_id", "name", "department", "salary", "city"],
            "departments": ["department_id", "name", "manager_id"],
            "customers": ["customer_id", "name", "city"],
            "orders": ["order_id", "customer_id", "amount"],
        }
        schema_ctx.rich_schema = ""
        with self._mock_llm_response('''{
            "normalized_question": "Select top 5 customers with their total order amounts, ordered by total descending.",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["customers", "orders"],
            "columns": ["customers.name", "SUM(orders.amount)"],
            "assignments": {},
            "conditions": [],
            "joins": ["JOIN orders ON customers.customer_id = orders.customer_id"],
            "group_by": ["customers.name"],
            "order_by": ["total_amount DESC"],
            "aggregations": ["SUM(orders.amount) AS total_amount"],
            "limit": 5,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.85,
            "schema_references": {
                "tables": [
                    {"raw": "customers", "verified": "customers", "matched": true},
                    {"raw": "orders", "verified": "orders", "matched": true}
                ],
                "columns": [
                    {"raw": "customers.name", "verified": "name", "table": "customers", "matched": true}
                ],
                "assignments": [],
                "conditions": []
            },
            "value_types": {},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "give top five customers based on total orders",
                schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "SELECT")
        self.assertEqual(result.limit, 5)
        self.assertIn("customers", result.tables)
        self.assertIn("orders", result.tables)

    def test_total_sales_per_department(self):
        """Test: 'show total sales for every department'"""
        with self._mock_llm_response('''{
            "normalized_question": "Select department and total salary for each department from employees table.",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["employees"],
            "columns": ["department", "SUM(salary)"],
            "assignments": {},
            "conditions": [],
            "joins": [],
            "group_by": ["department"],
            "order_by": [],
            "aggregations": ["SUM(salary) AS total_salary"],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.9,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [
                    {"raw": "department", "verified": "department", "table": "employees", "matched": true},
                    {"raw": "salary", "verified": "salary", "table": "employees", "matched": true}
                ],
                "assignments": [],
                "conditions": []
            },
            "value_types": {"salary": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "show total sales for every department",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "SELECT")
        self.assertIn("department", result.group_by)
        self.assertIn("SUM(salary) AS total_salary", result.aggregations)

    def test_follow_up_question_last_month(self):
        """Test: 'what about last month?' (follow-up question)"""
        # Create a schema with orders table for this test
        schema_ctx = MagicMock()
        schema_ctx.full_schema = {
            "employees": ["employee_id", "name", "department", "salary", "city"],
            "departments": ["department_id", "name", "manager_id"],
            "orders": ["order_id", "customer_id", "order_date", "amount"],
        }
        schema_ctx.rich_schema = ""
        history = [
            {"question": "Show sales for January", "sql": "SELECT * FROM orders WHERE order_date >= '2024-01-01' AND order_date < '2024-02-01'"}
        ]
        with self._mock_llm_response('''{
            "normalized_question": "Show orders from last month (relative to previous query's time period).",
            "intent": "follow_up",
            "operation": "SELECT",
            "tables": ["orders"],
            "columns": ["*"],
            "assignments": {},
            "conditions": [{"column": "order_date", "operator": ">=", "value": "2023-12-01"}, {"column": "order_date", "operator": "<", "value": "2024-01-01"}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.8,
            "schema_references": {
                "tables": [{"raw": "orders", "verified": "orders", "matched": true}],
                "columns": [{"raw": "order_date", "verified": "order_date", "table": "orders", "matched": true}],
                "assignments": [],
                "conditions": [
                    {"raw": "order_date", "verified": "order_date", "matched": true},
                    {"raw": "order_date", "verified": "order_date", "matched": true}
                ]
            },
            "value_types": {"order_date": "date"},
            "conversation_context_used": true
        }'''):
            result = self.agent.run(
                "what about last month?",
                schema_ctx,
                dialect="MySQL",
                history=history,
            )

        self.assertEqual(result.intent, "follow_up")
        self.assertTrue(result.conversation_context_used)
        self.assertIn("order_date", result.value_types)
        self.assertEqual(result.value_types["order_date"], "date")

    def test_delete_employee_by_id(self):
        """Test: 'delete employee whose id is 10'"""
        with self._mock_llm_response('''{
            "normalized_question": "Delete from employees where employee_id equals 10.",
            "intent": "text_to_sql",
            "operation": "DELETE",
            "tables": ["employees"],
            "columns": ["employee_id"],
            "assignments": {},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 10}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.95,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "employee_id", "verified": "employee_id", "table": "employees", "matched": true}],
                "assignments": [],
                "conditions": [{"raw": "employee_id", "verified": "employee_id", "matched": true}]
            },
            "value_types": {"employee_id": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "delete employee whose id is 10",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "DELETE")
        self.assertEqual(result.conditions[0]["value"], 10)

    def test_increase_salary_by_amount(self):
        """Test: 'increase salary by 5000 for employee 6'"""
        with self._mock_llm_response('''{
            "normalized_question": "Update employees set salary = salary + 5000 where employee_id = 6.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["salary", "employee_id"],
            "assignments": {"salary": "salary + 5000"},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 6}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.85,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [
                    {"raw": "salary", "verified": "salary", "table": "employees", "matched": true},
                    {"raw": "employee_id", "verified": "employee_id", "table": "employees", "matched": true}
                ],
                "assignments": [{"raw": "salary", "verified": "salary", "matched": true}],
                "conditions": [{"raw": "employee_id", "verified": "employee_id", "matched": true}]
            },
            "value_types": {"salary": "number", "employee_id": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "increase salary by 5000 for employee 6",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "UPDATE")
        self.assertEqual(result.conditions[0]["value"], 6)

    def test_typo_handling(self):
        """Test handling of typos: 'chagne the deparment to sales for empoyee 6'"""
        with self._mock_llm_response('''{
            "normalized_question": "Update the department column of the employees table to 'sales' for the employee with employee_id 6.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "employee_id"],
            "assignments": {"department": "sales"},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 6}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.75,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [
                    {"raw": "department", "verified": "department", "table": "employees", "matched": true},
                    {"raw": "employee_id", "verified": "employee_id", "table": "employees", "matched": true}
                ],
                "assignments": [{"raw": "department", "verified": "department", "matched": true}],
                "conditions": [{"raw": "employee_id", "verified": "employee_id", "matched": true}]
            },
            "value_types": {"department": "string", "employee_id": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "chagne the deparment to sales for empoyee 6",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "UPDATE")
        self.assertEqual(result.assignments.get("department"), "sales")

    def test_informal_language(self):
        """Test handling of informal language: 'show me peeps in sales dept'"""
        with self._mock_llm_response('''{
            "normalized_question": "Select all employees where department is 'sales'.",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["employees"],
            "columns": ["*"],
            "assignments": {},
            "conditions": [{"column": "department", "operator": "=", "value": "sales"}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.7,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "department", "verified": "department", "table": "employees", "matched": true}],
                "assignments": [],
                "conditions": [{"raw": "department", "verified": "department", "matched": true}]
            },
            "value_types": {"department": "string"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "show me peeps in sales dept",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "SELECT")
        self.assertEqual(result.conditions[0]["value"], "sales")

    def test_different_word_order(self):
        """Test different word order: 'for id 6, set department to HR'"""
        with self._mock_llm_response('''{
            "normalized_question": "Update the department column of the employees table to 'HR' for employee_id 6.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "employee_id"],
            "assignments": {"department": "HR"},
            "conditions": [{"column": "employee_id", "operator": "=", "value": 6}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": false,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.88,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [
                    {"raw": "department", "verified": "department", "table": "employees", "matched": true},
                    {"raw": "employee_id", "verified": "employee_id", "table": "employees", "matched": true}
                ],
                "assignments": [{"raw": "department", "verified": "department", "matched": true}],
                "conditions": [{"raw": "employee_id", "verified": "employee_id", "matched": true}]
            },
            "value_types": {"department": "string", "employee_id": "number"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "for id 6, set department to HR",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertEqual(result.operation, "UPDATE")
        self.assertEqual(result.assignments.get("department"), "HR")
        self.assertEqual(result.conditions[0]["value"], 6)

    def test_ambiguous_request_detected(self):
        """Test that ambiguous requests are detected: 'change the department to sales' (missing WHERE)"""
        with self._mock_llm_response('''{
            "normalized_question": "Update the department column to 'sales' - but which employee(s)?",
            "intent": "ambiguous",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department"],
            "assignments": {"department": "sales"},
            "conditions": [],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": null,
            "is_ambiguous": true,
            "ambiguities": ["Missing WHERE condition - which employee(s) should be updated?"],
            "missing_information": ["WHERE condition for UPDATE"],
            "clarification_question": "Which employee(s) should have their department changed to 'sales'? Please provide an employee ID or other filter.",
            "confidence": 0.4,
            "schema_references": {
                "tables": [{"raw": "employees", "verified": "employees", "matched": true}],
                "columns": [{"raw": "department", "verified": "department", "table": "employees", "matched": true}],
                "assignments": [{"raw": "department", "verified": "department", "matched": true}],
                "conditions": []
            },
            "value_types": {"department": "string"},
            "conversation_context_used": false
        }'''):
            result = self.agent.run(
                "change the department to sales",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertTrue(result.is_ambiguous)
        self.assertIn("WHERE condition", result.ambiguities[0])
        self.assertIn("Which employee", result.clarification_question)
        self.assertLess(result.confidence, 0.5)

    def test_llm_failure_falls_back_to_deterministic(self):
        """Test that LLM failures fall back to deterministic passthrough."""
        with patch("agents.input_understanding_agent._call_chat_llm", side_effect=Exception("LLM timeout")):
            with patch("agents.input_understanding_agent.detect_llm_config") as mock_detect:
                mock_detect.return_value = {"provider": "ollama", "model": "qwen2.5-coder:7b"}
                result = self.agent.run(
                    "show all employees",
                    self.schema_ctx,
                    dialect="MySQL",
                )

        self.assertFalse(result.used_llm)
        self.assertEqual(result.provider, "offline_passthrough")
        self.assertEqual(result.status, "unavailable")
        self.assertIn("LLM timeout", result.error)
        # Should still have basic table/column matching
        self.assertIn("employees", result.tables)

    def test_offline_mode_when_no_llm_config(self):
        """Test offline mode when no LLM config is available."""
        with patch("agents.input_understanding_agent.detect_llm_config", return_value=None):
            result = self.agent.run(
                "show all employees",
                self.schema_ctx,
                dialect="MySQL",
            )

        self.assertFalse(result.used_llm)
        self.assertEqual(result.provider, "offline_passthrough")
        self.assertEqual(result.status, "unavailable")
        self.assertIn("No AI input understanding provider is configured", result.error)
        self.assertIn("employees", result.tables)
        self.assertEqual(result.confidence, 0.5)

    def test_successful_provider_response_with_unchanged_input_is_not_reported_as_processed(self):
        response = json.dumps({
            "normalized_question": "show all employees",
            "intent": "text_to_sql",
            "operation": "SELECT",
            "tables": ["employees"],
            "columns": [],
            "assignments": {},
            "conditions": [],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": None,
            "is_ambiguous": False,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.9,
        })
        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=response,
        ):
            result = self.agent.run(
                "show all employees",
                self.schema_ctx,
                dialect="MySQL",
                llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
            )

        self.assertTrue(result.used_llm)
        self.assertEqual(result.status, "unchanged")
        self.assertEqual(result.normalized_question, result.original_question)

    def test_groq_environment_configuration_is_detected(self):
        """Groq-only credentials should resolve to the OpenAI-compatible provider."""
        with patch.dict(
            "os.environ",
            {
                "GROQ_API_KEY": "test-groq-key",
                "GROQ_BASE_URL": "https://api.groq.com/openai/v1",
                "GROQ_MODEL": "test-groq-model",
            },
            clear=True,
        ):
            config = detect_llm_config()

        self.assertEqual(config["provider"], "groq")
        self.assertEqual(config["api_key"], "test-groq-key")
        self.assertEqual(config["base_url"], "https://api.groq.com/openai/v1")
        self.assertEqual(config["model"], "test-groq-model")

    def test_three_different_questions_are_processed_by_configured_provider(self):
        """Verify the configured provider is invoked for three distinct questions."""
        cases = [
            (
                "show all employees",
                "Show every employee.",
                "SELECT",
                ["employees"],
            ),
            (
                "find workers in sales",
                "Find employees in the sales department.",
                "SELECT",
                ["employees"],
            ),
            (
                "change employee 6 department to HR",
                "Update employee 6's department to HR.",
                "UPDATE",
                ["employees"],
            ),
        ]
        responses = [
            json.dumps({
                "normalized_question": normalized,
                "intent": "text_to_sql",
                "operation": operation,
                "tables": tables,
                "columns": [],
                "assignments": {},
                "conditions": [],
                "joins": [],
                "group_by": [],
                "order_by": [],
                "aggregations": [],
                "limit": None,
                "is_ambiguous": False,
                "ambiguities": [],
                "missing_information": [],
                "clarification_question": "",
                "confidence": 0.95,
            })
            for _, normalized, operation, tables in cases
        ]

        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            side_effect=responses,
        ) as mock_llm:
            results = [
                self.agent.run(
                    question,
                    self.schema_ctx,
                    dialect="MySQL",
                    llm_config={
                        "provider": "groq",
                        "api_key": "test-key",
                        "base_url": "https://api.groq.com/openai/v1",
                        "model": "test-model",
                    },
                )
                for question, _, _, _ in cases
            ]

        self.assertEqual(mock_llm.call_count, 3)
        for result, (question, normalized, _, _) in zip(results, cases):
            self.assertTrue(result.used_llm)
            self.assertEqual(result.status, "success")
            self.assertEqual(result.original_question, question)
            self.assertEqual(result.normalized_question, normalized)
            self.assertEqual(result.configured_provider, "groq:test-model")


class TestAgentIntegrationWithOrchestrator(unittest.TestCase):
    """Test that the agent integrates properly with the orchestrator."""

    def setUp(self):
        self.agent = AIInputUnderstandingAgent()
        self.schema_ctx = MagicMock()
        self.schema_ctx.full_schema = {
            "employees": ["employee_id", "name", "department", "salary"],
        }
        self.schema_ctx.rich_schema = ""

    def test_structured_instruction_generated(self):
        """Test that structured_instruction is generated for the transformer."""
        with patch("agents.input_understanding_agent._call_chat_llm") as mock_llm:
            mock_llm.return_value = '''{
                "normalized_question": "Select all employees.",
                "intent": "text_to_sql",
                "operation": "SELECT",
                "tables": ["employees"],
                "columns": ["*"],
                "assignments": {},
                "conditions": [],
                "joins": [],
                "group_by": [],
                "order_by": [],
                "aggregations": [],
                "limit": null,
                "is_ambiguous": false,
                "ambiguities": [],
                "missing_information": [],
                "clarification_question": "",
                "confidence": 0.9,
                "schema_references": {"tables": [], "columns": [], "assignments": [], "conditions": []},
                "value_types": {},
                "conversation_context_used": false
            }'''
            with patch("agents.input_understanding_agent.detect_llm_config") as mock_detect:
                mock_detect.return_value = {"provider": "ollama", "model": "qwen2.5-coder:7b"}
                result = self.agent.run(
                    "show all employees",
                    self.schema_ctx,
                    dialect="MySQL",
                )

        self.assertIn("OPERATION=SELECT", result.structured_instruction)
        self.assertIn("TABLES=employees", result.structured_instruction)

    def test_orchestrator_stops_ambiguous_update_before_generation(self):
        response = json.dumps({
            "normalized_question": "Update Viswa's department to aids.",
            "intent": "text_to_sql",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department", "name"],
            "assignments": {"department": "aids"},
            "conditions": [{"column": "name", "operator": "=", "value": "Viswa"}],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": None,
            "is_ambiguous": False,
            "ambiguities": [],
            "missing_information": [],
            "clarification_question": "",
            "confidence": 0.95,
        })
        adapter = MagicMock()
        adapter.get_schema.return_value = self.schema_ctx.full_schema
        adapter.get_foreign_keys.return_value = []
        adapter.format_rich_schema.return_value = ""
        adapter.get_table_metadata.return_value = {
            "employees": [
                {"name": "employee_id", "data_type": "int", "key": "PRI"},
                {"name": "name", "data_type": "varchar", "key": ""},
                {"name": "department", "data_type": "varchar", "key": ""},
            ],
        }

        orchestrator = AgentOrchestrator()
        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=response,
        ), patch.object(
            orchestrator.generation_agent,
            "run_sql_generation",
        ) as generation:
            result = orchestrator.run(
                "Change Viswa's department to aids.",
                schema=self.schema_ctx.full_schema,
                adapter=adapter,
                mode="rules",
                llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
            )

        self.assertEqual(result.answer_type, "clarification")
        self.assertTrue(result.input_understanding["is_ambiguous"])
        self.assertIn("unique identifier", result.text_response.lower())
        generation.assert_not_called()

    def test_orchestrator_asks_for_employee_before_unrestricted_update(self):
        response = json.dumps({
            "normalized_question": "Change the department to sales.",
            "intent": "ambiguous",
            "operation": "UPDATE",
            "tables": ["employees"],
            "columns": ["department"],
            "assignments": {"department": "sales"},
            "conditions": [],
            "joins": [],
            "group_by": [],
            "order_by": [],
            "aggregations": [],
            "limit": None,
            "is_ambiguous": True,
            "ambiguities": ["Missing employee identifier."],
            "missing_information": ["employee identifier"],
            "clarification_question": (
                "Which employee should have their department changed to sales?"
            ),
            "confidence": 0.9,
        })
        adapter = MagicMock()
        adapter.get_schema.return_value = self.schema_ctx.full_schema
        adapter.get_foreign_keys.return_value = []
        adapter.format_rich_schema.return_value = ""
        adapter.get_table_metadata.return_value = {
            "employees": [
                {"name": "employee_id", "data_type": "int", "key": "PRI"},
                {"name": "name", "data_type": "varchar", "key": ""},
                {"name": "department", "data_type": "varchar", "key": ""},
            ],
        }

        orchestrator = AgentOrchestrator()
        with patch(
            "agents.input_understanding_agent._call_chat_llm",
            return_value=response,
        ), patch.object(
            orchestrator.generation_agent,
            "run_sql_generation",
        ) as generation:
            result = orchestrator.run(
                "Change the department to sales.",
                schema=self.schema_ctx.full_schema,
                adapter=adapter,
                mode="rules",
                llm_config={
                    "provider": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "test-model",
                },
            )

        self.assertEqual(result.answer_type, "clarification")
        self.assertIn("which employee", result.text_response.lower())
        self.assertEqual(result.input_understanding["assignments"], {"department": "sales"})
        self.assertEqual(result.input_understanding["conditions"], [])
        generation.assert_not_called()


if __name__ == "__main__":
    unittest.main()