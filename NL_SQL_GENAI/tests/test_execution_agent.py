import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from agents import AgentOrchestrator
from agents.execution_agent import SQLExecutionAgent
from agents.response_agent import OrchestratorResponse
from database.adapter import DatabaseAdapter


class SQLExecutionAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "execution-test.sqlite"
        connection = sqlite3.connect(self.database_path)
        try:
            connection.execute(
                "CREATE TABLE employees (employee_id INTEGER PRIMARY KEY, name TEXT)"
            )
            connection.executemany(
                "INSERT INTO employees (name) VALUES (?)",
                [("Alice",), ("Bob",), ("Carol",)],
            )
            connection.commit()
        finally:
            connection.close()
        self.adapter = DatabaseAdapter(sqlite_path=self.database_path)
        self.agent = SQLExecutionAgent()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_requires_explicit_approval_before_database_access(self):
        adapter = MagicMock()
        with self.assertRaisesRegex(PermissionError, "approval"):
            self.agent.run("SELECT * FROM employees", adapter, approved=False)
        adapter.get_schema.assert_not_called()
        adapter.execute_query_limited.assert_not_called()

    def test_executes_validated_read_with_bounded_truncated_results(self):
        result = self.agent.run(
            "SELECT name FROM employees ORDER BY employee_id",
            self.adapter,
            approved=True,
            row_limit=2,
        )

        self.assertEqual(result.columns, ["name"])
        self.assertEqual(result.rows, [("Alice",), ("Bob",)])
        self.assertTrue(result.truncated)
        self.assertEqual(result.row_limit, 2)

    def test_rejects_non_read_statement_even_when_approved(self):
        with self.assertRaisesRegex(ValueError, "execution blocked"):
            self.agent.run(
                "DELETE FROM employees WHERE employee_id = 1",
                self.adapter,
                approved=True,
            )

        self.assertEqual(
            self.adapter.execute_query("SELECT COUNT(*) FROM employees")[1][0][0],
            3,
        )

    def test_write_execution_requires_approval_and_rechecks_destructive_confirmation(self):
        with self.assertRaisesRegex(PermissionError, "approval"):
            self.agent.run_write(
                "UPDATE employees SET name = 'Changed' WHERE employee_id = 1",
                self.adapter,
            )

        with self.assertRaisesRegex(PermissionError, "disabled"):
            self.agent.run_write(
                "UPDATE employees SET name = 'Changed' WHERE employee_id = 1",
                self.adapter,
                approved=True,
            )

        with self.assertRaisesRegex(PermissionError, "destructive-operation confirmation"):
            self.agent.run_write(
                "DROP TABLE employees",
                self.adapter,
                approved=True,
                write_enabled=True,
            )

        self.assertIn("employees", self.adapter.get_schema())

    def test_executes_confirmed_write_after_revalidation_and_preview(self):
        affected = self.agent.run_write(
            "UPDATE employees SET name = 'Changed' WHERE employee_id = 1",
            self.adapter,
            approved=True,
            write_enabled=True,
        )

        self.assertEqual(affected, 1)
        self.assertEqual(
            self.adapter.execute_query(
                "SELECT name FROM employees WHERE employee_id = 1"
            )[1],
            [("Changed",)],
        )

    def test_orchestrator_records_confirmed_write_execution(self):
        response = OrchestratorResponse(
            intent="text_to_sql",
            answer_type="sql",
            status="ok",
            sql="UPDATE employees SET name = 'Changed' WHERE employee_id = 1",
            statement_type="write",
            validation_passed=True,
        )

        affected = AgentOrchestrator().execute_write(
            response.sql,
            self.adapter,
            approved=True,
            write_enabled=True,
            response=response,
        )

        self.assertEqual(affected, 1)
        self.assertTrue(response.execution_allowed)
        self.assertEqual(response.agent_trace[-1].agent, "SQLExecutionAgent")
        self.assertIn("affected_rows=1", response.agent_trace[-1].detail)

    def test_rejects_invalid_result_limit(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 500"):
            self.agent.run(
                "SELECT name FROM employees",
                self.adapter,
                approved=True,
                row_limit=501,
            )

    def test_orchestrator_records_execution_agent_trace(self):
        response = OrchestratorResponse(
            intent="text_to_sql",
            answer_type="sql",
            status="ok",
            sql="SELECT name FROM employees ORDER BY employee_id",
            statement_type="read",
            validation_passed=True,
        )

        result = AgentOrchestrator().execute_read(
            response.sql,
            self.adapter,
            approved=True,
            response=response,
            row_limit=2,
        )

        self.assertEqual(len(result.rows), 2)
        self.assertTrue(result.truncated)
        self.assertTrue(response.execution_allowed)
        self.assertEqual(response.agent_trace[-1].agent, "SQLExecutionAgent")
        self.assertIn("truncated=True", response.agent_trace[-1].detail)

    def test_interpretation_failure_does_not_hide_executed_rows(self):
        class FailingExplanationAgent:
            name = "SQLExplanationAgent"

            def interpret_results(self, question, sql, result, **kwargs):
                raise RuntimeError(
                    f"summary provider unavailable for {question}: {sql}; "
                    f"rows={len(result.rows)}, external={bool(kwargs.get('llm_config'))}"
                )

        response = OrchestratorResponse(
            intent="text_to_sql",
            answer_type="sql",
            status="ok",
            sql="SELECT name FROM employees ORDER BY employee_id",
            statement_type="read",
            validation_passed=True,
        )
        result = AgentOrchestrator(
            explanation_agent=FailingExplanationAgent()
        ).execute_read(
            response.sql,
            self.adapter,
            approved=True,
            response=response,
            question="Show employees",
        )

        self.assertEqual(len(result.rows), 3)
        self.assertIn("summary provider unavailable", result.summary_error)
        self.assertIs(response.execution_result, result)
        self.assertIn(
            ("SQLExplanationAgent", "error"),
            [(entry.agent, entry.status) for entry in response.agent_trace],
        )


if __name__ == "__main__":
    unittest.main()
