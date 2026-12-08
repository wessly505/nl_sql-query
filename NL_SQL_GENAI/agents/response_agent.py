from dataclasses import dataclass, field

from agents.execution_agent import QueryExecutionResult


@dataclass
class OrchestratorResponse:
    """Unified output returned by ResponseAgent / AgentOrchestrator to the UI."""

    intent: str
    answer_type: str  # sql | text | clarification | error
    status: str  # ok | rejected | needs_clarification | error
    sql: str = ""
    statement_type: str = ""  # read | write | ddl | ""
    engine: str = ""
    explanation: str = ""
    text_response: str = ""
    validation_passed: bool = False
    requires_confirmation: bool = False
    execution_allowed: bool = False
    attempts: int = 0
    relevant_tables: list = field(default_factory=list)
    agent_trace: list = field(default_factory=list)
    execution_result: QueryExecutionResult | int | None = None


class ResponseAgent:
    """Combines outputs from upstream agents into a safe, UI-ready response."""

    name = "ResponseAgent"

    def build_sql_response(
        self,
        intent,
        sql,
        statement_type,
        engine,
        explanation,
        validation_passed,
        requires_confirmation,
        attempts,
        relevant_tables,
        logs,
    ):
        return OrchestratorResponse(
            intent=intent,
            answer_type="sql",
            status="ok" if validation_passed else "rejected",
            sql=sql,
            statement_type=statement_type,
            engine=engine,
            explanation=explanation,
            validation_passed=validation_passed,
            requires_confirmation=requires_confirmation,
            execution_allowed=False,
            attempts=attempts,
            relevant_tables=relevant_tables,
            agent_trace=list(logs),
        )

    def build_text_response(self, intent, text, engine, logs, status="ok"):
        return OrchestratorResponse(
            intent=intent,
            answer_type="text",
            status=status,
            engine=engine,
            text_response=text,
            validation_passed=False,
            requires_confirmation=False,
            execution_allowed=False,
            attempts=1,
            agent_trace=list(logs),
        )

    def build_clarification_or_error(self, intent, message, answer_type, status, engine, logs):
        return OrchestratorResponse(
            intent=intent,
            answer_type=answer_type,
            status=status,
            engine=engine,
            text_response=message,
            validation_passed=False,
            requires_confirmation=False,
            execution_allowed=False,
            attempts=0,
            agent_trace=list(logs),
        )
