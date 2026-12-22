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
    conversation_id: str = ""
    turn_id: int | None = None
    memory_hits: dict = field(default_factory=dict)
    clarification_options: list = field(default_factory=list)
    pending_clarification: dict | None = None
    recommendations: list = field(default_factory=list)
    drill_down_suggestions: list = field(default_factory=list)
    forecast: dict | None = None
    report: dict | None = None
    optimization: dict | None = None
    personalization: dict | None = None
    input_understanding: dict | None = None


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

    def build_forecast_response(self, intent, forecast_dict, engine, logs, status="ok"):
        tbl = forecast_dict.get("target_table")
        return OrchestratorResponse(
            intent=intent,
            answer_type="forecast",
            status=status,
            sql=forecast_dict.get("sql_used", ""),
            statement_type="read" if forecast_dict.get("sql_used") else "",
            engine=engine,
            text_response=forecast_dict.get("narrative", ""),
            forecast=forecast_dict,
            validation_passed=bool(forecast_dict.get("sql_used")),
            requires_confirmation=False,
            execution_allowed=False,
            attempts=1,
            relevant_tables=[tbl] if tbl else [],
            agent_trace=list(logs),
        )

    def build_report_response(self, intent, report_obj, engine, logs, status="ok"):
        report_dict = report_obj.to_dict() if hasattr(report_obj, "to_dict") else dict(report_obj or {})
        if hasattr(report_obj, "pdf_bytes"):
            report_dict["pdf_bytes"] = report_obj.pdf_bytes
            report_dict["xlsx_bytes"] = report_obj.xlsx_bytes
            report_dict["chart_png_bytes"] = report_obj.chart_png_bytes
        summary_text = report_dict.get("summary") or report_dict.get("error_message") or "Report generated."
        return OrchestratorResponse(
            intent=intent,
            answer_type="report",
            status=status,
            sql=report_dict.get("sql_used", ""),
            statement_type="read" if report_dict.get("sql_used") else "",
            engine=engine,
            text_response=summary_text,
            report=report_dict,
            validation_passed=bool(report_dict.get("sql_used")) and report_dict.get("status") == "ok",
            requires_confirmation=False,
            execution_allowed=report_dict.get("status") == "ok",
            attempts=1,
            agent_trace=list(logs),
        )

    def build_clarification_or_error(
        self,
        intent,
        message,
        answer_type,
        status,
        engine,
        logs,
        clarification_options=None,
        pending_clarification=None,
    ):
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
            clarification_options=list(clarification_options or []),
            pending_clarification=pending_clarification,
        )
