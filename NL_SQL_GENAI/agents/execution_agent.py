from dataclasses import dataclass

from agents.validation_agent import SQLValidationAgent


@dataclass
class QueryExecutionResult:
    """Bounded result set returned after an approved read-only query."""

    columns: list
    rows: list
    truncated: bool
    row_limit: int
    summary: str = ""
    summary_error: str = ""
    insights: dict | None = None
    anomalies: dict | None = None
    visualization: dict | None = None


class SQLExecutionAgent:
    """Executes only explicitly approved, validated, read-only SQL."""

    name = "SQLExecutionAgent"
    MAX_ROWS = 500

    def __init__(self, validation_agent=None):
        self.validation_agent = validation_agent or SQLValidationAgent()

    def run(self, sql, adapter, approved=False, row_limit=MAX_ROWS, auth_ctx=None, rbac_manager=None):
        if approved is not True:
            raise PermissionError("User approval is required before SQL execution.")
        if not isinstance(row_limit, int) or isinstance(row_limit, bool):
            raise ValueError("The result row limit must be an integer.")
        if not 1 <= row_limit <= self.MAX_ROWS:
            raise ValueError(f"The result row limit must be between 1 and {self.MAX_ROWS}.")

        schema = adapter.get_schema()
        if auth_ctx is not None:
            from database.rbac import authorize_sql

            allowed, auth_err, _, tables = authorize_sql(sql, auth_ctx, full_schema=schema)
            if not allowed:
                if rbac_manager is not None:
                    rbac_manager.log_audit(
                        username=auth_ctx.username,
                        role=auth_ctx.role,
                        action="ACCESS_DENIED",
                        outcome="denied",
                        table_names=tables,
                        sql_preview=sql,
                        detail=auth_err,
                    )
                raise PermissionError(auth_err)

        validation = self.validation_agent.run(
            sql,
            schema,
            adapter=adapter,
            auth_ctx=auth_ctx,
            rbac_manager=rbac_manager,
        )
        if not validation.is_valid or validation.statement_type != "read":
            detail = validation.error_message or "Only validated read-only SELECT queries can run."
            raise ValueError(f"SQL execution blocked: {detail}")

        columns, rows, truncated = adapter.execute_query_limited(
            validation.sql,
            max_rows=row_limit,
        )
        if auth_ctx is not None and rbac_manager is not None:
            from database.rbac import _extract_sql_operation_and_tables

            _, tables = _extract_sql_operation_and_tables(validation.sql, full_schema=schema)
            rbac_manager.log_audit(
                username=auth_ctx.username,
                role=auth_ctx.role,
                action="QUERY_EXECUTED",
                outcome="allowed",
                table_names=tables,
                sql_preview=validation.sql,
                detail=f"Returned {len(rows)} row(s).",
            )
        return QueryExecutionResult(
            columns=columns,
            rows=rows,
            truncated=truncated,
            row_limit=row_limit,
        )

    def run_write(
        self,
        sql,
        adapter,
        approved=False,
        write_enabled=False,
        destructive_confirmed=False,
        auth_ctx=None,
        rbac_manager=None,
    ):
        if approved is not True:
            raise PermissionError("User approval is required before SQL execution.")
        if write_enabled is not True:
            raise PermissionError("Write operations are disabled.")

        schema = adapter.get_schema()
        if auth_ctx is not None:
            from database.rbac import authorize_sql

            allowed, auth_err, _, tables = authorize_sql(sql, auth_ctx, full_schema=schema)
            if not allowed:
                if rbac_manager is not None:
                    rbac_manager.log_audit(
                        username=auth_ctx.username,
                        role=auth_ctx.role,
                        action="ACCESS_DENIED",
                        outcome="denied",
                        table_names=tables,
                        sql_preview=sql,
                        detail=auth_err,
                    )
                raise PermissionError(auth_err)

        validation = self.validation_agent.run(
            sql,
            schema,
            adapter=adapter,
            auth_ctx=auth_ctx,
            rbac_manager=rbac_manager,
        )
        if not validation.is_valid or validation.statement_type not in {"write", "ddl"}:
            detail = validation.error_message or "Only validated write or DDL statements can run."
            raise ValueError(f"SQL execution blocked: {detail}")

        operation, matched_rows = adapter.preview_generated_write(validation.sql, schema)
        operation_type = operation["operation"]
        if operation_type == "UPDATE" and matched_rows == 0:
            raise ValueError("SQL execution blocked: the UPDATE matches no rows.")
        if operation_type == "DELETE" and matched_rows != 1:
            raise ValueError("SQL execution blocked: DELETE must match exactly one row.")
        if operation_type in {"DROP_TABLE", "DROP_COLUMN"} and destructive_confirmed is not True:
            raise PermissionError("Explicit destructive-operation confirmation is required.")

        affected = adapter.execute_generated_write(operation)
        if auth_ctx is not None and rbac_manager is not None:
            rbac_manager.log_audit(
                username=auth_ctx.username,
                role=auth_ctx.role,
                action="DDL_EXECUTED" if validation.statement_type == "ddl" else "WRITE_EXECUTED",
                outcome="allowed",
                table_names=[operation.get("table", "")],
                sql_preview=validation.sql,
                detail=f"operation={operation_type}, affected={affected}",
            )
        return affected
