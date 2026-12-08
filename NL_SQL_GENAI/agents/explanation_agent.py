import re

from model.llm_engine import (
    _call_chat_llm,
    detect_llm_config,
    summarize_results_with_llm,
)


class SQLExplanationAgent:
    """Explains generated SQL clauses and query results clearly without unverified correctness claims."""

    name = "SQLExplanationAgent"

    def interpret_results(self, question, sql, execution_result, llm_config=None):
        columns = execution_result.columns
        rows = execution_result.rows
        details = (
            f"Execution returned {len(rows)} row(s)"
            + (f" with columns: {', '.join(columns)}." if columns else ".")
        )
        if execution_result.truncated:
            details += (
                f" Only the first {execution_result.row_limit} rows were shown; "
                "additional rows were omitted."
            )

        if llm_config and rows:
            summary = summarize_results_with_llm(
                question,
                sql,
                columns,
                rows,
                llm_config,
            )
            if summary:
                return f"{summary} {details}"
        return details

    def explain_sql(self, sql, schema=None, is_validated=False):
        stmt = (sql or "").strip().rstrip(";")
        if not stmt:
            return "No SQL statement is available to explain."

        upper = stmt.upper()
        parts = []

        if upper.startswith("SELECT ") or upper.startswith("WITH "):
            tables = re.findall(r"\b(?:FROM|JOIN)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", stmt, re.IGNORECASE)
            if schema:
                actual_names = {table.lower(): table for table in schema}
                tables = [actual_names.get(table.lower(), table) for table in tables]
            select_m = re.match(r"^(?:WITH[\s\S]+?\)\s*)?SELECT\s+(.*?)\s+\bFROM\b", stmt, re.IGNORECASE | re.DOTALL)
            cols_desc = select_m.group(1).strip() if select_m else "*"
            if cols_desc == "*":
                parts.append("Selects all columns")
            else:
                parts.append(f"Selects {cols_desc}")
            if tables:
                parts.append(f"from {', '.join(dict.fromkeys(tables))}")
            if re.search(r"\bJOIN\b", stmt, re.IGNORECASE):
                parts.append("using a table join")
            where_m = re.search(
                r"\bWHERE\b\s+(.+?)(?=\s+(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b|$)",
                stmt,
                re.IGNORECASE | re.DOTALL,
            )
            if where_m:
                parts.append(f"filtered by {where_m.group(1).strip()}")
            group_m = re.search(r"\bGROUP\s+BY\b\s+(.+?)(?=\s+(?:HAVING|ORDER\s+BY|LIMIT)\b|$)", stmt, re.IGNORECASE)
            if group_m:
                parts.append(f"grouped by {group_m.group(1).strip()}")
            having_m = re.search(r"\bHAVING\b\s+(.+?)(?=\s+(?:ORDER\s+BY|LIMIT)\b|$)", stmt, re.IGNORECASE)
            if having_m:
                parts.append(f"with group filter {having_m.group(1).strip()}")
            order_m = re.search(r"\bORDER\s+BY\b\s+(.+?)(?=\s+\bLIMIT\b|$)", stmt, re.IGNORECASE)
            if order_m:
                parts.append(f"ordered by {order_m.group(1).strip()}")
            limit_m = re.search(r"\bLIMIT\s+(\d+)", stmt, re.IGNORECASE)
            if limit_m:
                parts.append(f"limited to {limit_m.group(1)} row(s)")

        elif upper.startswith("INSERT "):
            m = re.match(r"INSERT\s+INTO\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s*\((.*?)\)", stmt, re.IGNORECASE)
            if m:
                parts.append(f"Inserts one new row into `{m.group(1)}` setting columns ({m.group(2).strip()})")
            else:
                parts.append("Inserts a new row")
        elif upper.startswith("UPDATE "):
            m = re.match(r"UPDATE\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s+SET\s+(.*?)\s+WHERE\s+(.+)", stmt, re.IGNORECASE)
            if m:
                parts.append(f"Updates `{m.group(1)}` ({m.group(2).strip()}) where {m.group(3).strip()}")
            else:
                parts.append("Updates existing rows")
        elif upper.startswith("DELETE "):
            m = re.match(r"DELETE\s+FROM\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s+WHERE\s+(.+)", stmt, re.IGNORECASE)
            if m:
                parts.append(f"Deletes rows from `{m.group(1)}` matching {m.group(2).strip()}")
            else:
                parts.append("Deletes matching rows")
        elif upper.startswith(("CREATE TABLE", "ALTER TABLE", "DROP TABLE")):
            parts.append("Modifies database table schema (requires explicit confirmation before execution)")
        else:
            parts.append("SQL statement prepared")

        summary = "; ".join(parts) + "."
        if is_validated:
            summary += " Schema and safety checks passed (execution happens only in the app)."
        else:
            summary += " Statement has not yet been validated or executed."
        return summary

    def answer_explanation_request(self, ctx):
        """Answer an explicit user request to explain previous SQL or query results."""
        last_sql = ""
        if ctx.history:
            last_sql = (ctx.history[-1].get("sql") or "").strip()

        if not last_sql:
            return (
                "There is no previous SQL query in this conversation yet. "
                "Ask a database question first, or paste the SQL you want explained."
            )

        structural = self.explain_sql(last_sql, schema=ctx.schema, is_validated=True)
        result_meta = ctx.last_result_meta or {}
        if result_meta.get("sql") and result_meta["sql"] != last_sql:
            result_meta = {}
        if result_meta:
            row_count = result_meta.get("row_count")
            cols = result_meta.get("columns")
            if row_count is not None and cols:
                structural += f" The last execution returned {row_count} row(s) with columns: {', '.join(cols)}."
            if result_meta.get("truncated"):
                structural += (
                    f" Only the first {result_meta.get('row_limit')} rows were shown; "
                    "additional rows were omitted."
                )

        resolved_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()
        if ctx.mode in {"auto", "llm"} and resolved_llm:
            system_prompt = (
                "Explain the SQL query and any observed result metadata accurately in 2-4 plain sentences. "
                "Do not claim the query results are verified unless execution details are provided."
            )
            user_prompt = (
                f"User request: {ctx.question}\n"
                f"SQL: {last_sql}\n"
                f"Structural summary: {structural}"
            )
            return _call_chat_llm(system_prompt, user_prompt, resolved_llm).strip()
        return structural
