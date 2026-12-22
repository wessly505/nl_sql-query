import re

from agents.anomaly_agent import AnomalyDetectionAgent
from agents.insight_agent import DataInsightAgent
from agents.visualization_agent import DataVisualizationAgent
from model.llm_engine import (
    _call_chat_llm,
    detect_llm_config,
    summarize_results_with_llm,
)


class SQLExplanationAgent:
    """Explains generated SQL clauses and query results clearly without unverified correctness claims."""

    name = "SQLExplanationAgent"

    def __init__(self, insight_agent=None, anomaly_agent=None, visualization_agent=None):
        self.insight_agent = insight_agent or DataInsightAgent()
        self.anomaly_agent = anomaly_agent or AnomalyDetectionAgent()
        self.visualization_agent = visualization_agent or DataVisualizationAgent()

    def interpret_results(self, question, sql, execution_result, llm_config=None, anomaly_config=None, user_prefs=None):
        columns = execution_result.columns
        rows = execution_result.rows
        report = self.insight_agent.analyze(question, sql, execution_result)
        execution_result.insights = report.to_dict()
        anomaly_report = self.anomaly_agent.analyze(
            question, sql, execution_result, config=anomaly_config
        )
        execution_result.anomalies = anomaly_report.to_dict()
        viz_plan = self.visualization_agent.plan(question, sql, execution_result)
        execution_result.visualization = viz_plan.to_dict()

        details = (
            f"Execution returned {len(rows)} row(s)"
            + (f" with columns: {', '.join(columns)}." if columns else ".")
        )
        if execution_result.truncated:
            details += (
                f" Only the first {execution_result.row_limit} rows were shown; "
                "additional rows were omitted."
            )
        if anomaly_report.status == "anomalies_detected":
            details += f" {anomaly_report.summary}"

        if llm_config and rows:
            summary = summarize_results_with_llm(
                question,
                sql,
                columns,
                rows,
                llm_config,
            )
            if summary:
                if report.narrative:
                    return f"{summary} {report.narrative} {details}"
                return f"{summary} {details}"
        style = getattr(user_prefs, "explanation_style", "balanced") if user_prefs else "balanced"
        level = getattr(user_prefs, "knowledge_level", "intermediate") if user_prefs else "intermediate"
        if style == "simple" or level == "beginner":
            simple_lead = f"Found {len(rows)} matching record(s)."
            if report.narrative:
                return f"{simple_lead} {report.narrative}"
            return simple_lead
        if report.narrative:
            return f"{report.narrative} {details}"
        return details

    def explain_sql(self, sql, schema=None, is_validated=False, user_prefs=None):
        stmt = (sql or "").strip().rstrip(";")
        if not stmt:
            return "No SQL statement is available to explain."

        style = getattr(user_prefs, "explanation_style", "balanced") if user_prefs else "balanced"
        level = getattr(user_prefs, "knowledge_level", "intermediate") if user_prefs else "intermediate"
        use_simple = style == "simple" or (style == "balanced" and level == "beginner")
        use_technical = style == "technical" or (style == "balanced" and level == "expert")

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
        if use_simple and (upper.startswith("SELECT ") or upper.startswith("WITH ")):
            tbl_txt = ", ".join(dict.fromkeys(tables)) if tables else "the database"
            simple_bits = [f"Looks up information from {tbl_txt}"]
            if re.search(r"\bJOIN\b", stmt, re.IGNORECASE):
                simple_bits.append("combines related records across tables")
            if where_m:
                simple_bits.append(f"filters to rows matching {where_m.group(1).strip()}")
            if group_m:
                simple_bits.append(f"summarizes totals by {group_m.group(1).strip()}")
            if order_m:
                simple_bits.append(f"sorts by {order_m.group(1).strip()}")
            if limit_m:
                simple_bits.append(f"shows up to {limit_m.group(1)} result(s)")
            summary = ", ".join(simple_bits) + "."
            if is_validated:
                summary += " Checked for safety and ready to run."
            return summary

        if use_technical:
            clause_tags = []
            if re.search(r"\bJOIN\b", stmt, re.IGNORECASE):
                clause_tags.append("JOIN")
            if re.search(r"\bWHERE\b", stmt, re.IGNORECASE):
                clause_tags.append("WHERE")
            if re.search(r"\bGROUP\s+BY\b", stmt, re.IGNORECASE):
                clause_tags.append("GROUP BY")
            if re.search(r"\bORDER\s+BY\b", stmt, re.IGNORECASE):
                clause_tags.append("ORDER BY")
            if re.search(r"\bLIMIT\b", stmt, re.IGNORECASE):
                clause_tags.append("LIMIT")
            if clause_tags:
                summary += f" Clauses: [{', '.join(clause_tags)}]."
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

        result_meta = ctx.last_result_meta or {}
        if not last_sql and not result_meta.get("forecast_summary"):
            return (
                "There is no previous SQL query in this conversation yet. "
                "Ask a database question first, or paste the SQL you want explained."
            )

        user_prefs = getattr(ctx, "user_prefs", None)
        structural = (
            self.explain_sql(last_sql, schema=ctx.schema, is_validated=True, user_prefs=user_prefs)
            if last_sql
            else ""
        )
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
            if result_meta.get("insights_narrative"):
                structural += f" Observed insights: {result_meta['insights_narrative']}"
            for item in (result_meta.get("insights_items") or [])[:3]:
                if item.get("possible_explanation"):
                    structural += f" Note: {item['possible_explanation']}"
            if result_meta.get("anomalies_summary"):
                structural += f" Potential anomalies: {result_meta['anomalies_summary']}"
            for anom in (result_meta.get("anomalies_items") or [])[:3]:
                if anom.get("reason"):
                    structural += f" Flagged record detail: {anom['reason']}"
            if result_meta.get("forecast_summary"):
                structural += f" Forecast summary: {result_meta['forecast_summary']}"
            if result_meta.get("forecast_selection_reason"):
                structural += f" Method rationale: {result_meta['forecast_selection_reason']}"
            if result_meta.get("forecast_assumptions"):
                structural += " Assumptions: " + " ".join(result_meta["forecast_assumptions"])
            if result_meta.get("forecast_limitations"):
                structural += " Limitations & uncertainty: " + " ".join(result_meta["forecast_limitations"])
            structural = structural.strip()

        resolved_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()
        if ctx.mode in {"auto", "llm"} and resolved_llm:
            style = getattr(user_prefs, "explanation_style", "balanced") if user_prefs else "balanced"
            level = getattr(user_prefs, "knowledge_level", "intermediate") if user_prefs else "intermediate"
            tone_note = (
                "Use simple, jargon-free plain English suitable for a non-technical reader."
                if (style == "simple" or level == "beginner")
                else "Include technical SQL clause and execution details suitable for an advanced user."
                if (style == "technical" or level == "expert")
                else "Keep the explanation balanced and clear."
            )
            system_prompt = (
                "Explain the SQL query and any observed result metadata accurately in 2-4 plain sentences. "
                f"{tone_note} "
                "Do not claim the query results are verified unless execution details are provided."
            )
            user_prompt = (
                f"User request: {ctx.question}\n"
                f"SQL: {last_sql}\n"
                f"Structural summary: {structural}"
            )
            return _call_chat_llm(system_prompt, user_prompt, resolved_llm).strip()
        return structural
