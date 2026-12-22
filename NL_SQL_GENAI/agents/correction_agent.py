from dataclasses import dataclass
import re

from model.llm_engine import _call_chat_llm, _extract_sql_and_explanation, detect_llm_config
from model.query_generator import _generate_with_rules


@dataclass
class CorrectionAttempt:
    """Represents a single SQL correction output prior to mandatory revalidation."""

    sql: str
    engine: str
    explanation: str = ""


class SQLCorrectionAgent:
    """Attempts controlled SQL repair on validation errors; never bypasses SQLValidationAgent."""

    name = "SQLCorrectionAgent"

    def run(self, ctx, schema_ctx, failed_sql, validation_error, attempt_number):
        mode = ctx.mode
        resolved_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()

        # Respect mode boundaries: 'neural' and 'rules' never silently switch to Ollama/LLM
        if mode in {"llm", "auto"} and resolved_llm:
            system_prompt = (
                f"You are a {ctx.dialect} SQL repair specialist.\n"
                "Fix the invalid SQL statement using ONLY tables and columns from the provided schema.\n"
                "Return ONLY JSON: {\"sql\": \"...\", \"explanation\": \"...\"}."
            )
            user_prompt = (
                f"Target Dialect: {ctx.dialect}\n\n"
                f"Database Schema:\n{schema_ctx.rich_schema}\n\n"
                f"Original User Question: {ctx.question}\n"
                f"Failed SQL: {failed_sql}\n"
                f"Validation Error: {validation_error}\n"
                f"Repair Attempt: {attempt_number}\n\n"
                "Return corrected single SQL statement as JSON."
            )
            raw_reply = _call_chat_llm(system_prompt, user_prompt, resolved_llm)
            repaired_sql, explanation = _extract_sql_and_explanation(raw_reply)
            return CorrectionAttempt(
                sql=repaired_sql,
                engine=f"CorrectionAgent ({resolved_llm.get('provider')})",
                explanation=explanation,
            )

        # Deterministic semantic/dialect repair applicable in both 'neural' and 'auto' modes
        err_low = (validation_error or "").lower()
        if "order by uses asc instead of desc" in err_low:
            repaired = re.sub(r"\bASC\b", "DESC", failed_sql, flags=re.IGNORECASE)
            if repaired != failed_sql:
                return CorrectionAttempt(
                    sql=repaired,
                    engine="CorrectionAgent (Semantic Sort Repair)",
                    explanation="Corrected ORDER BY direction from ASC to DESC to match the question.",
                )
        if "order by uses desc instead of asc" in err_low:
            repaired = re.sub(r"\bDESC\b", "ASC", failed_sql, flags=re.IGNORECASE)
            if repaired != failed_sql:
                return CorrectionAttempt(
                    sql=repaired,
                    engine="CorrectionAgent (Semantic Sort Repair)",
                    explanation="Corrected ORDER BY direction from DESC to ASC to match the question.",
                )

        # Deterministic repair from structured AI Input Understanding.
        understanding = getattr(ctx, "input_understanding", None) or {}
        if understanding.get("used_llm") and "semantic mismatch" in err_low:
            tbls = understanding.get("tables") or []
            operation = understanding.get("operation")
            assigns = understanding.get("assignments") or {}
            conds = understanding.get("conditions") or []
            if tbls:
                from database.sql_safety import quote_identifier

                def _lit(v):
                    if isinstance(v, bool):
                        return "1" if v else "0"
                    if isinstance(v, (int, float)):
                        return str(v)
                    s = str(v).strip()
                    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
                        return s
                    return "'" + s.replace("'", "''") + "'"

                where_sql = " AND ".join(
                    f"{quote_identifier(c['column'])} {c.get('operator', '=')} {_lit(c['value'])}"
                    for c in conds if c.get("column")
                )
                if operation == "UPDATE" and assigns and where_sql:
                    set_sql = ", ".join(
                        f"{quote_identifier(k)} = {_lit(v)}"
                        for k, v in assigns.items()
                    )
                    repaired = f"UPDATE {quote_identifier(tbls[0])} SET {set_sql} WHERE {where_sql}"
                    if repaired != failed_sql:
                        return CorrectionAttempt(
                            sql=repaired,
                            engine="CorrectionAgent (Semantic Understanding Repair)",
                            explanation="Aligned UPDATE SET assignments and WHERE conditions with verified input understanding.",
                        )
                if operation == "SELECT":
                    repaired = f"SELECT * FROM {quote_identifier(tbls[0])}"
                    if where_sql:
                        repaired += f" WHERE {where_sql}"
                    if repaired != failed_sql:
                        return CorrectionAttempt(
                            sql=repaired,
                            engine="CorrectionAgent (Semantic Understanding Repair)",
                            explanation="Rebuilt SELECT from verified structured intent.",
                        )
                if operation == "INSERT" and assigns:
                    columns = ", ".join(
                        quote_identifier(column) for column in assigns
                    )
                    values = ", ".join(_lit(value) for value in assigns.values())
                    repaired = (
                        f"INSERT INTO {quote_identifier(tbls[0])} "
                        f"({columns}) VALUES ({values})"
                    )
                    if repaired != failed_sql:
                        return CorrectionAttempt(
                            sql=repaired,
                            engine="CorrectionAgent (Semantic Understanding Repair)",
                            explanation="Rebuilt INSERT from verified structured intent.",
                        )
                if operation == "DELETE" and where_sql:
                    repaired = (
                        f"DELETE FROM {quote_identifier(tbls[0])} WHERE {where_sql}"
                    )
                    if repaired != failed_sql:
                        return CorrectionAttempt(
                            sql=repaired,
                            engine="CorrectionAgent (Semantic Understanding Repair)",
                            explanation="Rebuilt DELETE from verified structured intent.",
                        )

        if mode == "auto":
            repaired = _generate_with_rules(ctx.question, schema_ctx.full_schema)
            if repaired and repaired != failed_sql:
                return CorrectionAttempt(
                    sql=repaired,
                    engine="CorrectionAgent (Schema Rules)",
                    explanation="Repaired SQL using active database schema rules.",
                )

        raise ValueError(
            f"SQL validation failed ({validation_error}) and no eligible correction "
            f"backend is available for mode '{mode}'."
        )
