from dataclasses import dataclass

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
