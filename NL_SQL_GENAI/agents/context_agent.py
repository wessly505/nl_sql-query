from dataclasses import dataclass
import re

from model.query_generator import _explicit_table_from_question


@dataclass
class ConversationResolution:
    """Resolved follow-up prompt and result metadata associated with its prior SQL."""

    question: str
    prior_where: str | None = None
    last_result_meta: dict | None = None


class ConversationContextManager:
    """Resolves follow-ups from the last executed SQL, its filters, and result metadata."""

    name = "ConversationContextManager"

    def run(self, question, schema_ctx, history=None, last_result_meta=None, is_follow_up=False):
        history = history or []
        prior_where = None
        effective_question = question

        if is_follow_up and history and schema_ctx.active_history_table:
            active_table = schema_ctx.active_history_table
            previous_sql = (history[-1].get("sql") or "").strip()
            effective_question = re.sub(
                r"\b(?:those|them|these|it|that\s+table)\b",
                active_table,
                question,
                flags=re.IGNORECASE,
            )
            if not _explicit_table_from_question(effective_question, schema_ctx.full_schema):
                effective_question = f"{effective_question.strip()} from {active_table}"

            where_match = re.search(
                r"\bWHERE\b\s+(.+?)(?=\s+(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b|$)",
                previous_sql,
                re.IGNORECASE,
            )
            if where_match and not re.search(
                r"\b(?:where|instead|reset|all\s+rows|all\s+records)\b",
                question,
                re.IGNORECASE,
            ):
                prior_where = where_match.group(1).strip()

        associated_result_meta = None
        if (
            history
            and last_result_meta
            and last_result_meta.get("sql") == history[-1].get("sql")
        ):
            associated_result_meta = last_result_meta

        return ConversationResolution(
            question=effective_question,
            prior_where=prior_where,
            last_result_meta=associated_result_meta,
        )
