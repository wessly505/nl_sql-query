from dataclasses import dataclass
import re

from model.llm_engine import _call_chat_llm, detect_llm_config, generate_sql_with_llm
from model.query_generator import (
    _explicit_table_from_question,
    _generate_with_local_transformer,
    _generate_with_rules,
    _references_table,
    _unmatched_explicit_table,
)


@dataclass
class GenerationResult:
    """Structured output returned by SQLGenerationAgent."""

    sql: str
    engine: str
    explanation: str = ""
    attempts: int = 1
    used_llm: bool = False
    error: str = ""


def _resolve_follow_up_question(question, schema_ctx, history):
    """Rewrite pronoun/context-dependent follow-up prompts using active table context."""
    active_table = schema_ctx.active_history_table
    if not active_table:
        return question, None

    prev_sql = (history[-1].get("sql") or "").strip() if history else ""
    lowered = question.lower()
    # Replace pronoun references to the previous table/rows
    rewritten = re.sub(
        r"\b(?:those|them|these|it|that\s+table)\b",
        active_table,
        question,
        flags=re.IGNORECASE,
    )
    if not _explicit_table_from_question(rewritten, schema_ctx.full_schema):
        rewritten = f"{rewritten.strip()} from {active_table}"

    # Extract prior WHERE clause if follow-up refines sorting/limit/projection without a new WHERE
    prior_where = None
    m_where = re.search(
        r"\bWHERE\b\s+(.+?)(?=\s+(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b|$)",
        prev_sql,
        re.IGNORECASE,
    )
    if m_where and not re.search(r"\b(?:where|instead|reset|all\s+rows|all\s+records)\b", lowered):
        prior_where = m_where.group(1).strip()

    return rewritten, prior_where


def _merge_prior_where_if_needed(sql, prior_where, question):
    """Carry over prior WHERE filter for sort/limit/projection follow-ups lacking WHERE."""
    if not prior_where or not sql:
        return sql
    lowered_q = question.lower()
    if re.search(r"\bWHERE\b", sql, re.IGNORECASE):
        return sql
    if not re.search(r"\b(?:sort|order|limit|top\s+\d+|bottom\s+\d+|only|just|average|avg|count|sum|max|min)\b", lowered_q):
        return sql
    m_tail = re.search(r"\b(?:GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b", sql, re.IGNORECASE)
    if m_tail:
        idx = m_tail.start()
        return f"{sql[:idx].rstrip()} WHERE {prior_where} {sql[idx:].lstrip()}"
    return f"{sql.rstrip()} WHERE {prior_where}"


def _check_expected_write_verb(question, sql):
    """Ensure write/DDL requests are not silently turned into SELECT statements."""
    lowered = (question or "").lower()
    upper_sql = (sql or "").strip().upper()
    if re.search(r"\b(?:create|make|build)\s+(?:a\s+)?(?:new\s+)?table\b", lowered) and not upper_sql.startswith("CREATE "):
        raise ValueError("Expected CREATE TABLE statement.")
    if re.search(r"\b(?:add|drop|remove|rename)\s+(?:the\s+)?(?:new\s+)?column\b", lowered) and not upper_sql.startswith("ALTER "):
        raise ValueError("Expected ALTER TABLE statement.")
    if re.search(r"\b(?:drop|delete|remove)\s+(?:the\s+)?table\b", lowered) and not upper_sql.startswith("DROP "):
        raise ValueError("Expected DROP TABLE statement.")
    if re.search(r"\b(?:insert|add)\b.*\b(?:row|record|into)\b", lowered) and not upper_sql.startswith("INSERT "):
        raise ValueError("Expected INSERT statement.")
    if re.search(r"\b(?:update|change|modify)\b.*\b(?:set|where|to)\b", lowered) and not upper_sql.startswith("UPDATE "):
        raise ValueError("Expected UPDATE statement.")
    if re.search(r"\b(?:delete|remove|erase)\b", lowered) and not re.search(r"\b(?:column|table)\b", lowered) and not upper_sql.startswith("DELETE "):
        raise ValueError("Expected DELETE statement.")


class SQLGenerationAgent:
    """Generates SQL using the configured mode (Auto: Transformer-first + LLM fallback, Neural, LLM/Ollama, Rules)."""

    name = "SQLGenerationAgent"

    def run_sql_generation(self, ctx, schema_ctx, intent_result):
        mode = ctx.mode
        resolved_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()
        effective_question = ctx.question
        prior_where = None

        if intent_result.intent == "follow_up" and ctx.history:
            effective_question, prior_where = _resolve_follow_up_question(
                ctx.question, schema_ctx, ctx.history
            )

        schema_for_gen = schema_ctx.relevant_schema or schema_ctx.full_schema

        if mode == "llm":
            if not resolved_llm:
                raise ValueError(
                    "No LLM or Ollama provider configured. Select Ollama or an external LLM "
                    "provider in the sidebar, or set environment variables."
                )
            res = generate_sql_with_llm(
                question=ctx.question,
                schema=schema_for_gen,
                llm_config=resolved_llm,
                dialect=ctx.dialect,
                rich_schema=schema_ctx.rich_schema,
                history=ctx.history,
                validator=None,
                max_repairs=0,
            )
            return GenerationResult(
                sql=res["sql"],
                engine=f"LLM ({res['provider']}:{res['model']})",
                explanation=res.get("explanation", ""),
                attempts=res.get("attempts", 1),
                used_llm=True,
            )

        if mode == "neural":
            _unmatched_explicit_table(effective_question, schema_ctx.full_schema)
            sql = _generate_with_local_transformer(
                effective_question,
                schema_for_gen,
                ctx.model,
                ctx.tokenizer,
                ctx.device,
                dialect=ctx.dialect,
            )
            sql = _merge_prior_where_if_needed(sql, prior_where, ctx.question)
            expected_table = _explicit_table_from_question(effective_question, schema_ctx.full_schema)
            if expected_table and not _references_table(sql, expected_table) and not any(
                sql.upper().startswith(prefix) for prefix in ("INSERT ", "UPDATE ", "DELETE ", "CREATE ", "ALTER ", "DROP ")
            ):
                raise ValueError(
                    f"Local Transformer targeted another table instead of '{expected_table}'."
                )
            return GenerationResult(
                sql=sql,
                engine="Local PyTorch Transformer (Schema-Grounded)",
                explanation="Generated locally by the schema-conditioned PyTorch Transformer.",
                attempts=1,
                used_llm=False,
            )

        if mode == "rules":
            sql = _generate_with_rules(effective_question, schema_ctx.full_schema)
            if sql is None:
                raise ValueError(
                    "Deterministic Schema Rules could not match this request. "
                    "Switch to Auto, Local Transformer, or External LLM / Ollama."
                )
            sql = _merge_prior_where_if_needed(sql, prior_where, ctx.question)
            return GenerationResult(
                sql=sql,
                engine="Deterministic Schema Rules",
                explanation="Matched directly against active database schema rules.",
                attempts=1,
                used_llm=False,
            )

        # AUTO MODE: Local Transformer primary -> configured Ollama/LLM fallback -> Deterministic Rules
        transformer_error = None
        if ctx.model is not None and ctx.tokenizer is not None and ctx.device is not None:
            try:
                _unmatched_explicit_table(effective_question, schema_ctx.full_schema)
                sql = _generate_with_local_transformer(
                    effective_question,
                    schema_for_gen,
                    ctx.model,
                    ctx.tokenizer,
                    ctx.device,
                    dialect=ctx.dialect,
                )
                sql = _merge_prior_where_if_needed(sql, prior_where, ctx.question)
                _check_expected_write_verb(effective_question, sql)
                expected_table = _explicit_table_from_question(effective_question, schema_ctx.full_schema)
                if expected_table and sql.upper().startswith("SELECT ") and not _references_table(sql, expected_table):
                    raise ValueError(f"Transformer selected wrong table instead of '{expected_table}'.")
                return GenerationResult(
                    sql=sql,
                    engine="Local PyTorch Transformer (Primary)",
                    explanation="Generated by the schema-grounded local PyTorch Transformer.",
                    attempts=1,
                    used_llm=False,
                )
            except Exception as exc:
                transformer_error = str(exc)

        llm_error = None
        if resolved_llm:
            try:
                res = generate_sql_with_llm(
                    question=ctx.question,
                    schema=schema_for_gen,
                    llm_config=resolved_llm,
                    dialect=ctx.dialect,
                    rich_schema=schema_ctx.rich_schema,
                    history=ctx.history,
                    validator=None,
                    max_repairs=0,
                )
                note = f"Fallback after Transformer ({transformer_error})" if transformer_error else ""
                return GenerationResult(
                    sql=res["sql"],
                    engine=f"LLM Fallback ({res['provider']}:{res['model']})",
                    explanation=res.get("explanation", "") or note,
                    attempts=res.get("attempts", 1),
                    used_llm=True,
                )
            except Exception as exc:
                llm_error = str(exc)

        sql = _generate_with_rules(effective_question, schema_ctx.full_schema)
        if sql is not None:
            sql = _merge_prior_where_if_needed(sql, prior_where, ctx.question)
            return GenerationResult(
                sql=sql,
                engine="Deterministic Schema Rules (Fallback)",
                explanation="Generated via schema-grounded rules fallback.",
                attempts=1,
                used_llm=False,
            )

        details = "; ".join(msg for msg in (transformer_error, llm_error) if msg)
        raise ValueError(
            f"Unable to generate SQL for this request.{f' ({details})' if details else ''}"
        )

    def run_general_question(self, ctx):
        """Handle non-database general questions via the configured LLM/Ollama without generating SQL."""
        resolved_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()
        if not resolved_llm:
            return (
                "This appears to be a general question unrelated to querying the database, "
                "so no SQL was generated or executed. Configure Ollama or an external LLM "
                "provider in the sidebar to answer general questions."
            )

        system_prompt = (
            "You are a helpful, concise assistant. Answer the user's general question "
            "directly. Do not fabricate or execute database queries."
        )
        return _call_chat_llm(system_prompt, ctx.question, resolved_llm).strip()
