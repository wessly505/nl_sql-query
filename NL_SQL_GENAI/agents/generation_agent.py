from dataclasses import dataclass
import re

from agents.context_agent import parse_sql_state
from model.llm_engine import _call_chat_llm, detect_llm_config, generate_sql_with_llm
from model.query_generator import (
    _explicit_table_from_question,
    _generate_with_local_transformer,
    _generate_with_rules,
    _insert_sql,
    _old_to_new_update_sql,
    _references_table,
    _unmatched_explicit_table,
    has_spelled_number_comparison,
)


_DATABASE_KNOWLEDGE_CUES = re.compile(
    r"\b(?:sql|database|dbms|rdbms|relational|no[ -]?sql|normalization|"
    r"primary\s+keys?|foreign\s+keys?|indexes?|indexing|acid|transactions?|"
    r"joins?|schema|schemas|table|tables|row|rows|query|queries|where|having|"
    r"group\s+by|aggregate\s+functions?|null|missing\s+values?|ddl|dml|"
    r"parameterized\s+queries?)\b",
    re.IGNORECASE,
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


def _preserve_follow_up_clauses(candidate_sql, ctx):
    """Ensure follow-up SQL retains preserved JOIN/GROUP BY/ORDER BY/LIMIT/WHERE clauses."""
    resolved_sql = getattr(ctx, "resolved_follow_up_sql", None)
    if not resolved_sql:
        return candidate_sql, False
    cand_state = parse_sql_state(candidate_sql)
    target_state = parse_sql_state(resolved_sql)
    if cand_state is None or target_state is None:
        return resolved_sql, True

    preserved_ok = (
        cand_state.limit == target_state.limit
        and bool(cand_state.group_by) == bool(target_state.group_by)
        and bool(cand_state.order_by) == bool(target_state.order_by)
        and len(cand_state.tables) >= len(target_state.tables)
        and len(cand_state.where_conditions) >= len(target_state.where_conditions)
    )
    if preserved_ok:
        return candidate_sql, False
    return resolved_sql, True


def _build_llm_follow_up_context(ctx, memory_text):
    parts = [memory_text] if memory_text else []
    if getattr(ctx, "follow_up_base_sql", ""):
        parts.append(
            "Active Follow-Up Context:\n"
            f"- Previous SQL: {ctx.follow_up_base_sql}\n"
            f"- Resolved Standalone Request: {ctx.effective_question or ctx.question}\n"
            + (f"- Modification Summary: {ctx.follow_up_summary}\n" if ctx.follow_up_summary else "")
            + "- Preserve all unrelated filters, joins, grouping, and sorting from Previous SQL."
        )
    return "\n\n".join(p for p in parts if p)


def _build_transformer_input(ctx, effective_question):
    """Compose original, normalized, structured, and relevant follow-up context."""
    understanding = getattr(ctx, "input_understanding", None) or {}
    original_question = understanding.get("original_question") or ctx.question
    parts = [f"Original user input: {original_question}"]
    if effective_question and effective_question != original_question:
        parts.append(f"AI-normalized instruction: {effective_question}")
    if understanding:
        structured_parts = []
        operation = understanding.get("operation")
        table = understanding.get("table") or (
            understanding.get("tables") or [None]
        )[0]
        if operation:
            structured_parts.append(f"operation {operation}")
        if table:
            structured_parts.append(f"table {table}")
        assignments = understanding.get("assignments") or {}
        if assignments:
            structured_parts.append(
                "assignments "
                + ", ".join(f"{col}={value}" for col, value in assignments.items())
            )
        conditions = understanding.get("conditions") or []
        if conditions:
            structured_parts.append(
                "conditions "
                + ", ".join(
                    f"{item.get('column')} {item.get('operator', '=')} {item.get('value')}"
                    for item in conditions
                    if isinstance(item, dict)
                )
            )
        if structured_parts:
            parts.append("Structured intent: " + "; ".join(structured_parts))
    memory_text = getattr(ctx.memory_context, "prompt_context_text", None)
    relevant_context = (
        _build_llm_follow_up_context(ctx, memory_text)
        if getattr(ctx, "follow_up_base_sql", "")
        else ""
    )
    if relevant_context:
        parts.append(f"Relevant conversation context:\n{relevant_context}")
    return "\n".join(parts)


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


def _generate_local_database_answer(ctx):
    if not _DATABASE_KNOWLEDGE_CUES.search(ctx.question):
        return (
            "The offline model is trained for SQL and database topics. "
            "Ask a database-related question or switch to Auto / External LLM."
        )
    if ctx.model is None or ctx.tokenizer is None or ctx.device is None:
        raise ValueError(
            "The local Transformer is not loaded. Run `python main.py train` first."
        )

    import torch

    source_ids = ctx.tokenizer.encode(
        f"task database_qa question {ctx.question.strip()}"
    )
    source_tensor = torch.tensor([source_ids], device=ctx.device)
    generated = ctx.model.generate(
        source_tensor,
        sos_id=ctx.tokenizer.word_to_id.get("<SOS>", 2),
        eos_id=ctx.tokenizer.word_to_id.get("<EOS>", 3),
        max_len=120,
        beam_size=3,
    )
    answer = ctx.tokenizer.decode(generated.cpu().tolist()).strip()
    if not answer or re.search(r"<unk>", answer, re.IGNORECASE):
        raise ValueError("The local Transformer could not produce a readable answer.")
    if re.match(r"\s*(?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\b", answer, re.IGNORECASE):
        raise ValueError("The local Transformer generated SQL for a database concept question.")

    answer = answer[0].upper() + answer[1:]
    if answer[-1] not in ".!?":
        answer += "."
    return answer


class SQLGenerationAgent:
    """Generates explicit inserts from schema and other SQL via the configured mode."""

    name = "SQLGenerationAgent"

    def run_sql_generation(self, ctx, schema_ctx):
        mode = ctx.mode
        resolved_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()
        effective_question = ctx.effective_question or ctx.question
        prior_where = ctx.prior_where

        schema_for_gen = schema_ctx.relevant_schema or schema_ctx.full_schema

        sql = _old_to_new_update_sql(effective_question, schema_for_gen)
        if sql is not None:
            return GenerationResult(
                sql=sql,
                engine="Deterministic Schema Rules",
                explanation="Mapped the old and new values to the active schema.",
                attempts=1,
                used_llm=False,
            )

        if has_spelled_number_comparison(effective_question):
            sql = _generate_with_rules(effective_question, schema_for_gen, dialect=ctx.dialect)
            if sql is None:
                raise ValueError(
                    "Could not safely interpret the written-out number in this filter."
                )
            return GenerationResult(
                sql=sql,
                engine="Deterministic Schema Rules",
                explanation="Parsed the written-out numeric filter against the active schema.",
                attempts=1,
                used_llm=False,
            )

        if re.search(r"\binsert\b", effective_question, re.IGNORECASE) or (
            re.search(r"\badd\b", effective_question, re.IGNORECASE)
            and re.search(
                r"\b(?:row|record|values?|data|details)\b",
                effective_question,
                re.IGNORECASE,
            )
        ):
            table_metadata = ctx.table_metadata
            if table_metadata is None and ctx.adapter is not None:
                table_metadata = ctx.adapter.get_table_metadata()
            sql = _insert_sql(
                effective_question,
                schema_for_gen,
                table_metadata=table_metadata,
            )
            if sql is not None:
                return GenerationResult(
                    sql=sql,
                    engine="Deterministic Schema Rules",
                    explanation="Mapped insert values to the active schema in column order.",
                    attempts=1,
                    used_llm=False,
                )

        memory_text = _build_llm_follow_up_context(
            ctx, getattr(ctx.memory_context, "prompt_context_text", None)
        )
        transformer_input = _build_transformer_input(ctx, effective_question)

        if mode == "llm":
            if not resolved_llm:
                raise ValueError(
                    "No LLM or Ollama provider configured. Select Ollama or an external LLM "
                    "provider in the sidebar, or set environment variables."
                )
            res = generate_sql_with_llm(
                question=effective_question,
                schema=schema_for_gen,
                llm_config=resolved_llm,
                dialect=ctx.dialect,
                rich_schema=schema_ctx.rich_schema,
                history=ctx.history,
                validator=None,
                max_repairs=0,
                memory_context_text=memory_text,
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
            t_meta = None
            s_vals = None
            if ctx.adapter is not None:
                try:
                    t_meta = ctx.adapter.get_table_metadata()
                except Exception:
                    t_meta = None
                try:
                    s_vals = ctx.adapter.get_sample_values(max_values=10)
                except Exception:
                    s_vals = None
            sql = _generate_with_local_transformer(
                transformer_input,
                schema_for_gen,
                ctx.model,
                ctx.tokenizer,
                ctx.device,
                dialect=ctx.dialect,
                table_metadata=t_meta,
                foreign_keys=schema_ctx.foreign_keys,
                sample_values=s_vals,
                structured_intent=ctx.input_understanding,
            )
            sql = _merge_prior_where_if_needed(sql, prior_where, ctx.question)
            sql, patched = _preserve_follow_up_clauses(sql, ctx)
            expected_table = _explicit_table_from_question(effective_question, schema_ctx.full_schema)
            if not patched and expected_table and not _references_table(sql, expected_table) and not any(
                sql.upper().startswith(prefix) for prefix in ("INSERT ", "UPDATE ", "DELETE ", "CREATE ", "ALTER ", "DROP ")
            ):
                raise ValueError(
                    f"Local Transformer targeted another table instead of '{expected_table}'."
                )
            return GenerationResult(
                sql=sql,
                engine="Local PyTorch Transformer (Schema-Grounded)",
                explanation=(
                    f"Generated by Local PyTorch Transformer with follow-up context ({ctx.follow_up_summary})."
                    if patched and ctx.follow_up_summary
                    else "Generated locally by the schema-conditioned PyTorch Transformer."
                ),
                attempts=1,
                used_llm=False,
            )

        if mode == "rules":
            sql = getattr(ctx, "resolved_follow_up_sql", None) or _generate_with_rules(
                effective_question, schema_ctx.full_schema, dialect=ctx.dialect
            )
            if sql is None:
                raise ValueError(
                    "Deterministic Schema Rules could not match this request. "
                    "Switch to Auto, Local Transformer, or External LLM / Ollama."
                )
            sql = _merge_prior_where_if_needed(sql, prior_where, ctx.question)
            return GenerationResult(
                sql=sql,
                engine="Deterministic Schema Rules",
                explanation=ctx.follow_up_summary or "Matched directly against active database schema rules.",
                attempts=1,
                used_llm=False,
            )

        # AUTO MODE: Local Transformer primary -> configured Ollama/LLM fallback -> Deterministic Rules
        transformer_error = None
        if ctx.model is not None and ctx.tokenizer is not None and ctx.device is not None:
            try:
                _unmatched_explicit_table(effective_question, schema_ctx.full_schema)
                t_meta = None
                s_vals = None
                if ctx.adapter is not None:
                    try:
                        t_meta = ctx.adapter.get_table_metadata()
                    except Exception:
                        t_meta = None
                    try:
                        s_vals = ctx.adapter.get_sample_values(max_values=10)
                    except Exception:
                        s_vals = None
                sql = _generate_with_local_transformer(
                    transformer_input,
                    schema_for_gen,
                    ctx.model,
                    ctx.tokenizer,
                    ctx.device,
                    dialect=ctx.dialect,
                    table_metadata=t_meta,
                    foreign_keys=schema_ctx.foreign_keys,
                    sample_values=s_vals,
                    structured_intent=ctx.input_understanding,
                )
                sql = _merge_prior_where_if_needed(sql, prior_where, ctx.question)
                sql, patched = _preserve_follow_up_clauses(sql, ctx)
                _check_expected_write_verb(effective_question, sql)
                expected_table = _explicit_table_from_question(effective_question, schema_ctx.full_schema)
                if not patched and expected_table and sql.upper().startswith("SELECT ") and not _references_table(sql, expected_table):
                    raise ValueError(f"Transformer selected wrong table instead of '{expected_table}'.")
                return GenerationResult(
                    sql=sql,
                    engine="Local PyTorch Transformer (Primary)",
                    explanation=(
                        f"Generated by Local PyTorch Transformer with follow-up context ({ctx.follow_up_summary})."
                        if patched and ctx.follow_up_summary
                        else "Generated by the schema-grounded local PyTorch Transformer."
                    ),
                    attempts=1,
                    used_llm=False,
                )
            except Exception as exc:
                transformer_error = str(exc)

        llm_error = None
        if resolved_llm:
            try:
                res = generate_sql_with_llm(
                    question=effective_question,
                    schema=schema_for_gen,
                    llm_config=resolved_llm,
                    dialect=ctx.dialect,
                    rich_schema=schema_ctx.rich_schema,
                    history=ctx.history,
                    validator=None,
                    max_repairs=0,
                    memory_context_text=memory_text,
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

        sql = getattr(ctx, "resolved_follow_up_sql", None) or _generate_with_rules(
            effective_question, schema_ctx.full_schema, dialect=ctx.dialect
        )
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
        """Answer supported database questions without creating executable SQL."""
        if ctx.mode == "neural":
            return _generate_local_database_answer(ctx)

        resolved_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()
        if not resolved_llm:
            return (
                "This appears to be a general question unrelated to querying the database, "
                "so no SQL was generated or executed. Configure Ollama or an external LLM "
                "provider in the sidebar to answer general questions."
            )

        memory_text = getattr(ctx.memory_context, "prompt_context_text", "") if ctx.memory_context else ""
        system_prompt = (
            "You are a helpful, concise assistant. Answer the user's general question "
            "directly. Do not fabricate or execute database queries."
        )
        prompt_text = f"{memory_text}\n\nUser Question: {ctx.question}" if memory_text else ctx.question
        return _call_chat_llm(system_prompt, prompt_text, resolved_llm).strip()
