from dataclasses import dataclass, field
import re

from database.sql_safety import quote_identifier
from model.query_generator import (
    _column_aliases,
    _explicit_table_from_question,
    _find_column,
    _literal,
    _mentioned_columns,
    _where_clause,
)


@dataclass
class SQLQueryState:
    """Parsed clauses of a SELECT query for clause-level follow-up preservation."""

    distinct: bool
    select_expr: str
    from_expr: str
    tables: list = field(default_factory=list)
    where_conditions: list = field(default_factory=list)
    group_by: str | None = None
    having: str | None = None
    order_by: str | None = None
    limit: int | None = None


@dataclass
class ConversationResolution:
    """Resolved follow-up prompt, patched SQL state, and clarification signal."""

    question: str
    prior_where: str | None = None
    last_result_meta: dict | None = None
    memory_prompt_context: str = ""
    base_sql: str = ""
    resolved_sql: str | None = None
    needs_clarification: bool = False
    clarification_message: str = ""
    preserved_summary: str = ""


def _split_top_level_and(where_expr):
    """Split a WHERE clause on top-level AND while respecting BETWEEN ... AND ..., quotes, and parens."""
    tokens = []
    start = 0
    depth = 0
    in_quote = False
    i = 0
    text = where_expr.strip()
    lowered = text.lower()
    in_between = False

    while i < len(text):
        ch = text[i]
        if ch == "'":
            if in_quote and i + 1 < len(text) and text[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif depth == 0:
                if lowered[i:].startswith("between") and (i == 0 or not lowered[i - 1].isalnum()):
                    in_between = True
                elif re.match(r"\s+and\s+", lowered[i:]):
                    if in_between:
                        in_between = False
                    else:
                        part = text[start:i].strip()
                        if part:
                            tokens.append(part)
                        m = re.match(r"\s+and\s+", lowered[i:])
                        i += m.end()
                        start = i
                        continue
        i += 1
    tail = text[start:].strip()
    if tail:
        tokens.append(tail)
    return tokens


def parse_sql_state(sql):
    """Parse a SELECT query into structured clauses for selective follow-up updates."""
    text = (sql or "").strip().rstrip(";").strip()
    if not text or not re.match(r"^SELECT\b", text, re.IGNORECASE):
        return None

    distinct = bool(re.match(r"^SELECT\s+DISTINCT\b", text, re.IGNORECASE))
    m_sel = re.match(
        r"^SELECT\s+(?:DISTINCT\s+)?(.*?)\s+\bFROM\b\s+(.*)$",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not m_sel:
        return None
    select_expr = m_sel.group(1).strip()
    rest = m_sel.group(2).strip()

    # Locate top-level clause boundaries
    clause_regex = re.compile(
        r"\b(WHERE|GROUP\s+BY|HAVING|ORDER\s+BY|LIMIT)\b",
        re.IGNORECASE,
    )
    depth = 0
    in_quote = False
    boundaries = []
    i = 0
    while i < len(rest):
        ch = rest[i]
        if ch == "'":
            if in_quote and i + 1 < len(rest) and rest[i + 1] == "'":
                i += 2
                continue
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif depth == 0:
                m = clause_regex.match(rest, i)
                if m and (i == 0 or rest[i - 1].isspace()):
                    boundaries.append((m.start(), m.end(), re.sub(r"\s+", " ", m.group(1).upper())))
                    i = m.end()
                    continue
        i += 1

    from_end = boundaries[0][0] if boundaries else len(rest)
    from_expr = rest[:from_end].strip()
    tables = re.findall(
        r"(?:^|\bJOIN\s+)`?([A-Za-z_][A-Za-z0-9_]*)`?",
        from_expr,
        re.IGNORECASE,
    )

    clauses = {}
    for idx, (start, end, name) in enumerate(boundaries):
        next_start = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(rest)
        clauses[name] = rest[end:next_start].strip()

    where_conditions = _split_top_level_and(clauses["WHERE"]) if "WHERE" in clauses else []
    limit_val = None
    if "LIMIT" in clauses:
        m_lim = re.match(r"(\d+)", clauses["LIMIT"])
        if m_lim:
            limit_val = int(m_lim.group(1))

    return SQLQueryState(
        distinct=distinct,
        select_expr=select_expr,
        from_expr=from_expr,
        tables=list(dict.fromkeys(tables)),
        where_conditions=where_conditions,
        group_by=clauses.get("GROUP BY"),
        having=clauses.get("HAVING"),
        order_by=clauses.get("ORDER BY"),
        limit=limit_val,
    )


def build_sql_from_state(state):
    """Reassemble a SQLQueryState into a clean SQL SELECT statement."""
    prefix = "SELECT DISTINCT" if state.distinct else "SELECT"
    parts = [f"{prefix} {state.select_expr} FROM {state.from_expr}"]
    if state.where_conditions:
        parts.append("WHERE " + " AND ".join(state.where_conditions))
    if state.group_by:
        parts.append(f"GROUP BY {state.group_by}")
    if state.having:
        parts.append(f"HAVING {state.having}")
    if state.order_by:
        parts.append(f"ORDER BY {state.order_by}")
    if state.limit is not None:
        parts.append(f"LIMIT {state.limit}")
    return " ".join(parts)


def _condition_column(condition_sql):
    m = re.match(
        r"^(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s*(?:(?:BETWEEN|IN|LIKE|IS)\b|>=|<=|<>|!=|=|>|<)",
        condition_sql.strip(),
        re.IGNORECASE,
    )
    if m:
        return (m.group(1), m.group(2).lower())
    return (None, None)


def _replace_or_add_condition(conditions, table, col, new_cond, replace_same_col=True):
    updated = list(conditions)
    target_lower = col.lower()
    if replace_same_col:
        filtered = [c for c in updated if _condition_column(c)[1] != target_lower]
    else:
        filtered = updated
    filtered.append(new_cond)
    return filtered


def _qualify_column(col, state):
    if len(state.tables) > 1 and state.tables:
        return None  # Caller qualifies with owning table
    return quote_identifier(col)


def _find_owning_table_and_column(col_name, state, full_schema):
    for tbl in state.tables:
        if tbl in full_schema:
            for c in full_schema[tbl]:
                if c.lower() == col_name.lower():
                    return tbl, c
    return (state.tables[0] if state.tables else None), col_name


def _format_col_ref(table, col, state):
    if len(state.tables) > 1 and table:
        return f"{quote_identifier(table)}.{quote_identifier(col)}"
    return quote_identifier(col)


def _find_date_column(state, full_schema, adapter=None):
    metadata = {}
    if adapter is not None:
        try:
            metadata = adapter.get_table_metadata()
        except Exception:
            metadata = {}

    for tbl in state.tables:
        for col_meta in metadata.get(tbl, []):
            if any(dt in col_meta.get("data_type", "").lower() for dt in ("date", "time", "timestamp")):
                return tbl, col_meta["name"]
        for col in full_schema.get(tbl, []):
            if re.search(r"(?:date|_at|timestamp|time|month|year)$|\bdate\b", col, re.IGNORECASE):
                return tbl, col
    return None, None


def _build_time_period_condition(col_ref, period_text, dialect):
    lowered = period_text.lower()
    is_mysql = dialect.lower() == "mysql"

    if "last month" in lowered or "past month" in lowered:
        if is_mysql:
            return (
                f"{col_ref} >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 1 MONTH), '%Y-%m-01') "
                f"AND {col_ref} < DATE_FORMAT(CURDATE(), '%Y-%m-01')"
            )
        return (
            f"{col_ref} >= DATE('now', 'start of month', '-1 month') "
            f"AND {col_ref} < DATE('now', 'start of month')"
        )
    if "this month" in lowered:
        if is_mysql:
            return f"{col_ref} >= DATE_FORMAT(CURDATE(), '%Y-%m-01')"
        return f"{col_ref} >= DATE('now', 'start of month')"
    if "last year" in lowered or "past year" in lowered:
        if is_mysql:
            return (
                f"{col_ref} >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 1 YEAR), '%Y-01-01') "
                f"AND {col_ref} < DATE_FORMAT(CURDATE(), '%Y-01-01')"
            )
        return (
            f"{col_ref} >= DATE('now', 'start of year', '-1 year') "
            f"AND {col_ref} < DATE('now', 'start of year')"
        )
    if "this year" in lowered:
        if is_mysql:
            return f"{col_ref} >= DATE_FORMAT(CURDATE(), '%Y-01-01')"
        return f"{col_ref} >= DATE('now', 'start of year')"
    if "yesterday" in lowered:
        if is_mysql:
            return f"DATE({col_ref}) = DATE_SUB(CURDATE(), INTERVAL 1 DAY)"
        return f"DATE({col_ref}) = DATE('now', '-1 day')"
    if "today" in lowered:
        if is_mysql:
            return f"DATE({col_ref}) = CURDATE()"
        return f"DATE({col_ref}) = DATE('now')"
    return None


def _resolve_entity_filter_column(raw_value, state, full_schema, adapter=None):
    """Identify which column in the active tables matches an elliptical filter value like 'Chennai'."""
    candidate_tables = [t for t in state.tables if t in full_schema]
    if not candidate_tables:
        return None, None

    # 1. Check live sample values in DB if adapter is available (exact match)
    if adapter is not None:
        try:
            samples = adapter.get_sample_values(max_values=12)
            for tbl in candidate_tables:
                for col, vals in samples.get(tbl, {}).items():
                    if any(str(v).lower() == raw_value.lower() for v in vals):
                        return tbl, col
        except Exception:
            pass

    # 2. If the prior query already filtered a categorical/location column, swap that column
    for cond in state.where_conditions:
        tbl_ref, col_l = _condition_column(cond)
        if col_l and col_l in {"city", "town", "location", "country", "state", "department", "category", "ward", "status", "genre"}:
            owner_tbl, actual_col = _find_owning_table_and_column(col_l, state, full_schema)
            if owner_tbl and actual_col:
                return owner_tbl, actual_col

    # 3. Semantic fallback (city/location/department/category/status/ward)
    for semantic in ("city", "location", "country", "state", "department", "category", "ward", "status", "genre"):
        for tbl in candidate_tables:
            for col in full_schema[tbl]:
                if col.lower() == semantic:
                    return tbl, col

    return None, None


class ConversationContextManager:
    """Resolves context-dependent follow-up questions while preserving prior SQL entities and clauses."""

    name = "ConversationContextManager"

    def run(
        self,
        question,
        schema_ctx,
        history=None,
        last_result_meta=None,
        is_follow_up=False,
        memory_context=None,
        dialect="MySQL",
        adapter=None,
    ):
        history = history or []
        prior_where = None
        effective_question = question
        base_sql = ""
        resolved_sql = None
        needs_clarification = False
        clarification_message = ""
        preserved_summary = ""

        associated_result_meta = None
        candidate_meta = last_result_meta
        if candidate_meta is None and memory_context is not None:
            candidate_meta = getattr(memory_context, "last_result_meta", None)

        if (
            history
            and candidate_meta
            and (
                not candidate_meta.get("sql")
                or candidate_meta.get("sql") == history[-1].get("sql")
            )
        ):
            associated_result_meta = candidate_meta

        memory_prompt_context = (
            getattr(memory_context, "prompt_context_text", "")
            if memory_context is not None
            else ""
        )

        if is_follow_up:
            if not history or not (history[-1].get("sql") or "").strip():
                return ConversationResolution(
                    question=question,
                    last_result_meta=associated_result_meta,
                    memory_prompt_context=memory_prompt_context,
                    needs_clarification=True,
                    clarification_message=(
                        "There is no previous SQL query in this conversation to refine. "
                        "Please specify the table, columns, or conditions you want."
                    ),
                )

            base_sql = (history[-1].get("sql") or "").strip()
            prior_q = (history[-1].get("question") or "").strip()
            state = parse_sql_state(base_sql)
            active_table = schema_ctx.active_history_table or (state.tables[0] if state and state.tables else None)

            if state and state.where_conditions and not re.search(
                r"\b(?:reset|all\s+rows|all\s+records)\b",
                question,
                re.IGNORECASE,
            ):
                prior_where = " AND ".join(state.where_conditions)

            # Rewrite pronouns for standalone understanding
            effective_question = re.sub(
                r"\b(?:those|them|these|it|that\s+table)\b",
                active_table or "records",
                question,
                flags=re.IGNORECASE,
            )
            if active_table and not _explicit_table_from_question(effective_question, schema_ctx.full_schema):
                effective_question = f"{effective_question.strip()} (continuing previous query on {active_table}: {prior_q})"

            if state is not None:
                from agents.exploration_agent import ConversationalExplorationAgent

                exp_res = ConversationalExplorationAgent().resolve_step(
                    question=question,
                    base_sql=base_sql,
                    full_schema=schema_ctx.full_schema,
                    foreign_keys=schema_ctx.foreign_keys,
                    last_result_meta=associated_result_meta,
                    history=history,
                    dialect=dialect,
                    adapter=adapter,
                )
                if exp_res.resolved_sql:
                    resolved_sql = exp_res.resolved_sql
                    effective_question = exp_res.resolved_question or effective_question
                    preserved_summary = exp_res.summary or preserved_summary
                else:
                    resolved_sql, effective_question, needs_clarification, clarification_message, preserved_summary = (
                        self._apply_sql_follow_up_delta(
                            question=question,
                            prior_q=prior_q,
                            state=state,
                            full_schema=schema_ctx.full_schema,
                            foreign_keys=schema_ctx.foreign_keys,
                            dialect=dialect,
                            adapter=adapter,
                        )
                    )

        return ConversationResolution(
            question=effective_question,
            prior_where=prior_where,
            last_result_meta=associated_result_meta,
            memory_prompt_context=memory_prompt_context,
            base_sql=base_sql,
            resolved_sql=resolved_sql,
            needs_clarification=needs_clarification,
            clarification_message=clarification_message,
            preserved_summary=preserved_summary,
        )

    def _apply_sql_follow_up_delta(
        self,
        question,
        prior_q,
        state,
        full_schema,
        foreign_keys,
        dialect,
        adapter,
    ):
        lowered = question.strip().lower()
        active_cols = []
        for tbl in state.tables:
            active_cols.extend(full_schema.get(tbl, []))
        primary_table = state.tables[0] if state.tables else None

        # 1. Time period follow-up ("what about last month?", "this year", "today")
        time_match = re.search(
            r"\b(last\s+month|this\s+month|past\s+month|last\s+year|this\s+year|today|yesterday)\b",
            lowered,
        )
        if time_match:
            period = time_match.group(1)
            date_tbl, date_col = _find_date_column(state, full_schema, adapter=adapter)
            if not date_col:
                return (
                    None,
                    question,
                    True,
                    (
                        f"The active table(s) ({', '.join(state.tables)}) do not have a date/time "
                        f"column to filter by '{period}'. Which table or date column should I use?"
                    ),
                    "",
                )
            col_ref = _format_col_ref(date_tbl, date_col, state)
            time_cond = _build_time_period_condition(col_ref, period, dialect)
            state.where_conditions = _replace_or_add_condition(
                state.where_conditions, date_tbl, date_col, time_cond, replace_same_col=True
            )
            new_sql = build_sql_from_state(state)
            resolved_q = f"{prior_q.rstrip('.?')} during {period}"
            return new_sql, resolved_q, False, "", f"Updated time filter to {period} while preserving prior clauses."

        # 2. Limit / Top-N / Bottom-N refinement ("Show only the top 5", "top 3", "bottom 5", "limit to 10")
        limit_match = re.fullmatch(
            r"\s*(?:(?:show|list|get|give|return|display|keep|only|just|make\s+it|limit(?:\s+to)?)\s+)*"
            r"(?:the\s+)?(top|bottom|first|last|limit)?\s*(\d+)\s*(?:only|rows?|records?)?\s*[.?!]*\s*",
            lowered,
        )
        if limit_match:
            qualifier, raw_n = limit_match.groups()
            new_limit = int(raw_n)
            if not 1 <= new_limit <= 1000:
                return None, question, True, "Please choose a row limit between 1 and 1000.", ""
            if qualifier in {"top", "bottom"} and not state.order_by:
                return (
                    None,
                    question,
                    True,
                    f"Which column should I rank by for the {qualifier} {new_limit}?",
                    "",
                )
            if qualifier == "bottom" and state.order_by:
                state.order_by = re.sub(r"\bDESC\b", "ASC", state.order_by, flags=re.IGNORECASE)
            elif qualifier == "top" and state.order_by:
                state.order_by = re.sub(r"\bASC\b", "DESC", state.order_by, flags=re.IGNORECASE)
            state.limit = new_limit
            new_sql = build_sql_from_state(state)
            resolved_q = f"{prior_q.rstrip('.?')}, limited to {new_limit}"
            return new_sql, resolved_q, False, "", f"Updated limit to {new_limit} while preserving prior ranking and filters."

        # 3. Sort / Order By refinement ("sort by salary desc", "order those by age ascending")
        order_match = re.match(
            r"^\s*(?:now\s+|and\s+|then\s+)?(?:sort|order|rank)\s+(?:those|them|these|it|results?)?\s*(?:by\s+)?(.+?)\s*$",
            lowered,
        )
        if order_match:
            target_text = order_match.group(1)
            found = _find_column(target_text, active_cols) if active_cols else None
            if not found:
                return (
                    None,
                    question,
                    True,
                    f"Which column in {', '.join(state.tables)} should I sort by?",
                    "",
                )
            col = found[0]
            owner_tbl, actual_col = _find_owning_table_and_column(col, state, full_schema)
            direction = (
                "ASC"
                if re.search(r"\b(?:asc|ascending|lowest|least|smallest)\b", lowered)
                else "DESC"
            )
            state.order_by = f"{_format_col_ref(owner_tbl, actual_col, state)} {direction}"
            new_sql = build_sql_from_state(state)
            resolved_q = f"{prior_q.rstrip('.?')} ordered by {actual_col} {direction}"
            return new_sql, resolved_q, False, "", f"Updated sorting to {actual_col} {direction} while preserving prior filters."

        # 4. Relationship / metric follow-up ("their total orders", "their average salary")
        rel_match = re.search(
            r"\btheir\s+(total|sum|average|avg|count|number\s+of)?\s*([A-Za-z_][A-Za-z0-9_\s]*)",
            lowered,
        )
        if rel_match and primary_table:
            agg_word, target_phrase = rel_match.groups()
            target_tbl = _explicit_table_from_question(target_phrase, full_schema)
            if target_tbl and target_tbl != primary_table:
                # Find FK or shared key linking primary_table and target_tbl
                join_key = None
                for fk in foreign_keys or []:
                    if fk.get("from_table") == target_tbl and fk.get("to_table") == primary_table:
                        join_key = (fk["from_column"], fk["to_column"])
                        break
                    if fk.get("from_table") == primary_table and fk.get("to_table") == target_tbl:
                        join_key = (fk["to_column"], fk["from_column"])
                        break
                if not join_key:
                    shared = [
                        c for c in full_schema.get(primary_table, [])
                        if c in full_schema.get(target_tbl, []) and (c.endswith("_id") or c == "id")
                    ]
                    if shared:
                        join_key = (shared[0], shared[0])
                if join_key:
                    p_cols = full_schema[primary_table]
                    label_col = next((c for c in p_cols if "name" in c.lower()), p_cols[0])
                    t_cols = full_schema[target_tbl]
                    numeric_metric = next(
                        (c for c in t_cols if any(k in c.lower() for k in ("amount", "sales", "price", "total", "quantity"))),
                        None,
                    )
                    if agg_word and agg_word.lower() in {"total", "sum"} and numeric_metric:
                        agg_expr = f"SUM({quote_identifier(target_tbl)}.{quote_identifier(numeric_metric)}) AS total_{target_tbl}"
                    else:
                        agg_expr = f"COUNT(*) AS total_{target_tbl}"

                    qualified_where = [
                        re.sub(
                            rf"(?<!\.)(`(?:{'|'.join(re.escape(c) for c in p_cols)})`)",
                            lambda m: f"{quote_identifier(primary_table)}.{m.group(1)}",
                            cond,
                        )
                        for cond in state.where_conditions
                    ]
                    where_part = f" WHERE {' AND '.join(qualified_where)}" if qualified_where else ""
                    new_sql = (
                        f"SELECT {quote_identifier(primary_table)}.{quote_identifier(label_col)}, {agg_expr} "
                        f"FROM {quote_identifier(primary_table)} "
                        f"INNER JOIN {quote_identifier(target_tbl)} "
                        f"ON {quote_identifier(primary_table)}.{quote_identifier(join_key[1])} = "
                        f"{quote_identifier(target_tbl)}.{quote_identifier(join_key[0])}"
                        f"{where_part} "
                        f"GROUP BY {quote_identifier(primary_table)}.{quote_identifier(label_col)}"
                    )
                    resolved_q = f"Show {label_col} and {agg_word or 'total'} {target_tbl} for {prior_q}"
                    return new_sql, resolved_q, False, "", f"Expanded query to join `{target_tbl}` while preserving filters."

        # 5. Column projection refinement ("only show name and city", "just name and salary")
        if (
            re.search(r"\b(?:only|just)\b", lowered)
            and not re.search(r"\b(?:top|bottom|first|last|for|in|from|where)\b", lowered)
            and not re.search(
                r"\b(?:above|below|over|under|greater|less|more|fewer|between)\b",
                lowered,
            )
        ):
            cols_mentioned = _mentioned_columns(question, active_cols) if active_cols else []
            if cols_mentioned:
                proj = []
                for c in cols_mentioned:
                    owner_tbl, actual_col = _find_owning_table_and_column(c, state, full_schema)
                    proj.append(_format_col_ref(owner_tbl, actual_col, state))
                state.select_expr = ", ".join(proj)
                new_sql = build_sql_from_state(state)
                resolved_q = f"Show only {', '.join(cols_mentioned)} for {prior_q}"
                return new_sql, resolved_q, False, "", f"Updated selected columns to {', '.join(cols_mentioned)}."

        # 6. Explicit WHERE condition delta ("where salary > 70000", "also age < 35", "from Mumbai")
        if active_cols:
            try:
                delta_where = _where_clause(question, active_cols, primary_table)
            except ValueError:
                delta_where = ""
            if delta_where:
                new_conds = _split_top_level_and(delta_where.replace(" WHERE ", "", 1))
                updated_conds = list(state.where_conditions)
                for nc in new_conds:
                    _, col_l = _condition_column(nc)
                    is_eq = bool(re.search(r"\s=\s", nc))
                    # Replace existing condition on same column if it's an equality swap or explicit 'instead'
                    should_replace = is_eq or bool(re.search(r"\b(?:instead|change|switch)\b", lowered))
                    updated_conds = _replace_or_add_condition(
                        updated_conds, primary_table, col_l or "", nc, replace_same_col=should_replace
                    )
                if len(state.tables) > 1:
                    # Qualify newly added single-column references if needed
                    qualified = []
                    for cond in updated_conds:
                        _, col_l = _condition_column(cond)
                        if col_l and "." not in cond.split()[0]:
                            owner_tbl, actual_col = _find_owning_table_and_column(col_l, state, full_schema)
                            if owner_tbl:
                                cond = re.sub(
                                    rf"^`?{re.escape(col_l)}`?",
                                    f"{quote_identifier(owner_tbl)}.{quote_identifier(actual_col)}",
                                    cond,
                                    count=1,
                                    flags=re.IGNORECASE,
                                )
                        qualified.append(cond)
                    updated_conds = qualified
                state.where_conditions = updated_conds
                new_sql = build_sql_from_state(state)
                resolved_q = f"{prior_q.rstrip('.?')} with filter {question.strip()}"
                return new_sql, resolved_q, False, "", "Updated filter condition while preserving prior query clauses."

        # 7. Elliptical value probe ("What about Chennai?", "How about HR?", "Show the same for Chennai")
        probe_match = None
        if (
            not re.match(r"^\s*(?:show|list|find|get|select|update|insert|delete)\b", question, re.IGNORECASE)
            or re.match(r"^\s*show\s+(?:the\s+)?same\s+(?:for|in|with)\b", question, re.IGNORECASE)
        ):
            probe_match = re.fullmatch(
                r"\s*(?:what\s+about|how\s+about|(?:show|do|give|get)?\s*(?:the\s+)?same\s+(?:for|in|with)|"
                r"now\s+(?:for|in)|only\s+(?:for|in)|just\s+(?:for|in)|for|in)\s+(.+?)\s*[.?!]*\s*",
                question,
                re.IGNORECASE,
            )
        if probe_match:
            raw_val = probe_match.group(1).strip()
            owner_tbl, target_col = _resolve_entity_filter_column(
                raw_val, state, full_schema, adapter=adapter
            )
            if not target_col:
                return (
                    None,
                    question,
                    True,
                    (
                        f"I couldn't tell which column in {', '.join(state.tables)} should be "
                        f"filtered by '{raw_val}'. Please specify the column (for example, `city = '{raw_val}'`)."
                    ),
                    "",
                )
            col_ref = _format_col_ref(owner_tbl, target_col, state)
            new_cond = f"{col_ref} = {_literal(raw_val)}"
            state.where_conditions = _replace_or_add_condition(
                state.where_conditions, owner_tbl, target_col, new_cond, replace_same_col=True
            )
            new_sql = build_sql_from_state(state)
            resolved_q = f"{prior_q.rstrip('.?')} where {target_col} = {raw_val}"
            return new_sql, resolved_q, False, "", f"Applied `{target_col} = {_literal(raw_val)}` while preserving all other clauses."

        return None, question, False, "", ""
