from dataclasses import dataclass, field
import re

from agents.context_agent import (
    _find_owning_table_and_column,
    _format_col_ref,
    parse_sql_state,
)
from database.sql_safety import quote_identifier
from model.query_generator import _find_column, _literal


@dataclass
class ExplorationStep:
    """Single recorded step in an interactive exploration trail."""

    step_index: int
    question: str
    sql: str
    action: str = "query"
    summary: str = ""

    def to_dict(self):
        return {
            "step_index": self.step_index,
            "question": self.question,
            "sql": self.sql,
            "action": self.action,
            "summary": self.summary,
        }


@dataclass
class ExplorationResolution:
    """Result of resolving a conversational exploration step against prior SQL/context."""

    resolved_sql: str | None = None
    resolved_question: str = ""
    action: str = ""
    summary: str = ""
    drill_down_suggestions: list = field(default_factory=list)


_TIME_COL_RE = re.compile(
    r"(?:date|_at|month|year|quarter|week|period|timestamp|day)$|\b(?:date|month|year|quarter|week|day|period)\b",
    re.IGNORECASE,
)

_METRIC_PRIORITY = (
    "sales",
    "revenue",
    "amount",
    "total",
    "price",
    "profit",
    "quantity",
    "units",
    "demand",
    "salary",
    "stock",
    "inventory",
)


def _is_id_col(col_name):
    low = (col_name or "").strip().lower()
    return low == "id" or low.endswith("_id")


def _find_time_column(cols):
    for c in cols:
        if _TIME_COL_RE.search(c):
            return c
    return None


def _find_metric_column(cols, state=None):
    if state and state.select_expr:
        m = re.search(
            r"\b(?:SUM|AVG|MAX|MIN|COUNT)\s*\(\s*(?:`?[A-Za-z_][A-Za-z0-9_]*`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s*\)",
            state.select_expr,
            re.IGNORECASE,
        )
        if m:
            col = m.group(1)
            if col in cols:
                return col
    for p in _METRIC_PRIORITY:
        for c in cols:
            if p in c.lower() and not _is_id_col(c):
                return c
    for c in cols:
        if not _is_id_col(c) and not _TIME_COL_RE.search(c):
            return c
    return None


def _extract_agg_alias(state):
    if not state or not state.select_expr:
        return None, None
    m = re.search(
        r"\b(SUM|AVG|MAX|MIN|COUNT)\s*\(\s*([^)]+)\s*\)(?:\s+AS\s+`?([A-Za-z_][A-Za-z0-9_]*)`?)?",
        state.select_expr,
        re.IGNORECASE,
    )
    if not m:
        return None, None
    func = m.group(1).upper()
    inner = m.group(2).strip()
    alias = m.group(3)
    return f"{func}({inner})", alias


def _period_sql_expr(time_col, table, state, granularity, dialect):
    col_ref = _format_col_ref(table, time_col, state)
    is_sqlite = str(dialect or "").lower() == "sqlite"
    if granularity == "year":
        return f"strftime('%Y', {col_ref})" if is_sqlite else f"DATE_FORMAT({col_ref}, '%Y')"
    if granularity == "quarter":
        return (
            f"(strftime('%Y', {col_ref}) || '-Q' || ((CAST(strftime('%m', {col_ref}) AS INTEGER) - 1) / 3 + 1))"
            if is_sqlite
            else f"CONCAT(YEAR({col_ref}), '-Q', QUARTER({col_ref}))"
        )
    if granularity == "week":
        return f"strftime('%Y-W%W', {col_ref})" if is_sqlite else f"DATE_FORMAT({col_ref}, '%x-W%v')"
    if granularity == "day":
        return f"strftime('%Y-%m-%d', {col_ref})" if is_sqlite else f"DATE_FORMAT({col_ref}, '%Y-%m-%d')"
    return f"strftime('%Y-%m', {col_ref})" if is_sqlite else f"DATE_FORMAT({col_ref}, '%Y-%m')"


def _infer_dimension_from_question(question, cols):
    lowered = (question or "").lower()
    for c in cols:
        if _is_id_col(c):
            continue
        if re.search(rf"(?<!\w){re.escape(c.lower())}(?!\w)", lowered):
            return c
    for c in cols:
        cl = c.lower()
        if cl.endswith("s") and re.search(rf"(?<!\w){re.escape(cl[:-1])}(?!\w)", lowered):
            return c
        if re.search(rf"(?<!\w){re.escape(cl)}s(?!\w)", lowered):
            return c
    return None


def _extract_top_entity_filter(last_result_meta, cols):
    """Extract a categorical filter (col, val) from the top row of the prior result."""
    if not last_result_meta:
        return None, None
    top_row = last_result_meta.get("top_row")
    if not isinstance(top_row, dict) or not top_row:
        return None, None
    for k, v in top_row.items():
        if v is None or isinstance(v, (int, float)):
            continue
        matched = next((c for c in cols if c.lower() == str(k).strip().lower()), None)
        if matched and not _is_id_col(matched):
            return matched, str(v)
    return None, None


def _build_where_clause(conditions):
    return f" WHERE {' AND '.join(conditions)}" if conditions else ""


class ConversationalExplorationAgent:
    """Supports multi-level interactive data exploration: drill-downs, comparisons, detail views, and backtracking."""

    name = "ConversationalExplorationAgent"

    def resolve_step(
        self,
        question,
        base_sql,
        full_schema,
        foreign_keys=None,
        last_result_meta=None,
        history=None,
        dialect="MySQL",
        adapter=None,
    ):
        text = (question or "").strip()
        lowered = text.lower()
        history = history or []

        # 1. Return to previous exploration stage
        if re.search(
            r"\b(?:go\s+back|return\s+to\s+(?:the\s+)?previous|previous\s+(?:step|stage)|undo\s+(?:last\s+)?(?:step|filter|drill))\b",
            lowered,
        ):
            sql_turns = [t for t in history if (t.get("sql") or "").strip()]
            if len(sql_turns) >= 2:
                prev_turn = sql_turns[-2]
                return ExplorationResolution(
                    resolved_sql=prev_turn["sql"],
                    resolved_question=prev_turn.get("question") or text,
                    action="go_back",
                    summary=f"Returned to previous exploration stage: '{prev_turn.get('question', '')}'.",
                )
            if len(sql_turns) == 1:
                prev_turn = sql_turns[0]
                return ExplorationResolution(
                    resolved_sql=prev_turn["sql"],
                    resolved_question=prev_turn.get("question") or text,
                    action="go_back",
                    summary="Already at the earliest recorded exploration stage.",
                )
            return ExplorationResolution()

        state = parse_sql_state(base_sql)
        if state is None or not state.tables:
            return ExplorationResolution()

        primary_table = state.tables[0]
        if primary_table not in full_schema:
            return ExplorationResolution()

        active_cols = []
        for tbl in state.tables:
            for c in full_schema.get(tbl, []):
                if c not in active_cols:
                    active_cols.append(c)

        metric_col = _find_metric_column(active_cols, state=state)
        agg_expr, agg_alias = _extract_agg_alias(state)
        if not agg_expr and metric_col:
            agg_expr = f"SUM({_format_col_ref(primary_table, metric_col, state)})"
            agg_alias = f"total_{metric_col}"
        elif agg_expr and not agg_alias:
            agg_alias = f"total_{metric_col}" if metric_col else "metric_value"

        # 2. Move from summary-level information to detailed records
        if re.search(
            r"\b(?:detailed\s+records?|individual\s+records?|underlying\s+(?:records?|rows?|data)|"
            r"raw\s+(?:records?|rows?|data)|drill\s+down\s+into\s+(?:details|records|rows))\b",
            lowered,
        ):
            where_conds = list(state.where_conditions)
            if re.search(r"\b(?:its|that|this)\b", lowered):
                ent_col, ent_val = _extract_top_entity_filter(last_result_meta, active_cols)
                if ent_col and ent_val is not None:
                    cond = f"{_format_col_ref(primary_table, ent_col, state)} = {_literal(ent_val)}"
                    if cond not in where_conds:
                        where_conds.append(cond)
            new_sql = (
                f"SELECT * FROM {state.from_expr}"
                f"{_build_where_clause(where_conds)} LIMIT 50"
            )
            return ExplorationResolution(
                resolved_sql=new_sql,
                resolved_question=f"Show detailed records from {primary_table}",
                action="detail_records",
                summary=f"Drilled down from summary to detailed `{primary_table}` records.",
            )

        # 3. Time-period performance breakdown
        time_gran_match = re.search(
            r"\b(daily|weekly|monthly|quarterly|yearly|day|week|month|quarter|year)\b",
            lowered,
        )
        time_col = _find_time_column(active_cols)
        if time_col and time_gran_match and (
            re.search(r"\b(?:performance|trend|over\s+time|breakdown|break\s+it\s+down|by\s+(?:day|week|month|quarter|year))\b", lowered)
            or re.search(r"\b(?:its|that|this)\b", lowered)
        ):
            gran_raw = time_gran_match.group(1).lower()
            gran_map = {
                "daily": "day", "day": "day",
                "weekly": "week", "week": "week",
                "monthly": "month", "month": "month",
                "quarterly": "quarter", "quarter": "quarter",
                "yearly": "year", "year": "year",
            }
            granularity = gran_map.get(gran_raw, "month")
            owner_tbl, actual_tcol = _find_owning_table_and_column(time_col, state, full_schema)
            owner_tbl = owner_tbl or primary_table
            actual_tcol = actual_tcol or time_col

            where_conds = list(state.where_conditions)
            if re.search(r"\b(?:its|that|this)\b", lowered):
                ent_col, ent_val = _extract_top_entity_filter(last_result_meta, active_cols)
                if ent_col and ent_val is not None:
                    ent_tbl, actual_ecol = _find_owning_table_and_column(ent_col, state, full_schema)
                    col_ref = _format_col_ref(ent_tbl or primary_table, actual_ecol or ent_col, state)
                    cond = f"{col_ref} = {_literal(ent_val)}"
                    if not any(c.lower().startswith(col_ref.lower()) for c in where_conds):
                        where_conds.append(cond)

            period_expr = _period_sql_expr(actual_tcol, owner_tbl, state, granularity, dialect)
            alias = quote_identifier(granularity)
            metric_sel = f"{agg_expr} AS {quote_identifier(agg_alias)}" if agg_expr else "COUNT(*) AS record_count"
            new_sql = (
                f"SELECT {period_expr} AS {alias}, {metric_sel} "
                f"FROM {state.from_expr}"
                f"{_build_where_clause(where_conds)} "
                f"GROUP BY {alias} ORDER BY {alias} ASC"
            )
            return ExplorationResolution(
                resolved_sql=new_sql,
                resolved_question=f"Show {granularity}ly performance in {primary_table}",
                action="time_breakdown",
                summary=f"Generated {granularity}ly performance breakdown on `{actual_tcol}`.",
            )

        # 4. Highest / lowest performing group
        perf_match = re.search(
            r"\b(highest|top|best|lowest|worst|bottom)[- ]performing\b",
            lowered,
        )
        if perf_match:
            direction = "ASC" if perf_match.group(1) in {"lowest", "worst", "bottom"} else "DESC"
            dim_col = _infer_dimension_from_question(text, active_cols)
            if not dim_col and state.group_by:
                dim_col = state.group_by.split(",")[0].strip().strip("`")
            if dim_col:
                owner_tbl, actual_dim = _find_owning_table_and_column(dim_col, state, full_schema)
                dim_ref = _format_col_ref(owner_tbl or primary_table, actual_dim or dim_col, state)
                metric_sel = f"{agg_expr} AS {quote_identifier(agg_alias)}" if agg_expr else "COUNT(*) AS record_count"
                order_alias = quote_identifier(agg_alias) if agg_expr else "record_count"
                new_sql = (
                    f"SELECT {dim_ref}, {metric_sel} "
                    f"FROM {state.from_expr}"
                    f"{_build_where_clause(state.where_conditions)} "
                    f"GROUP BY {dim_ref} ORDER BY {order_alias} {direction} LIMIT 1"
                )
                return ExplorationResolution(
                    resolved_sql=new_sql,
                    resolved_question=f"Show {perf_match.group(1)}-performing {dim_col}",
                    action="top_performer",
                    summary=f"Identified {perf_match.group(1)}-performing `{dim_col}`.",
                )

        # 5. Break down / group by dimension
        if re.search(r"\b(?:break\s+(?:it|this|that)?\s*down\s+by|group\s+(?:it|this|that)?\s*by|split\s+by)\b", lowered):
            dim_col = _infer_dimension_from_question(text, active_cols)
            if dim_col:
                owner_tbl, actual_dim = _find_owning_table_and_column(dim_col, state, full_schema)
                dim_ref = _format_col_ref(owner_tbl or primary_table, actual_dim or dim_col, state)
                metric_sel = f"{agg_expr} AS {quote_identifier(agg_alias)}" if agg_expr else "COUNT(*) AS record_count"
                order_alias = quote_identifier(agg_alias) if agg_expr else "record_count"
                new_sql = (
                    f"SELECT {dim_ref}, {metric_sel} "
                    f"FROM {state.from_expr}"
                    f"{_build_where_clause(state.where_conditions)} "
                    f"GROUP BY {dim_ref} ORDER BY {order_alias} DESC"
                )
                return ExplorationResolution(
                    resolved_sql=new_sql,
                    resolved_question=f"Break down by {dim_col}",
                    action="drill_down",
                    summary=f"Grouped results by `{dim_col}` while preserving active filters.",
                )

        # 6. Compare multiple groups or time periods
        cmp_match = re.search(r"\bcompare\s+(.+?)\s+(?:and|vs\.?|versus|with|to)\s+(.+?)(?:[.?!]*)$", text, re.IGNORECASE)
        if cmp_match:
            val1 = cmp_match.group(1).strip().strip("'\"")
            val2 = cmp_match.group(2).strip().strip("'\"")
            target_col = None
            if time_col and (re.match(r"^\d{4}[-/]\d{1,2}", val1) or re.match(r"^\d{4}$", val1)):
                target_col = time_col
            elif adapter is not None:
                try:
                    samples_by_table = adapter.get_sample_values(max_values=25)
                except Exception:
                    samples_by_table = {}
                tbl_samples = samples_by_table.get(primary_table, {})
                for col in active_cols:
                    if _is_id_col(col):
                        continue
                    sample_low = {str(s).strip().lower() for s in tbl_samples.get(col, [])}
                    if val1.lower() in sample_low or val2.lower() in sample_low:
                        target_col = col
                        break
            if not target_col and state.group_by:
                target_col = state.group_by.split(",")[0].strip().strip("`")
            if target_col:
                owner_tbl, actual_col = _find_owning_table_and_column(target_col, state, full_schema)
                col_ref = _format_col_ref(owner_tbl or primary_table, actual_col or target_col, state)
                where_conds = [
                    c for c in state.where_conditions
                    if not c.lower().startswith(col_ref.lower())
                ]
                where_conds.append(f"{col_ref} IN ({_literal(val1)}, {_literal(val2)})")
                metric_sel = f"{agg_expr} AS {quote_identifier(agg_alias)}" if agg_expr else "COUNT(*) AS record_count"
                new_sql = (
                    f"SELECT {col_ref}, {metric_sel} "
                    f"FROM {state.from_expr}"
                    f"{_build_where_clause(where_conds)} "
                    f"GROUP BY {col_ref} ORDER BY {col_ref} ASC"
                )
                return ExplorationResolution(
                    resolved_sql=new_sql,
                    resolved_question=f"Compare {val1} and {val2} by {target_col}",
                    action="compare",
                    summary=f"Compared `{val1}` and `{val2}` across `{target_col}`.",
                )

        return ExplorationResolution()

    def suggest_drill_downs(
        self,
        question,
        sql,
        full_schema,
        last_result_meta=None,
        execution_result=None,
    ):
        """Suggest schema-grounded drill-down questions for the current exploration stage."""
        state = parse_sql_state(sql)
        if state is None or not state.tables:
            return []

        primary_table = state.tables[0]
        cols = list(full_schema.get(primary_table, []))
        if not cols:
            return []

        time_col = _find_time_column(cols)
        cat_cols = [
            c for c in cols
            if not _is_id_col(c)
            and c != time_col
            and not any(m in c.lower() for m in _METRIC_PRIORITY)
        ]

        suggestions = []
        if not state.group_by:
            if cat_cols:
                suggestions.append(f"Break it down by {cat_cols[0]}")
            if time_col:
                suggestions.append("Show its monthly performance")
        else:
            group_dim = state.group_by.split(",")[0].strip().strip("`").split(".")[-1]
            row_count = getattr(execution_result, "row_count", None)
            if row_count is None and execution_result is not None:
                row_count = len(getattr(execution_result, "rows", []) or [])
            if row_count is None and last_result_meta:
                row_count = last_result_meta.get("row_count")

            if row_count == 1:
                if time_col:
                    suggestions.append("Show its monthly performance")
                suggestions.append("Show detailed records")
            else:
                suggestions.append(f"Show the highest-performing {group_dim}")
                if time_col and group_dim != time_col:
                    suggestions.append("Show its monthly performance")
                suggestions.append("Show detailed records")

        if state.where_conditions or state.group_by:
            suggestions.append("Go back to the previous step")

        deduped = []
        seen = set()
        q_low = (question or "").strip().lower()
        for s in suggestions:
            sl = s.lower()
            if sl != q_low and sl not in seen:
                seen.add(sl)
                deduped.append(s)
        return deduped[:4]
