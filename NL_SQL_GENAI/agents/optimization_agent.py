from dataclasses import dataclass, field
import re
import sqlite3
import time

from agents.context_agent import parse_sql_state
from agents.validation_agent import SQLValidationAgent
from database import db as sqlite_db
from database import mysql_db
from database.sql_safety import is_read_only_select, quote_identifier


@dataclass
class OptimizationFinding:
    """Single detected SQL inefficiency or indexing opportunity."""

    category: str  # projection | filter | join | subquery | calculation | plan | index
    severity: str  # low | medium | high
    message: str
    recommendation: str

    def to_dict(self):
        return {
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "recommendation": self.recommendation,
        }


@dataclass
class OptimizationReport:
    """Complete pre-execution analysis, validated rewrite, EXPLAIN plan, and optional measured comparison."""

    status: str  # ok | no_issues | skipped | error
    original_sql: str = ""
    optimized_sql: str = ""
    has_optimized_alternative: bool = False
    optimized_validated: bool = False
    findings: list = field(default_factory=list)
    index_suggestions: list = field(default_factory=list)
    execution_plan: list = field(default_factory=list)
    plan_backend: str = ""
    plan_note: str = ""
    original_duration_ms: float | None = None
    optimized_duration_ms: float | None = None
    comparison_summary: str = ""

    def to_dict(self):
        return {
            "status": self.status,
            "original_sql": self.original_sql,
            "optimized_sql": self.optimized_sql,
            "has_optimized_alternative": self.has_optimized_alternative,
            "optimized_validated": self.optimized_validated,
            "findings": [f.to_dict() if isinstance(f, OptimizationFinding) else dict(f) for f in self.findings],
            "index_suggestions": list(self.index_suggestions),
            "execution_plan": list(self.execution_plan),
            "plan_backend": self.plan_backend,
            "plan_note": self.plan_note,
            "original_duration_ms": self.original_duration_ms,
            "optimized_duration_ms": self.optimized_duration_ms,
            "comparison_summary": self.comparison_summary,
        }


def _inspect_execution_plan(sql, adapter, auth_ctx=None):
    """Inspect SQLite EXPLAIN QUERY PLAN or MySQL EXPLAIN safely when permitted."""
    if adapter is None or not is_read_only_select(sql):
        return [], "", "Execution plan inspection requires a valid SELECT query and active database connection."
    if auth_ctx is not None and not auth_ctx.has_operation("select"):
        return [], getattr(adapter, "dialect", ""), "Execution plan skipped: user lacks SELECT permission."

    clean_sql = sql.strip().rstrip(";")
    backend = getattr(adapter, "backend", "")
    if backend == "sqlite":
        try:
            target = adapter.sqlite_path or sqlite_db.DB_PATH
            conn = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)
            try:
                conn.execute("PRAGMA query_only = ON")
                rows = conn.execute(f"EXPLAIN QUERY PLAN {clean_sql}").fetchall()
                plan = [
                    {"id": r[0], "parent": r[1], "detail": str(r[3])}
                    for r in rows
                ]
                return plan, "SQLite", ""
            finally:
                conn.close()
        except Exception as exc:
            return [], "SQLite", f"SQLite EXPLAIN unavailable: {exc}"

    if backend == "mysql":
        conn = None
        try:
            conn = mysql_db.get_connection(read_only=True)
            cur = conn.cursor()
            cur.execute(f"EXPLAIN {clean_sql}")
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall()
            plan = [dict(zip(cols, r)) for r in rows]
            return plan, "MySQL", ""
        except Exception as exc:
            return [], "MySQL", f"MySQL EXPLAIN unavailable (check permissions): {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    return [], "", ""


def _infer_requested_columns(question, tables, full_schema):
    """Identify specific columns mentioned in the question while preserving key identifiers."""
    lowered = (question or "").lower()
    if not tables or not full_schema:
        return []
    # Do not narrow SELECT * if user explicitly asks for all/every details
    if re.search(r"\b(?:all\s+(?:columns|fields|details)|everything)\b", lowered):
        return []
    selected = []
    for tbl in tables:
        cols = full_schema.get(tbl, [])
        for c in cols:
            variants = {c.lower(), c.lower().replace("_", " ")}
            if any(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", lowered) for v in variants):
                selected.append((tbl, c))
    return selected


def _suggest_indexes(state, full_schema, plan_rows, plan_backend):
    """Recommend candidate indexes (advisory only; never creates indexes automatically)."""
    if state is None or not state.tables:
        return []
    suggestions = []
    seen = set()

    def _add(tbl, col, reason):
        key = (tbl.lower(), col.lower())
        if key not in seen:
            seen.add(key)
            suggestions.append(
                f"Advisory (not auto-created): Consider indexing `{tbl}({col})` to speed up {reason}."
            )

    # Check WHERE columns
    for cond in state.where_conditions:
        m = re.match(r"^\s*(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s*(?:=|>=|<=|>|<|IN\b|BETWEEN\b)", cond, re.IGNORECASE)
        if m:
            tbl = m.group(1) or state.tables[0]
            col = m.group(2)
            if tbl in full_schema and col in full_schema[tbl]:
                _add(tbl, col, "WHERE filtering")

    # Check JOIN ON columns
    for jm in re.finditer(
        r"\bON\s+(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s*=\s*"
        r"(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?",
        state.from_expr,
        re.IGNORECASE,
    ):
        t1, c1, t2, c2 = jm.groups()
        if t1 and t1 in full_schema and c1 in full_schema[t1]:
            _add(t1, c1, "JOIN equality lookup")
        if t2 and t2 in full_schema and c2 in full_schema[t2]:
            _add(t2, c2, "JOIN equality lookup")

    # Check ORDER BY / GROUP BY columns when plan shows temp/filesort or full scan
    has_scan = False
    if plan_backend == "SQLite":
        has_scan = any("SCAN " in str(r.get("detail", "")).upper() for r in plan_rows)
    elif plan_backend == "MySQL":
        has_scan = any(str(r.get("type", "")).upper() == "ALL" or not r.get("key") for r in plan_rows)

    if has_scan and state.order_by:
        om = re.match(r"^\s*(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?", state.order_by)
        if om:
            tbl = om.group(1) or state.tables[0]
            col = om.group(2)
            if tbl in full_schema and col in full_schema[tbl]:
                _add(tbl, col, "ORDER BY sorting (detected full scan in EXPLAIN)")

    return suggestions[:5]


class QueryOptimizationAgent:
    """Analyzes SQL efficiency, inspects EXPLAIN plans, and proposes validated semantic-preserving rewrites."""

    name = "QueryOptimizationAgent"

    def __init__(self, validation_agent=None):
        self.validation_agent = validation_agent or SQLValidationAgent()

    def analyze(
        self,
        question,
        sql,
        schema,
        adapter=None,
        auth_ctx=None,
        rbac_manager=None,
    ):
        clean_sql = (sql or "").strip().rstrip(";").strip()
        if not clean_sql or not is_read_only_select(clean_sql):
            return OptimizationReport(
                status="skipped",
                original_sql=clean_sql,
                comparison_summary="Optimization analysis applies to read-only SELECT queries.",
            )

        state = parse_sql_state(clean_sql)
        findings = []
        rewritten_sql = clean_sql
        schema = schema or {}

        # 1. Execution plan analysis (SQLite EXPLAIN QUERY PLAN / MySQL EXPLAIN)
        plan_rows, plan_backend, plan_note = _inspect_execution_plan(clean_sql, adapter, auth_ctx=auth_ctx)
        if plan_backend == "SQLite":
            for r in plan_rows:
                detail = str(r.get("detail", ""))
                if detail.upper().startswith("SCAN "):
                    findings.append(OptimizationFinding(
                        category="plan",
                        severity="medium",
                        message=f"Execution plan performs a full table scan ({detail}).",
                        recommendation="Add selective WHERE filters or an index on filtered/joined columns.",
                    ))
                if "TEMP B-TREE" in detail.upper():
                    findings.append(OptimizationFinding(
                        category="plan",
                        severity="low",
                        message=f"Execution plan uses a temporary B-Tree ({detail}).",
                        recommendation="An index matching the ORDER BY / GROUP BY columns can eliminate temp sorting.",
                    ))
        elif plan_backend == "MySQL":
            for r in plan_rows:
                if str(r.get("type", "")).upper() == "ALL":
                    findings.append(OptimizationFinding(
                        category="plan",
                        severity="high",
                        message=f"MySQL EXPLAIN shows full table scan (type=ALL) on `{r.get('table', '')}` (~{r.get('rows', '?')} rows).",
                        recommendation="Use indexed columns in WHERE/JOIN predicates or add a targeted index.",
                    ))
                extra = str(r.get("Extra", ""))
                if "Using filesort" in extra or "Using temporary" in extra:
                    findings.append(OptimizationFinding(
                        category="plan",
                        severity="medium",
                        message=f"MySQL EXPLAIN reports `{extra}` on `{r.get('table', '')}`.",
                        recommendation="Consider aligning indexes with GROUP BY / ORDER BY columns.",
                    ))

        # 2. Unnecessary SELECT * detection & projection narrowing
        if state and re.fullmatch(r"\*|.*\.\*", state.select_expr.strip()):
            findings.append(OptimizationFinding(
                category="projection",
                severity="medium",
                message="Query uses `SELECT *`, retrieving every column including potentially unused fields.",
                recommendation="Project only the required columns to reduce I/O and memory transfer.",
            ))
            narrowed = _infer_requested_columns(question, state.tables, schema)
            if narrowed and state.select_expr.strip() == "*":
                proj = ", ".join(
                    f"{quote_identifier(t)}.{quote_identifier(c)}" if len(state.tables) > 1 else quote_identifier(c)
                    for t, c in narrowed
                )
                rewritten_sql = re.sub(
                    r"^SELECT\s+(DISTINCT\s+)?\*",
                    lambda m: f"SELECT {m.group(1) or ''}{proj}",
                    rewritten_sql,
                    count=1,
                    flags=re.IGNORECASE,
                )

        # 3. Missing / inefficient filtering conditions
        if state and not state.where_conditions and state.limit is None and not state.group_by:
            findings.append(OptimizationFinding(
                category="filter",
                severity="medium",
                message="Query has no WHERE filter and no LIMIT, which scans and returns the entire table.",
                recommendation="Add a selective WHERE clause or a bounded LIMIT when inspecting records.",
            ))

        if re.search(r"\bLIKE\s+'%[^']*'", clean_sql, re.IGNORECASE):
            findings.append(OptimizationFinding(
                category="filter",
                severity="medium",
                message="Leading-wildcard pattern (`LIKE '%...'`) prevents standard B-tree index usage.",
                recommendation="Prefer prefix matching (`LIKE 'term%'`) or equality predicates where possible.",
            ))

        # Non-sargable YEAR(col) = YYYY -> range predicate
        m_year = re.search(
            r"\bYEAR\s*\(\s*(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s*\)\s*=\s*(\d{4})\b",
            rewritten_sql,
            re.IGNORECASE,
        )
        if m_year:
            tbl_p, col_p, yr = m_year.groups()
            yr_i = int(yr)
            col_ref = f"{quote_identifier(tbl_p)}.{quote_identifier(col_p)}" if tbl_p else quote_identifier(col_p)
            findings.append(OptimizationFinding(
                category="filter",
                severity="medium",
                message=f"Function `YEAR({col_p})` in WHERE disables index range scans.",
                recommendation=f"Rewrite as a sargable date range: `{col_ref} >= '{yr_i:04d}-01-01' AND {col_ref} < '{yr_i + 1:04d}-01-01'`.",
            ))
            rewritten_sql = re.sub(
                re.escape(m_year.group(0)),
                f"{col_ref} >= '{yr_i:04d}-01-01' AND {col_ref} < '{yr_i + 1:04d}-01-01'",
                rewritten_sql,
                count=1,
            )

        # 4. Correlated / nested subqueries & expensive joins
        m_in_sub = re.search(
            r"\bWHERE\s+(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s+IN\s*\(\s*"
            r"SELECT\s+(?:DISTINCT\s+)?(?:`?([A-Za-z_][A-Za-z0-9_]*)`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?\s+"
            r"FROM\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s*\)",
            rewritten_sql,
            re.IGNORECASE,
        )
        if m_in_sub and state and len(state.tables) == 1:
            outer_tbl = state.tables[0]
            outer_col = m_in_sub.group(2)
            inner_col = m_in_sub.group(4)
            inner_tbl = m_in_sub.group(5)
            findings.append(OptimizationFinding(
                category="subquery",
                severity="medium",
                message=f"Nested `IN (SELECT ... FROM {inner_tbl})` subquery can be less efficient than an explicit JOIN.",
                recommendation=f"Rewrite as `SELECT DISTINCT ... INNER JOIN {inner_tbl} ON ...` to let the optimizer use join indexes.",
            ))
            if outer_tbl in schema and inner_tbl in schema and outer_tbl.lower() != inner_tbl.lower():
                sel_part = state.select_expr.strip()
                if sel_part == "*":
                    sel_part = f"{quote_identifier(outer_tbl)}.*"
                elif "." not in sel_part:
                    sel_part = ", ".join(
                        f"{quote_identifier(outer_tbl)}.{part.strip()}"
                        if re.fullmatch(r"`?[A-Za-z_][A-Za-z0-9_]*`?", part.strip())
                        else part.strip()
                        for part in sel_part.split(",")
                    )
                order_part = f" ORDER BY {state.order_by}" if state.order_by else ""
                limit_part = f" LIMIT {state.limit}" if state.limit is not None else ""
                rewritten_sql = (
                    f"SELECT DISTINCT {sel_part} "
                    f"FROM {quote_identifier(outer_tbl)} "
                    f"INNER JOIN {quote_identifier(inner_tbl)} "
                    f"ON {quote_identifier(outer_tbl)}.{quote_identifier(outer_col)} = "
                    f"{quote_identifier(inner_tbl)}.{quote_identifier(inner_col)}"
                    f"{order_part}{limit_part}"
                )

        # Correlated scalar subquery in SELECT list: (SELECT COUNT(*) FROM child WHERE child.fk = parent.pk)
        m_corr = re.search(
            r"^(SELECT\s+)(.*?),\s*\(\s*SELECT\s+(COUNT|SUM|AVG|MAX|MIN)\s*\(([^)]+)\)\s+FROM\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s+"
            r"WHERE\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\.`?([A-Za-z_][A-Za-z0-9_]*)`?\s*=\s*"
            r"`?([A-Za-z_][A-Za-z0-9_]*)`?\.`?([A-Za-z_][A-Za-z0-9_]*)`?\s*\)"
            r"(?:\s+AS\s+`?([A-Za-z_][A-Za-z0-9_]*)`?)?\s+FROM\s+`?([A-Za-z_][A-Za-z0-9_]*)`?(.*)$",
            rewritten_sql,
            re.IGNORECASE | re.DOTALL,
        )
        if m_corr:
            findings.append(OptimizationFinding(
                category="subquery",
                severity="high",
                message="Correlated scalar subquery in SELECT runs once per outer row (O(N) subquery evaluations).",
                recommendation="Replace correlated subquery with a single LEFT JOIN + GROUP BY aggregation.",
            ))
            (
                _,
                outer_sel,
                agg_fn,
                agg_arg,
                child_tbl,
                w_t1,
                w_c1,
                w_t2,
                w_c2,
                agg_alias,
                parent_tbl,
                tail,
            ) = m_corr.groups()
            if (
                parent_tbl in schema
                and child_tbl in schema
                and {w_t1.lower(), w_t2.lower()} == {parent_tbl.lower(), child_tbl.lower()}
            ):
                p_col = w_c2 if w_t2.lower() == parent_tbl.lower() else w_c1
                c_col = w_c1 if w_t1.lower() == child_tbl.lower() else w_c2
                alias_sql = quote_identifier(agg_alias or f"total_{child_tbl}")
                if agg_fn.upper() == "COUNT" and agg_arg.strip() == "*":
                    agg_sql = f"COUNT({quote_identifier(child_tbl)}.{quote_identifier(c_col)})"
                else:
                    agg_sql = f"{agg_fn.upper()}({agg_arg.strip()})"
                outer_cols = [c.strip() for c in outer_sel.split(",") if c.strip()]
                qualified_outer = ", ".join(
                    c if "." in c else f"{quote_identifier(parent_tbl)}.{c}"
                    for c in outer_cols
                )
                rewritten_sql = (
                    f"SELECT {qualified_outer}, {agg_sql} AS {alias_sql} "
                    f"FROM {quote_identifier(parent_tbl)} "
                    f"LEFT JOIN {quote_identifier(child_tbl)} "
                    f"ON {quote_identifier(parent_tbl)}.{quote_identifier(p_col)} = "
                    f"{quote_identifier(child_tbl)}.{quote_identifier(c_col)} "
                    f"GROUP BY {qualified_outer}{tail}"
                ).strip()

        if re.search(r"\bCROSS\s+JOIN\b", clean_sql, re.IGNORECASE) or (
            state and "," in state.from_expr and not re.search(r"\bJOIN\b", state.from_expr, re.IGNORECASE)
        ):
            findings.append(OptimizationFinding(
                category="join",
                severity="high",
                message="Implicit comma join or CROSS JOIN may produce an expensive Cartesian product.",
                recommendation="Use explicit `INNER JOIN ... ON ...` with indexed key predicates.",
            ))

        # 5. Repeated calculations in expressions
        expr_calls = re.findall(
            r"\b(?:SUM|AVG|COUNT|LOWER|UPPER|COALESCE|ROUND)\s*\([^()]+\)",
            clean_sql,
            re.IGNORECASE,
        )
        norm_calls = [re.sub(r"\s+", "", c.lower()) for c in expr_calls]
        if len(norm_calls) != len(set(norm_calls)):
            findings.append(OptimizationFinding(
                category="calculation",
                severity="low",
                message="Repeated function/aggregate expression detected across clauses.",
                recommendation="Alias the computed expression in SELECT and reference the alias in ORDER BY where supported.",
            ))

        # 6. Advisory index suggestions
        index_suggestions = _suggest_indexes(state, schema, plan_rows, plan_backend)

        # 7. Validate optimized SQL through existing SQLValidationAgent (no bypass!)
        has_alt = rewritten_sql.strip().rstrip(";") != clean_sql.strip().rstrip(";")
        optimized_validated = False
        if has_alt:
            val_opt = self.validation_agent.run(
                rewritten_sql,
                schema,
                adapter=adapter,
                auth_ctx=auth_ctx,
                rbac_manager=rbac_manager,
            )
            if val_opt.is_valid and val_opt.statement_type == "read":
                rewritten_sql = val_opt.sql
                optimized_validated = True
            else:
                has_alt = False
                rewritten_sql = ""

        if not findings and not index_suggestions and not has_alt:
            return OptimizationReport(
                status="no_issues",
                original_sql=clean_sql,
                execution_plan=plan_rows,
                plan_backend=plan_backend,
                plan_note=plan_note,
                comparison_summary="No obvious query inefficiencies detected.",
            )

        comp_msg = (
            "Advisory optimization generated and validated; not yet executed — run both queries to measure actual runtime."
            if has_alt
            else "Review the execution plan and indexing advisories; no automated rewrite needed."
        )
        return OptimizationReport(
            status="ok",
            original_sql=clean_sql,
            optimized_sql=rewritten_sql if has_alt else "",
            has_optimized_alternative=has_alt,
            optimized_validated=optimized_validated,
            findings=findings,
            index_suggestions=index_suggestions,
            execution_plan=plan_rows,
            plan_backend=plan_backend,
            plan_note=plan_note,
            comparison_summary=comp_msg,
        )

    def benchmark_pair(
        self,
        original_sql,
        optimized_sql,
        adapter,
        execution_agent,
        approved=False,
        row_limit=500,
        auth_ctx=None,
        rbac_manager=None,
    ):
        """Safely execute both validated queries under authorization and measure actual timings."""
        if approved is not True:
            raise PermissionError("User approval is required before benchmarking queries.")

        t0 = time.perf_counter()
        orig_res = execution_agent.run(
            original_sql,
            adapter,
            approved=True,
            row_limit=row_limit,
            auth_ctx=auth_ctx,
            rbac_manager=rbac_manager,
        )
        orig_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        opt_res = execution_agent.run(
            optimized_sql,
            adapter,
            approved=True,
            row_limit=row_limit,
            auth_ctx=auth_ctx,
            rbac_manager=rbac_manager,
        )
        opt_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        if opt_ms < orig_ms:
            diff_pct = ((orig_ms - opt_ms) / orig_ms * 100.0) if orig_ms > 0 else 0.0
            summary = (
                f"Measured: original={orig_ms:.2f} ms ({len(orig_res.rows)} rows) vs "
                f"optimized={opt_ms:.2f} ms ({len(opt_res.rows)} rows) — "
                f"optimized query ran {diff_pct:.1f}% faster."
            )
        elif opt_ms > orig_ms:
            summary = (
                f"Measured: original={orig_ms:.2f} ms ({len(orig_res.rows)} rows) vs "
                f"optimized={opt_ms:.2f} ms ({len(opt_res.rows)} rows) — "
                "no runtime speedup observed on current data volume."
            )
        else:
            summary = (
                f"Measured: original={orig_ms:.2f} ms ({len(orig_res.rows)} rows) vs "
                f"optimized={opt_ms:.2f} ms ({len(opt_res.rows)} rows) — identical runtime."
            )

        return {
            "original_duration_ms": orig_ms,
            "optimized_duration_ms": opt_ms,
            "original_rows": len(orig_res.rows),
            "optimized_rows": len(opt_res.rows),
            "optimized_result": opt_res,
            "comparison_summary": summary,
        }
