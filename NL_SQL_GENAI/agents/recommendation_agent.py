from dataclasses import dataclass, field
import hashlib
import json
import re


CATEGORY_SALES = "sales"
CATEGORY_CUSTOMERS = "customers"
CATEGORY_FINANCE = "finance"
CATEGORY_INVENTORY = "inventory"
CATEGORY_EMPLOYEE = "employee_information"
CATEGORY_OTHER = "other"

CATEGORY_LABELS = {
    CATEGORY_SALES: "Sales",
    CATEGORY_CUSTOMERS: "Customers",
    CATEGORY_FINANCE: "Finance",
    CATEGORY_INVENTORY: "Inventory",
    CATEGORY_EMPLOYEE: "Employee Information",
    CATEGORY_OTHER: "Other",
}

_CATEGORY_KEYWORDS = (
    (CATEGORY_SALES, {"sale", "sales", "order", "orders", "revenue", "deal", "deals", "checkout", "cart", "purchase", "purchases"}),
    (CATEGORY_CUSTOMERS, {"customer", "customers", "client", "clients", "buyer", "buyers", "member", "members", "account", "accounts", "region", "regions"}),
    (CATEGORY_FINANCE, {"finance", "financial", "payment", "payments", "invoice", "invoices", "expense", "expenses", "budget", "profit", "tax", "ledger", "billing", "transaction", "transactions", "payroll", "salary", "salaries", "bonus"}),
    (CATEGORY_INVENTORY, {"inventory", "product", "products", "item", "items", "stock", "warehouse", "sku", "supplier", "suppliers", "quantity"}),
    (CATEGORY_EMPLOYEE, {"employee", "employees", "staff", "worker", "workers", "department", "departments", "hr", "hire", "role", "designation"}),
)

_STOPWORDS_FOR_DEDUP = {
    "a", "an", "the", "show", "list", "find", "get", "me", "give", "what",
    "which", "who", "is", "are", "was", "were", "in", "of", "by", "per", "each",
    "for", "from", "to", "across", "different", "all",
}


@dataclass
class RecommendationConfig:
    """Configuration controlling recommendation volume and ranking."""

    limit: int = 4

    def clamped_limit(self):
        return max(1, min(int(self.limit), 20))


@dataclass
class QueryRecommendation:
    """Single schema-grounded query recommendation with domain category and rationale."""

    question: str
    category: str
    analysis_type: str  # time_series | relationship | comparison | ranking | aggregation | overview
    tables: list = field(default_factory=list)
    rationale: str = ""
    score: float = 0.0

    def to_dict(self):
        return {
            "question": self.question,
            "category": self.category,
            "category_label": CATEGORY_LABELS.get(self.category, self.category.title()),
            "analysis_type": self.analysis_type,
            "tables": list(self.tables),
            "rationale": self.rationale,
            "score": round(self.score, 3),
        }


@dataclass
class RecommendationBundle:
    """Full categorized set of recommendations and schema fingerprint."""

    recommendations: list = field(default_factory=list)
    schema_fingerprint: str = ""
    categories_present: list = field(default_factory=list)
    by_category: dict = field(default_factory=dict)


def compute_schema_fingerprint(schema, foreign_keys=None, table_metadata=None):
    """Build a stable hash representing tables, columns, column types, and FKs."""
    normalized_tables = {}
    for tbl in sorted((schema or {}).keys()):
        cols = list(schema[tbl])
        meta_by_col = {
            c["name"]: c.get("data_type", "")
            for c in (table_metadata or {}).get(tbl, [])
        }
        normalized_tables[tbl] = [
            [col, str(meta_by_col.get(col, "")).lower()] for col in cols
        ]
    normalized_fks = sorted(
        [
            [
                fk.get("from_table", ""),
                fk.get("from_column", ""),
                fk.get("to_table", ""),
                fk.get("to_column", ""),
            ]
            for fk in (foreign_keys or [])
        ]
    )
    payload = json.dumps(
        {"tables": normalized_tables, "fks": normalized_fks},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _normalize_for_dedup(text):
    tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_]+", text or "")
        if tok.lower() not in _STOPWORDS_FOR_DEDUP
    ]
    return " ".join(tokens)


def _table_words(table, cols):
    tokens = set(re.findall(r"[a-z0-9]+", (table or "").lower()))
    for c in cols:
        tokens.update(re.findall(r"[a-z0-9]+", c.lower()))
    return tokens


def _classify_category(table, cols=None, extra_text=""):
    words = _table_words(table, cols or [])
    words.update(re.findall(r"[a-z0-9]+", (extra_text or "").lower()))
    best_cat = CATEGORY_OTHER
    best_hits = 0
    for cat, kws in _CATEGORY_KEYWORDS:
        hits = len(words & kws)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat


def _pluralize_human(name):
    low = (name or "").replace("_", " ").strip()
    if low.endswith("y") and not low.endswith(("ay", "ey", "iy", "oy", "uy")):
        return low[:-1] + "ies"
    if not low.endswith("s"):
        return low + "s"
    return low


def _is_id_column(col_name):
    low = col_name.lower()
    return low == "id" or low.endswith("_id")


def _extract_table_profile(table, cols, metadata_rows=None):
    dtype_map = {
        row["name"]: str(row.get("data_type", "")).lower()
        for row in (metadata_rows or [])
    }
    date_cols = []
    numeric_cols = []
    dimension_cols = []
    label_col = None

    for col in cols:
        low = col.lower()
        dtype = dtype_map.get(col, "")
        if any(dt in dtype for dt in ("date", "time", "timestamp")) or re.search(
            r"(?:date|_at|timestamp|month|year)$|\bdate\b", low
        ):
            date_cols.append(col)
        elif (
            any(nt in dtype for nt in ("int", "real", "float", "double", "decimal", "numeric"))
            or any(
                k in low
                for k in ("amount", "sales", "revenue", "price", "salary", "bonus", "cost", "total", "quantity", "stock", "balance", "budget", "age", "score")
            )
        ) and not _is_id_column(col):
            numeric_cols.append(col)
        elif not _is_id_column(col):
            if label_col is None and any(k in low for k in ("name", "title", "label", "sku")):
                label_col = col
            if any(
                k in low
                for k in ("city", "region", "country", "state", "department", "category", "status", "segment", "type", "branch", "ward", "genre", "location", "tier")
            ) or any(tt in dtype for tt in ("enum",)):
                dimension_cols.append(col)

    if label_col is None:
        non_id = [c for c in cols if not _is_id_column(c) and c not in date_cols and c not in numeric_cols]
        label_col = non_id[0] if non_id else cols[0]

    return {
        "date_cols": date_cols,
        "numeric_cols": numeric_cols,
        "dimension_cols": dimension_cols,
        "label_col": label_col,
    }


def _preferred_metric(numeric_cols):
    priority = ("sales", "revenue", "amount", "total", "price", "salary", "profit", "cost", "quantity", "stock", "bonus")
    for p in priority:
        for col in numeric_cols:
            if p in col.lower():
                return col
    return numeric_cols[0] if numeric_cols else None


def _extract_tables_from_history(history, schema, last_sql=""):
    touched = []
    texts = [last_sql or ""]
    for item in history or []:
        texts.append(item.get("sql") or item.get("sql_query") or "")
        texts.append(item.get("question") or "")
    combined = " ".join(texts).lower()
    for tbl in schema or {}:
        if re.search(rf"(?<!\w)`?{re.escape(tbl.lower())}`?(?!\w)", combined):
            touched.append(tbl)
    return touched


class QueryRecommendationAgent:
    """Generates proactive, schema-grounded analytical question recommendations."""

    name = "QueryRecommendationAgent"

    def recommend(
        self,
        adapter=None,
        schema=None,
        table_metadata=None,
        foreign_keys=None,
        history=None,
        last_question="",
        last_sql="",
        last_result_meta=None,
        memory_context=None,
        exclude_questions=None,
        category_filter=None,
        limit=None,
        config=None,
        user_prefs=None,
    ):
        cfg = config or RecommendationConfig()
        max_items = (
            max(1, min(int(limit), 20))
            if limit is not None
            else cfg.clamped_limit()
        )

        active_schema = schema
        active_meta = table_metadata
        active_fks = foreign_keys
        if adapter is not None:
            if active_schema is None:
                active_schema = adapter.get_schema()
            if active_meta is None:
                try:
                    active_meta = adapter.get_table_metadata()
                except Exception:
                    active_meta = {}
            if active_fks is None:
                try:
                    active_fks = adapter.get_foreign_keys()
                except Exception:
                    active_fks = []

        active_schema = active_schema or {}
        active_meta = active_meta or {}
        active_fks = active_fks or []
        fp = compute_schema_fingerprint(active_schema, active_fks, active_meta)

        if not active_schema:
            return RecommendationBundle(
                recommendations=[],
                schema_fingerprint=fp,
                categories_present=[],
                by_category={},
            )

        profiles = {
            tbl: _extract_table_profile(tbl, cols, active_meta.get(tbl))
            for tbl, cols in active_schema.items()
            if cols
        }

        # Build deduplication set from history, last question, memory, and excluded prompts
        seen_norms = set()
        for q in [last_question] + list(exclude_questions or []):
            if q and q.strip():
                seen_norms.add(_normalize_for_dedup(q))
        for h in history or []:
            if h.get("question"):
                seen_norms.add(_normalize_for_dedup(h["question"]))
        if memory_context is not None:
            for t in getattr(memory_context, "short_term_turns", []) or []:
                if t.get("question"):
                    seen_norms.add(_normalize_for_dedup(t["question"]))

        active_tables = _extract_table_tables = _extract_table_profile_tables(
            history, active_schema, last_sql, last_question
        )

        # Build effective FKs (explicit + inferred shared *_id keys)
        effective_fks = list(active_fks)
        known_fk_pairs = {
            (fk.get("from_table"), fk.get("to_table")) for fk in effective_fks
        }
        table_list = list(active_schema.keys())
        for t1 in table_list:
            for t2 in table_list:
                if t1 == t2 or (t1, t2) in known_fk_pairs:
                    continue
                cols1 = set(active_schema[t1])
                for c2 in active_schema[t2]:
                    if c2.endswith("_id") and c2 in cols1 and c2[:-3] in {t1.lower(), t1.lower().rstrip("s")}:
                        effective_fks.append({
                            "from_table": t2,
                            "from_column": c2,
                            "to_table": t1,
                            "to_column": c2,
                        })
                        known_fk_pairs.add((t2, t1))

        candidates = []

        # 1. Relationship / cross-table contribution & breakdown opportunities
        for fk in effective_fks:
            child_tbl = fk.get("from_table")
            parent_tbl = fk.get("to_table")
            if child_tbl not in profiles or parent_tbl not in profiles:
                continue
            c_prof = profiles[child_tbl]
            p_prof = profiles[parent_tbl]
            metric = _preferred_metric(c_prof["numeric_cols"])
            parent_label = p_prof["label_col"]

            if metric:
                if "customer" in parent_tbl.lower() and metric in {"amount", "sales", "revenue", "total"}:
                    q_contrib = f"Which {parent_tbl} contributed the most {metric}?"
                else:
                    q_contrib = (
                        f"Show {parent_tbl} {parent_label} and total {child_tbl} {metric} "
                        f"grouped by {parent_label}"
                    )
                cat = _classify_category(
                    child_tbl,
                    active_schema[child_tbl],
                    extra_text=f"{parent_tbl} {metric}",
                )
                candidates.append(
                    QueryRecommendation(
                        question=q_contrib,
                        category=cat,
                        analysis_type="relationship",
                        tables=[parent_tbl, child_tbl],
                        rationale=(
                            f"Links `{parent_tbl}` and `{child_tbl}` via `{fk.get('from_column')}` "
                            f"to aggregate `{metric}`."
                        ),
                        score=0.88,
                    )
                )

                # If parent has geographic/segment dimension and child has metric -> comparison
                for dim in p_prof["dimension_cols"]:
                    q_cmp = f"Compare total {child_tbl} {metric} across {parent_tbl} {_pluralize_human(dim)}"
                    candidates.append(
                        QueryRecommendation(
                            question=q_cmp,
                            category=_classify_category(child_tbl, active_schema[child_tbl], dim),
                            analysis_type="comparison",
                            tables=[parent_tbl, child_tbl],
                            rationale=f"Compares `{child_tbl}.{metric}` across `{parent_tbl}.{dim}`.",
                            score=0.82,
                        )
                    )

            q_count = f"Count {child_tbl} for each {parent_tbl} {parent_label}"
            candidates.append(
                QueryRecommendation(
                    question=q_count,
                    category=_classify_category(parent_tbl, active_schema[parent_tbl]),
                    analysis_type="relationship",
                    tables=[parent_tbl, child_tbl],
                    rationale=f"Counts related `{child_tbl}` records per `{parent_tbl}`.",
                    score=0.72,
                )
            )

        # 2. Single-table analytical opportunities (time-series, comparisons, rankings, aggregations)
        for tbl, cols in active_schema.items():
            if tbl not in profiles:
                continue
            prof = profiles[tbl]
            cat = _classify_category(tbl, cols)
            metric = _preferred_metric(prof["numeric_cols"])
            label_col = prof["label_col"]

            # 2a. Time-based analysis (ONLY when a real date/time column exists!)
            if prof["date_cols"]:
                date_col = prof["date_cols"][0]
                if metric:
                    q_month = f"Which month had the highest {metric} in {tbl} based on {date_col}?"
                    candidates.append(
                        QueryRecommendation(
                            question=q_month,
                            category=cat,
                            analysis_type="time_series",
                            tables=[tbl],
                            rationale=f"Analyzes `{tbl}.{metric}` trends over `{date_col}`.",
                            score=0.90,
                        )
                    )
                else:
                    q_recent_cnt = f"How many {tbl} were recorded by month using {date_col}?"
                    candidates.append(
                        QueryRecommendation(
                            question=q_recent_cnt,
                            category=cat,
                            analysis_type="time_series",
                            tables=[tbl],
                            rationale=f"Tracks `{tbl}` activity over `{date_col}`.",
                            score=0.76,
                        )
                    )

            # 2b. Dimension comparisons within a single table
            for dim in prof["dimension_cols"]:
                if metric:
                    agg_word = "average" if "salary" in metric.lower() or "age" in metric.lower() else "total"
                    q_dim = f"Find the {agg_word} {metric} in each {dim} from {tbl}"
                    candidates.append(
                        QueryRecommendation(
                            question=q_dim,
                            category=cat,
                            analysis_type="comparison",
                            tables=[tbl],
                            rationale=f"Compares {agg_word} `{metric}` grouped by `{dim}`.",
                            score=0.84,
                        )
                    )
                else:
                    q_cnt = f"Find the number of {tbl} in each {dim}"
                    candidates.append(
                        QueryRecommendation(
                            question=q_cnt,
                            category=cat,
                            analysis_type="comparison",
                            tables=[tbl],
                            rationale=f"Counts `{tbl}` distribution across `{dim}`.",
                            score=0.75,
                        )
                    )

            # 2c. Rankings (top-N and bottom/low inventory)
            if metric:
                if label_col and label_col != metric:
                    q_top = f"Show top 5 {tbl} ordered by {metric} desc"
                    candidates.append(
                        QueryRecommendation(
                            question=q_top,
                            category=cat,
                            analysis_type="ranking",
                            tables=[tbl],
                            rationale=f"Ranks highest `{tbl}` entries by `{metric}`.",
                            score=0.81,
                        )
                    )
                    # Lowest stock / quantity for inventory tables
                    qty_col = next((c for c in prof["numeric_cols"] if any(k in c.lower() for k in ("stock", "quantity", "qty"))), None)
                    if qty_col and cat == CATEGORY_INVENTORY:
                        q_low = f"Show bottom 5 {tbl} ordered by {qty_col} asc"
                        candidates.append(
                            QueryRecommendation(
                                question=q_low,
                                category=CATEGORY_INVENTORY,
                                analysis_type="ranking",
                                tables=[tbl],
                                rationale=f"Highlights low-`{qty_col}` items in `{tbl}`.",
                                score=0.80,
                            )
                        )

                # Overall aggregation
                agg_fn = "average" if any(k in metric.lower() for k in ("salary", "price", "age")) else "total"
                q_agg = f"Find the {agg_fn} {metric} from {tbl}"
                candidates.append(
                    QueryRecommendation(
                        question=q_agg,
                        category=cat,
                        analysis_type="aggregation",
                        tables=[tbl],
                        rationale=f"Summarizes overall {agg_fn} `{metric}` in `{tbl}`.",
                        score=0.68,
                    )
                )

            # 2d. Specific domain classification for salary/finance/HR columns on non-obvious tables
            if any(c.lower() in {"salary", "bonus", "payroll"} for c in prof["numeric_cols"]):
                sal_col = next(c for c in prof["numeric_cols"] if c.lower() in {"salary", "payroll", "bonus"})
                candidates.append(
                    QueryRecommendation(
                        question=f"Show {tbl} earning above average {sal_col}",
                        category=CATEGORY_FINANCE if "department" not in [d.lower() for d in prof["dimension_cols"]] else CATEGORY_EMPLOYEE,
                        analysis_type="comparison",
                        tables=[tbl],
                        rationale=f"Finds `{tbl}` rows above the mean `{sal_col}`.",
                        score=0.77,
                    )
                )

            # Fallback overview when table has only basic columns
            if not prof["numeric_cols"] and not prof["dimension_cols"] and not prof["date_cols"]:
                candidates.append(
                    QueryRecommendation(
                        question=f"Show all {tbl}",
                        category=cat,
                        analysis_type="overview",
                        tables=[tbl],
                        rationale=f"Explores records stored in `{tbl}`.",
                        score=0.50,
                    )
                )

        # 3. Context boost based on active query / result / history
        active_set = set(active_tables)
        pref_tables = set(user_prefs.top_tables(limit=3)) if user_prefs else set()
        pref_cats = set(
            (getattr(user_prefs, "preferred_categories", None) or [])
            + (user_prefs.top_categories(limit=3) if user_prefs else [])
        )
        prefers_charts = bool(
            user_prefs
            and (
                getattr(user_prefs, "preferred_presentation", "auto") == "chart_first"
                or getattr(user_prefs, "preferred_chart_type", "auto") != "auto"
            )
        )
        for cand in candidates:
            cand_tables = set(cand.tables)
            if active_set:
                if cand_tables & active_set:
                    cand.score += 0.25
                if cand_tables & active_set and len(cand_tables) > 1:
                    cand.score += 0.12  # Multi-table follow-up expansion bonus
                if last_sql and "sum(" in last_sql.lower() and cand.analysis_type in {"time_series", "comparison", "relationship"}:
                    cand.score += 0.10
                if last_result_meta and last_result_meta.get("row_count", 0) > 1 and cand.analysis_type in {"ranking", "comparison"}:
                    cand.score += 0.05
            if pref_tables and (cand_tables & pref_tables):
                cand.score += 0.18
            if pref_cats and cand.category in pref_cats:
                cand.score += 0.15
            if prefers_charts and cand.analysis_type in {"time_series", "comparison", "relationship", "ranking"}:
                cand.score += 0.08

        # 4. Filter by requested category (if any), deduplicate cleanly, and diversify top-K
        deduped = []
        cand_norms_seen = set(seen_norms)
        for cand in sorted(candidates, key=lambda c: (-c.score, c.question)):
            if category_filter and category_filter != "all" and cand.category != category_filter:
                continue
            norm = _normalize_for_dedup(cand.question)
            if not norm or norm in cand_norms_seen:
                continue
            cand_norms_seen.add(norm)
            deduped.append(cand)

        # Diversify analytical types & categories across top slots when abundant candidates exist
        selected = []
        used_types = set()
        remaining = []
        for cand in deduped:
            if len(selected) >= max_items:
                break
            if cand.analysis_type not in used_types:
                selected.append(cand)
                used_types.add(cand.analysis_type)
            else:
                remaining.append(cand)
        for cand in remaining:
            if len(selected) >= max_items:
                break
            selected.append(cand)

        by_category = {}
        for cand in deduped:
            by_category.setdefault(cand.category, []).append(cand)
        categories_present = sorted(by_category.keys())

        return RecommendationBundle(
            recommendations=selected,
            schema_fingerprint=fp,
            categories_present=categories_present,
            by_category=by_category,
        )


def _extract_table_profile_tables(history, schema, last_sql, last_question):
    tables = _extract_tables_from_history(history, schema, last_sql=last_sql)
    if last_question:
        q_low = last_question.lower()
        for tbl in schema or {}:
            if tbl not in tables and re.search(rf"(?<!\w){re.escape(tbl.lower())}(?!\w)", q_low):
                tables.append(tbl)
    return tables
