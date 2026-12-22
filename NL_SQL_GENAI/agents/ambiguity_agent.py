from dataclasses import dataclass, field
import re

from model.query_generator import (
    _column_aliases,
    _mentioned_columns,
    _table_matches_list,
)


@dataclass
class ClarificationOption:
    """Selectable disambiguation interpretation presented to the user."""

    option_id: str
    label: str
    resolved_question: str
    description: str = ""

    def to_dict(self):
        return {
            "option_id": self.option_id,
            "label": self.label,
            "resolved_question": self.resolved_question,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            option_id=str(data.get("option_id", "1")),
            label=str(data.get("label", "")),
            resolved_question=str(data.get("resolved_question", "")),
            description=str(data.get("description", "")),
        )


@dataclass
class PendingClarification:
    """State preserved while awaiting the user's answer to a clarification question."""

    original_question: str
    ambiguity_type: str
    clarification_question: str
    options: list = field(default_factory=list)
    preserved_history: list = field(default_factory=list)
    asked_signatures: list = field(default_factory=list)
    signature: str = ""
    conversation_id: str = ""

    def to_dict(self):
        return {
            "original_question": self.original_question,
            "ambiguity_type": self.ambiguity_type,
            "clarification_question": self.clarification_question,
            "options": [
                opt.to_dict() if isinstance(opt, ClarificationOption) else dict(opt)
                for opt in self.options
            ],
            "preserved_history": list(self.preserved_history),
            "asked_signatures": list(self.asked_signatures),
            "signature": self.signature,
            "conversation_id": self.conversation_id,
        }

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        return cls(
            original_question=str(data.get("original_question", "")),
            ambiguity_type=str(data.get("ambiguity_type", "")),
            clarification_question=str(data.get("clarification_question", "")),
            options=[
                opt if isinstance(opt, ClarificationOption) else ClarificationOption.from_dict(opt)
                for opt in (data.get("options") or [])
            ],
            preserved_history=list(data.get("preserved_history") or []),
            asked_signatures=list(data.get("asked_signatures") or []),
            signature=str(data.get("signature", "")),
            conversation_id=str(data.get("conversation_id", "")),
        )


@dataclass
class AmbiguityResult:
    """Outcome of pre-generation ambiguity analysis."""

    is_ambiguous: bool
    ambiguity_type: str = ""
    clarification_question: str = ""
    options: list = field(default_factory=list)
    reason: str = ""
    signature: str = ""


@dataclass
class ClarificationResolution:
    """Resolved prompt and preserved context after the user replies to clarification."""

    resolved_question: str
    asked_signatures: list = field(default_factory=list)
    preserved_history: list = field(default_factory=list)
    selected_option: ClarificationOption | None = None
    clarification_applied: bool = False


_RAW_SQL_START = re.compile(
    r"^\s*(?:SELECT|WITH|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\b",
    re.IGNORECASE,
)

_DDL_OR_EXPLICIT_WRITE = re.compile(
    r"^\s*(?:create|make|build|alter|drop|add\s+column|drop\s+column|rename\s+column|"
    r"insert\s+into|add\s+(?:a\s+)?(?:new\s+)?(?:row|record|values))\b",
    re.IGNORECASE,
)

_INCOMPLETE_TRAILING_OP = re.compile(
    r"(?:"
    r"\b(?:where|whose|with|and|or)\s*|"
    r"(?:>=|<=|<>|!=|=|>|<)\s*|"
    r"\b(?:greater\s+than|more\s+than|older\s+than|above|over|"
    r"less\s+than|fewer\s+than|younger\s+than|below|under|"
    r"at\s+least|at\s+most|equal\s+to|equals|like|contains)\s*|"
    r"\bbetween\s+[A-Za-z0-9_.'\"-]+\s*"
    r")[.?!]*$",
    re.IGNORECASE,
)

_VAGUE_TIME_WORDS = re.compile(
    r"\b(recent|recently|lately|newest|oldest|previous\s+period|current\s+period|"
    r"prior\s+period|old\s+records|new\s+records)\b",
    re.IGNORECASE,
)

_EXPLICIT_TIME_WINDOW = re.compile(
    r"\b(?:\d+\s+(?:days?|weeks?|months?|years?)|last\s+(?:week|month|year)|"
    r"this\s+(?:week|month|year)|past\s+(?:week|month|year)|today|yesterday|"
    r"since\s+\d{4}|in\s+\d{4}|\d{4}-\d{2}-\d{2}|between\b)\b",
    re.IGNORECASE,
)

_VAGUE_FILTER_TERMS = re.compile(
    r"\b(expensive|cheap|affordable|high|low|large|small|big|popular|"
    r"top[\s-]performing|best[\s-]selling|underperforming|good|bad)\b",
    re.IGNORECASE,
)

_EXPLICIT_THRESHOLD_OR_RANK = re.compile(
    r"(?:>=|<=|<>|!=|=|>|<|\d+|"
    r"\b(?:top\s+\d+|bottom\s+\d+|highest|lowest|maximum|max|minimum|min|"
    r"average|avg|greater\s+than|more\s+than|less\s+than|fewer\s+than|"
    r"above|below|over|under|between)\b)",
    re.IGNORECASE,
)

_SALES_METRIC_TERMS = re.compile(
    r"\b(sales|sale|revenue|spending|purchases|orders)\b",
    re.IGNORECASE,
)

_EXTREME_RANK_TERMS = re.compile(
    r"\b(highest|lowest|top|best|worst|largest|biggest|most)\b",
    re.IGNORECASE,
)

_EXPLICIT_GRANULARITY_TERMS = re.compile(
    r"\b(individual|single|each|per|every|by\s+(?:customer|customers|product|products|"
    r"category|department|employee|employees|order|orders))\b",
    re.IGNORECASE,
)

_AMBIGUOUS_COLUMN_GROUPS = (
    ("compensation", {"salary", "bonus", "commission", "allowance", "stipend", "pay", "wage"}, {"pay", "compensation", "earnings", "income", "remuneration"}),
    ("pricing", {"price", "unit_price", "total_price", "amount", "cost", "discount", "subtotal", "tax"}, {"cost", "charge", "pricing", "fee", "price"}),
    ("date", {"created_at", "updated_at", "order_date", "ship_date", "hire_date", "joined_date", "birth_date", "payment_date", "date"}, {"date", "time", "when"}),
    ("name", {"first_name", "last_name", "full_name", "product_name", "customer_name", "employee_name", "user_name"}, {"name"}),
)


def _singularize(table_name):
    low = (table_name or "").strip().lower()
    if low.endswith("ies") and len(low) > 3:
        return low[:-3] + "y"
    if low.endswith("s") and len(low) > 1:
        return low[:-1]
    return low


def _matched_table_names(question, schema):
    lowered = (question or "").lower()
    seen = []
    for _, _, tbl in _table_matches_list(question, schema):
        if tbl not in seen:
            seen.append(tbl)
    for tbl in schema or {}:
        if tbl in seen:
            continue
        tl = tbl.lower()
        variants = {tl, tl.replace("_", " ")}
        if tl.endswith("ies") and len(tl) > 3:
            variants.add(tl[:-3] + "y")
        elif tl.endswith("s") and len(tl) > 1:
            variants.add(tl[:-1])
        if any(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", lowered) for v in variants):
            seen.append(tbl)
    return seen


def _find_date_columns(table, columns, metadata=None):
    date_cols = []
    for col_meta in (metadata or {}).get(table, []):
        if any(dt in str(col_meta.get("data_type", "")).lower() for dt in ("date", "time", "timestamp")):
            date_cols.append(col_meta["name"])
    for col in columns:
        if col not in date_cols and re.search(
            r"(?:date|_at|timestamp|time|month|year)$|\bdate\b", col, re.IGNORECASE
        ):
            date_cols.append(col)
    return date_cols


def _find_numeric_metric_column(columns, phrase=""):
    priority = ("amount", "sales", "revenue", "total", "price", "salary", "quantity", "score", "age")
    lowered_phrase = (phrase or "").lower()
    if any(k in lowered_phrase for k in ("expensive", "cheap", "affordable", "price")):
        priority = ("price", "amount", "cost", "total", "sales")
    elif any(k in lowered_phrase for k in ("popular", "best-selling", "best selling")):
        priority = ("sales", "quantity", "amount", "orders", "count")
    for key in priority:
        for col in columns:
            if key in col.lower() and not col.lower().endswith("_id") and col.lower() != "id":
                return col
    return None


def _is_standalone_new_question(reply, schema):
    tables = _matched_table_names(reply, schema)
    has_verb = bool(
        re.match(
            r"^\s*(?:show|list|find|get|select|display|return|count|calculate|"
            r"what\s+is|who\s+is|insert|update|delete|create|alter|drop)\b",
            reply,
            re.IGNORECASE,
        )
    )
    return bool(tables and has_verb and len(reply.split()) >= 3)


def _normalize_label(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _inject_table_into_question(text, table):
    """Insert a chosen table right after a leading SQL action verb to preserve trailing filters."""
    cleaned = text.strip().rstrip(".?!")
    m = re.match(
        r"^(\s*(?:show|list|find|get|select|display|return|count|fetch|retrieve)"
        r"(?:\s+(?:all|the))?\s+)(.+)$",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        return f"{m.group(1)}{table} {m.group(2)}"
    return f"Show {table} {cleaned}"


class AmbiguityDetectionAgent:
    """Detects unclear, incomplete, or multi-interpretation DB questions before SQL generation."""

    name = "AmbiguityDetectionAgent"

    def analyze(
        self,
        question,
        schema_ctx,
        intent="text_to_sql",
        history=None,
        is_follow_up=False,
        resolved_follow_up_sql=None,
        asked_signatures=None,
        adapter=None,
    ):
        text = (question or "").strip()
        if not text:
            return AmbiguityResult(is_ambiguous=False)

        # Follow-ups that ContextManager already deterministically patched are unambiguous.
        if is_follow_up and resolved_follow_up_sql:
            return AmbiguityResult(is_ambiguous=False)

        # Do not interfere with direct SQL commands or explicit DDL/INSERT inputs.
        if _RAW_SQL_START.match(text) or _DDL_OR_EXPLICIT_WRITE.match(text):
            return AmbiguityResult(is_ambiguous=False)

        asked = set(asked_signatures or [])
        full_schema = dict(getattr(schema_ctx, "full_schema", None) or {})
        foreign_keys = list(getattr(schema_ctx, "foreign_keys", None) or [])
        if adapter is not None:
            try:
                adapter_fks = adapter.get_foreign_keys()
                if adapter_fks:
                    foreign_keys = adapter_fks
            except Exception:
                pass
        if not full_schema:
            return AmbiguityResult(is_ambiguous=False)

        lowered = text.lower()
        explicit_tables = _matched_table_names(text, full_schema)

        metadata = {}
        if adapter is not None:
            try:
                metadata = adapter.get_table_metadata()
            except Exception:
                metadata = {}

        # 1. Incomplete condition detection ("where salary >", "between 100", "where city =")
        # Guard against "show employees with salary > 50000" where comparator is followed by value.
        if _INCOMPLETE_TRAILING_OP.search(text):
            # Ignore harmless trailing words only when part of normal nouns (none of the pattern matches nouns).
            if not re.search(r"\bbetween\s+\S+\s+and\s+\S+\s*[.?!]*$", lowered):
                sig = f"incomplete_condition:{_normalize_label(text)}"
                if sig not in asked:
                    return AmbiguityResult(
                        is_ambiguous=True,
                        ambiguity_type="incomplete_condition",
                        clarification_question=(
                            "Your filter condition looks incomplete. What value or full "
                            "condition should be used to finish the filter?"
                        ),
                        options=[],
                        reason="Question ends with an incomplete comparison or logical operator.",
                        signature=sig,
                    )

        # 2. Ranking / metric granularity ambiguity ("Show the highest sales", "top sales", "highest revenue")
        rank_hit = _EXTREME_RANK_TERMS.search(lowered)
        sales_hit = _SALES_METRIC_TERMS.search(lowered)
        if (
            rank_hit
            and sales_hit
            and not _EXPLICIT_GRANULARITY_TERMS.search(lowered)
            and not explicit_tables
        ):
            granularity_res = self._check_metric_granularity_ambiguity(
                text=text,
                rank_word=rank_hit.group(1).lower(),
                metric_word=sales_hit.group(1).lower(),
                full_schema=full_schema,
                foreign_keys=foreign_keys,
                asked=asked,
            )
            if granularity_res is not None:
                return granularity_res

        # 3. Undefined time periods ("Show recent orders", "customers joined recently")
        time_hit = _VAGUE_TIME_WORDS.search(lowered)
        if time_hit and not _EXPLICIT_TIME_WINDOW.search(lowered):
            phrase = time_hit.group(1).lower()
            target_tables = explicit_tables or self._candidate_tables_for_question(text, full_schema)
            # Only trigger undefined_time if a target table wasn't already resolved as a follow-up.
            sig = f"undefined_time:{','.join(sorted(target_tables)) or 'schema'}:{phrase}"
            if sig not in asked:
                date_candidates = []
                for tbl in target_tables or list(full_schema.keys()):
                    for col in _find_date_columns(tbl, full_schema[tbl], metadata=metadata):
                        date_candidates.append((tbl, col))

                if target_tables and not date_candidates:
                    return AmbiguityResult(
                        is_ambiguous=True,
                        ambiguity_type="undefined_time",
                        clarification_question=(
                            f"You asked for '{phrase}', which needs a date range, and `{', '.join(target_tables)}` "
                            "has no date/time column. Did you mean a specific column or an overall top-N limit?"
                        ),
                        options=[
                            ClarificationOption(
                                option_id="1",
                                label=f"Latest 10 records from {target_tables[0]}",
                                resolved_question=self._replace_vague_time(text, target_tables[0], limit=10),
                                description=f"Returns up to 10 rows from `{target_tables[0]}` without date filtering.",
                            )
                        ],
                        reason="Vague time phrase used on table(s) lacking a date column.",
                        signature=sig,
                    )

                options = []
                if len(date_candidates) >= 2:
                    for idx, (tbl, col) in enumerate(date_candidates[:2], start=1):
                        options.append(
                            ClarificationOption(
                                option_id=str(idx),
                                label=f"By {col} (last 30 days)",
                                resolved_question=(
                                    f"Show {tbl} where {col} is in the last 30 days"
                                ),
                                description=f"Filters `{tbl}.{col}` to the past 30 days.",
                            )
                        )
                    q_text = (
                        f"What time period do you mean by '{phrase}', and which date column "
                        f"should I filter (`{'` or `'.join(c for _, c in date_candidates[:2])}`)?"
                    )
                else:
                    tbl, date_col = date_candidates[0] if date_candidates else (target_tables[0] if target_tables else "", "date")
                    tbl_prefix = tbl or "records"
                    options = [
                        ClarificationOption(
                            option_id="1",
                            label="Last 7 days",
                            resolved_question=f"Show {tbl_prefix} where {date_col} is in the last 7 days",
                            description=f"Filters `{date_col}` to the past 7 days.",
                        ),
                        ClarificationOption(
                            option_id="2",
                            label="Last 30 days",
                            resolved_question=f"Show {tbl_prefix} where {date_col} is in the last 30 days",
                            description=f"Filters `{date_col}` to the past 30 days.",
                        ),
                        ClarificationOption(
                            option_id="3",
                            label="This month",
                            resolved_question=f"Show {tbl_prefix} where {date_col} is in this month",
                            description=f"Filters `{date_col}` to the current calendar month.",
                        ),
                    ]
                    q_text = f"What time range do you mean by '{phrase}' (e.g., last 7 days, last 30 days, or this month)?"

                return AmbiguityResult(
                    is_ambiguous=True,
                    ambiguity_type="undefined_time",
                    clarification_question=q_text,
                    options=options,
                    reason=f"Undefined time expression '{phrase}' lacks explicit date bounds.",
                    signature=sig,
                )

        # 4. Vague qualitative filter values ("Show expensive products", "high salary employees")
        vague_hit = _VAGUE_FILTER_TERMS.search(lowered)
        if vague_hit and not _EXPLICIT_THRESHOLD_OR_RANK.search(lowered):
            adj = vague_hit.group(1).lower()
            target_tables = explicit_tables or self._candidate_tables_for_question(text, full_schema)
            # Do not flag if the adjective itself matches an exact column name or category keyword.
            all_col_names = {c.lower() for cols in full_schema.values() for c in cols}
            if target_tables and adj not in all_col_names:
                primary_tbl = target_tables[0]
                metric_col = _find_numeric_metric_column(full_schema[primary_tbl], phrase=lowered)
                if metric_col:
                    sig = f"vague_filter:{primary_tbl}:{adj}:{metric_col}"
                    if sig not in asked:
                        is_low = adj in {"cheap", "affordable", "low", "small", "underperforming", "bad"}
                        direction_word = "lowest" if is_low else "highest"
                        desc_word = "asc" if is_low else "desc"
                        cmp_word = "less than" if is_low else "greater than"
                        return AmbiguityResult(
                            is_ambiguous=True,
                            ambiguity_type="vague_filter",
                            clarification_question=(
                                f"What condition defines '{adj}' in `{primary_tbl}` "
                                f"(for example, top 5 by `{metric_col}`, above/below average, or an explicit `{metric_col}` threshold)?"
                            ),
                            options=[
                                ClarificationOption(
                                    option_id="1",
                                    label=f"Top 5 {direction_word} by {metric_col}",
                                    resolved_question=f"Show {primary_tbl} ordered by {metric_col} {desc_word} limit 5",
                                    description=f"Sorts `{primary_tbl}` by `{metric_col}` {desc_word.upper()} and takes top 5.",
                                ),
                                ClarificationOption(
                                    option_id="2",
                                    label=f"{'Below' if is_low else 'Above'} average {metric_col}",
                                    resolved_question=f"Show {primary_tbl} where {metric_col} is {cmp_word} average {metric_col}",
                                    description=f"Compares `{metric_col}` against AVG(`{metric_col}`).",
                                ),
                            ],
                            reason=f"Subjective filter '{adj}' has no numeric threshold.",
                            signature=sig,
                        )

        # 5. Multiple tables match mentioned columns when no table name was given
        if not explicit_tables and not is_follow_up:
            cand_tables = self._candidate_tables_for_question(text, full_schema)
            if len(cand_tables) >= 2:
                # Only treat as ambiguous if multiple single-table candidates independently satisfy the question
                sig = f"multi_table:{','.join(sorted(cand_tables))}:{_normalize_label(text)}"
                if sig not in asked:
                    options = [
                        ClarificationOption(
                            option_id=str(idx),
                            label=f"Use table `{tbl}`",
                            resolved_question=_inject_table_into_question(text, tbl),
                            description=f"Targets the `{tbl}` table ({', '.join(full_schema[tbl][:5])}).",
                        )
                        for idx, tbl in enumerate(cand_tables[:4], start=1)
                    ]
                    return AmbiguityResult(
                        is_ambiguous=True,
                        ambiguity_type="multi_table",
                        clarification_question=(
                            f"Multiple tables match your request ({', '.join(f'`{t}`' for t in cand_tables)}). "
                            "Which table should I query?"
                        ),
                        options=options,
                        reason=f"Columns mentioned match multiple tables: {cand_tables}.",
                        signature=sig,
                    )

        # 6. Multiple columns inside matched table(s) match an ambiguous expression
        for tbl in explicit_tables or self._candidate_tables_for_question(text, full_schema):
            cols = full_schema.get(tbl, [])
            exact_cols_lower = {c.lower() for c in cols}
            for group_name, col_variants, trigger_words in _AMBIGUOUS_COLUMN_GROUPS:
                for trig in trigger_words:
                    if re.search(rf"(?<!\w){re.escape(trig)}(?!\w)", lowered):
                        # If the user explicitly wrote one exact column name verbatim (e.g. "order_date" or "salary"), skip
                        matching_cols = [c for c in cols if c.lower() in col_variants]
                        explicit_exact = [
                            c for c in matching_cols
                            if re.search(
                                rf"(?<!\w)(?:{re.escape(c.lower())}|{re.escape(c.lower().replace('_', ' '))})(?!\w)",
                                lowered,
                            )
                        ]
                        if len(matching_cols) >= 2 and len(explicit_exact) != 1:
                            sig = f"multi_column:{tbl}:{group_name}:{trig}"
                            if sig not in asked:
                                options = []
                                for idx, cand_col in enumerate(matching_cols[:4], start=1):
                                    resolved_q = re.sub(
                                        rf"(?<!\w){re.escape(trig)}(?!\w)",
                                        cand_col,
                                        text,
                                        count=1,
                                        flags=re.IGNORECASE,
                                    )
                                    options.append(
                                        ClarificationOption(
                                            option_id=str(idx),
                                            label=f"{tbl}.{cand_col}",
                                            resolved_question=resolved_q,
                                            description=f"Uses `{cand_col}` from `{tbl}`.",
                                        )
                                    )
                                return AmbiguityResult(
                                    is_ambiguous=True,
                                    ambiguity_type="multi_column",
                                    clarification_question=(
                                        f"In `{tbl}`, '{trig}' could refer to "
                                        f"{' or '.join(f'`{c}`' for c in matching_cols[:4])}. Which column did you mean?"
                                    ),
                                    options=options,
                                    reason=f"Ambiguous column phrase '{trig}' matches {matching_cols} in `{tbl}`.",
                                    signature=sig,
                                )

        # 7. Missing entity detection (only when NOT a follow-up and NO table or column matched at all)
        if not is_follow_up and not explicit_tables:
            cand_tables = self._candidate_tables_for_question(text, full_schema)
            if not cand_tables:
                # Special check: did user say "show/list/get/find all <unknown>" or generic words ("records", "top 5", "highest value")?
                sig = f"missing_entity:{_normalize_label(text)}"
                if sig not in asked:
                    available = list(full_schema.keys())
                    options = [
                        ClarificationOption(
                            option_id=str(idx),
                            label=f"Query `{tbl}`",
                            resolved_question=f"Show all {tbl}",
                            description=f"Columns: {', '.join(full_schema[tbl][:5])}",
                        )
                        for idx, tbl in enumerate(available[:4], start=1)
                    ]
                    return AmbiguityResult(
                        is_ambiguous=True,
                        ambiguity_type="missing_entity",
                        clarification_question=(
                            "I could not match a table or column in the active database from your question. "
                            f"Which table should I use ({', '.join(f'`{t}`' for t in available)})?"
                        ),
                        options=options,
                        reason="No database table or column matched the prompt.",
                        signature=sig,
                    )

        return AmbiguityResult(is_ambiguous=False)

    def resolve_clarification_reply(self, user_reply, pending, schema=None, foreign_keys=None):
        """Merge a user's clarification reply with the original pending context."""
        pending_obj = PendingClarification.from_dict(pending)
        reply = (user_reply or "").strip()
        asked = list(dict.fromkeys(list(pending_obj.asked_signatures) + ([pending_obj.signature] if pending_obj.signature else [])))
        schema = schema or {}

        if not reply:
            return ClarificationResolution(
                resolved_question=pending_obj.original_question,
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                clarification_applied=False,
            )

        # 1. Exact option number match ("1", "option 1", "#2")
        num_match = re.fullmatch(r"\s*(?:option\s+|#)?(\d+)\s*[.?!]*\s*", reply, re.IGNORECASE)
        if num_match:
            wanted_id = num_match.group(1)
            for opt in pending_obj.options:
                if opt.option_id == wanted_id:
                    return ClarificationResolution(
                        resolved_question=opt.resolved_question,
                        asked_signatures=asked,
                        preserved_history=list(pending_obj.preserved_history),
                        selected_option=opt,
                        clarification_applied=True,
                    )

        # 2. Label match or strong semantic overlap with one ClarificationOption
        norm_reply = _normalize_label(reply)
        reply_tokens = set(norm_reply.split())
        best_opt = None
        best_score = 0.0
        second_score = 0.0
        for opt in pending_obj.options:
            norm_label = _normalize_label(opt.label)
            norm_resolved = _normalize_label(opt.resolved_question)
            if norm_reply == norm_label or norm_reply == norm_resolved:
                return ClarificationResolution(
                    resolved_question=opt.resolved_question,
                    asked_signatures=asked,
                    preserved_history=list(pending_obj.preserved_history),
                    selected_option=opt,
                    clarification_applied=True,
                )
            opt_tokens = set(norm_label.split())
            if reply_tokens and opt_tokens:
                overlap = len(reply_tokens & opt_tokens) / max(1, len(reply_tokens | opt_tokens))
                if overlap > best_score:
                    second_score = best_score
                    best_score = overlap
                    best_opt = opt
                elif overlap > second_score:
                    second_score = overlap

        if best_opt is not None and best_score >= 0.45 and (best_score - second_score) >= 0.15:
            return ClarificationResolution(
                resolved_question=best_opt.resolved_question,
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                selected_option=best_opt,
                clarification_applied=True,
            )

        # 3. If user typed a completely new standalone full query targeting schema tables, let it run directly
        if _is_standalone_new_question(reply, schema):
            return ClarificationResolution(
                resolved_question=reply,
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                clarification_applied=True,
            )

        # 4. Fragment clarification completion based on ambiguity type
        orig = pending_obj.original_question.strip().rstrip(".?!")
        atype = pending_obj.ambiguity_type
        matched_tables = _matched_table_names(reply, schema)

        if atype in {"multi_table", "missing_entity"} and matched_tables:
            chosen = matched_tables[0]
            if len(_mentioned_columns(orig, schema.get(chosen, []))) > 0:
                combined = _inject_table_into_question(orig, chosen)
            else:
                combined = f"Show all {chosen}"
            return ClarificationResolution(
                resolved_question=combined,
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                clarification_applied=True,
            )

        if atype == "undefined_time":
            cleaned = self._replace_vague_time(orig, replacement=reply)
            return ClarificationResolution(
                resolved_question=cleaned,
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                clarification_applied=True,
            )

        if atype == "vague_filter":
            combined = re.sub(_VAGUE_FILTER_TERMS, "", orig, count=1).strip()
            combined = re.sub(r"\s{2,}", " ", combined)
            return ClarificationResolution(
                resolved_question=f"{combined} where {reply}".strip(),
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                clarification_applied=True,
            )

        if atype == "incomplete_condition":
            # Avoid duplicating comparative tail if user supplied a full condition
            if re.search(r"(?:>=|<=|<>|!=|=|>|<)\s*$", orig) or re.search(r"\bwhere\b", orig, re.IGNORECASE):
                combined = f"{orig} {reply}".strip()
            else:
                combined = f"{orig} where {reply}".strip()
            return ClarificationResolution(
                resolved_question=combined,
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                clarification_applied=True,
            )

        if atype == "multi_column":
            combined = f"{orig} using {reply}".strip()
            return ClarificationResolution(
                resolved_question=combined,
                asked_signatures=asked,
                preserved_history=list(pending_obj.preserved_history),
                clarification_applied=True,
            )

        # Fallback combination preserving both original request and user clarification
        return ClarificationResolution(
            resolved_question=f"{orig} ({reply})",
            asked_signatures=asked,
            preserved_history=list(pending_obj.preserved_history),
            clarification_applied=True,
        )

    def _candidate_tables_for_question(self, text, full_schema):
        scored = []
        for table, cols in full_schema.items():
            matched = _mentioned_columns(text, cols)
            if matched:
                scored.append((len(matched), table))
        if not scored:
            return []
        best = max(score for score, _ in scored)
        return [table for score, table in scored if score == best]

    def _replace_vague_time(self, text, table="", limit=None, replacement=""):
        cleaned = re.sub(_VAGUE_TIME_WORDS, "", text).strip()
        cleaned = re.sub(r"\s{2,}", " ", cleaned).rstrip(".?!")
        if limit is not None:
            base = f"Show {table}" if table else cleaned
            return f"{base} limit {limit}".strip()
        if replacement:
            return f"{cleaned} {replacement}".strip()
        return cleaned

    def _check_metric_granularity_ambiguity(
        self,
        text,
        rank_word,
        metric_word,
        full_schema,
        foreign_keys,
        asked,
    ):
        # Find transactional table holding sales/amount/revenue AND a linked entity (customer/product/category)
        tx_table = None
        tx_metric_col = None
        for tbl, cols in full_schema.items():
            if tbl.lower() in {"orders", "sales", "transactions", "order_items", "invoices"}:
                col = next(
                    (c for c in cols if c.lower() in {"amount", "sales", "total_sales", "revenue", "total_amount", "price"}),
                    None,
                )
                if col:
                    tx_table = tbl
                    tx_metric_col = col
                    break

        if not tx_table:
            return None

        # Locate parent entity linked via FK (prefer customer/client, then product/category)
        parent_table = None
        for preferred in ("customer", "client", "user", "product", "employee", "store"):
            for fk in foreign_keys:
                if fk.get("from_table") == tx_table and preferred in fk.get("to_table", "").lower():
                    parent_table = fk["to_table"]
                    break
            if parent_table:
                break
        if not parent_table:
            for fk in foreign_keys:
                if fk.get("from_table") == tx_table and fk.get("to_table") in full_schema:
                    parent_table = fk["to_table"]
                    break
        if not parent_table:
            for cand in full_schema:
                if cand != tx_table and any(k in cand.lower() for k in ("customer", "client", "product")):
                    shared = set(full_schema[cand]) & set(full_schema[tx_table])
                    if any(c.lower().endswith("_id") or c.lower() == "id" for c in shared):
                        parent_table = cand
                        break

        if not parent_table:
            return None

        sig = f"metric_granularity:{tx_table}:{parent_table}:{metric_word}"
        if sig in asked:
            return None

        is_low = rank_word in {"lowest", "least", "worst"}
        dir_word = "ascending" if is_low else "descending"
        extreme_adj = "lowest" if is_low else "highest"

        parent_singular = _singularize(parent_table)
        p_cols = full_schema[parent_table]
        label_col = next((c for c in p_cols if "name" in c.lower()), p_cols[0])

        opt_individual = ClarificationOption(
            option_id="1",
            label=f"{extreme_adj.capitalize()} individual sale",
            resolved_question=(
                f"Show {tx_table} ordered by {tx_metric_col} {dir_word} limit 1"
            ),
            description=f"Finds the single record in `{tx_table}` with the {extreme_adj} `{tx_metric_col}`.",
        )
        opt_grouped = ClarificationOption(
            option_id="2",
            label=f"{parent_singular.capitalize()} with the {extreme_adj} total {metric_word}",
            resolved_question=(
                f"Show {parent_table} {label_col} and total {tx_table} {tx_metric_col} "
                f"grouped by {label_col} ordered by total_value {dir_word} limit 1"
            ),
            description=(
                f"Joins `{parent_table}` and `{tx_table}`, sums `{tx_metric_col}` per {parent_singular}, "
                f"and returns the {extreme_adj} total."
            ),
        )
        clar_q = (
            f"Do you mean the {extreme_adj} individual sale or the {parent_singular} with the "
            f"{extreme_adj} total {metric_word}?"
        )
        return AmbiguityResult(
            is_ambiguous=True,
            ambiguity_type="metric_granularity",
            clarification_question=clar_q,
            options=[opt_individual, opt_grouped],
            reason=(
                f"'{rank_word} {metric_word}' can mean an individual row in `{tx_table}` "
                f"or an aggregate per `{parent_singular}`."
            ),
            signature=sig,
        )
