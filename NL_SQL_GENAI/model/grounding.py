import re
from dataclasses import dataclass, field


_WORD_NUMBERS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "fifteen": "15",
    "twenty": "20",
    "twenty-five": "25",
    "thirty": "30",
    "fifty": "50",
    "hundred": "100",
}


def _table_aliases(table):
    normalized = table.lower().replace("_", " ")
    aliases = {table.lower(), normalized}
    if normalized.endswith("ies"):
        aliases.add(normalized[:-3] + "y")
    elif normalized.endswith("s"):
        aliases.add(normalized[:-1])
    return aliases


def _column_aliases(column):
    lowered = column.lower()
    aliases = {lowered, lowered.replace("_", " ")}
    if lowered.endswith("y"):
        aliases.add(lowered[:-1] + "ies")
    elif not lowered.endswith("s"):
        aliases.add(lowered + "s")
    if lowered.endswith("_id"):
        aliases.add(lowered[:-3] + " id")
    if lowered == "salary":
        aliases.update({"pay", "paid", "wage", "wages", "compensation"})
    elif lowered == "department":
        aliases.update({"dept", "departments"})
    elif lowered == "price":
        aliases.update({"cost", "costs"})
    elif lowered == "amount":
        aliases.update({"total", "amounts"})
    return aliases


def _infer_col_type_and_constraints(table, col, table_metadata=None, col_idx=0):
    """Return compact type and constraint tokens for schema grounding."""
    if table_metadata and table in table_metadata:
        for row in table_metadata[table]:
            if row.get("name", "").lower() == col.lower():
                dtype = str(row.get("data_type", "text")).lower()
                if any(t in dtype for t in ("int", "serial")):
                    t_tok = "int"
                elif any(t in dtype for t in ("real", "float", "double", "decimal", "numeric")):
                    t_tok = "real"
                elif any(t in dtype for t in ("date", "time")):
                    t_tok = "date"
                elif "bool" in dtype:
                    t_tok = "bool"
                else:
                    t_tok = "text"
                tags = [t_tok]
                if row.get("key") == "PRI":
                    tags.append("pk")
                if row.get("nullable") is False and row.get("key") != "PRI":
                    tags.append("not_null")
                return " ".join(tags)

    cl = col.lower()
    if col_idx == 0 and (cl == "id" or cl.endswith("_id")):
        return "int pk"
    if cl.endswith("_id") or cl in {"age", "quantity", "pages", "days", "year", "count", "units"}:
        return "int"
    if any(k in cl for k in ("salary", "price", "sales", "amount", "bill", "charge", "score", "tax", "budget", "mileage", "revenue", "total", "rate")):
        return "real"
    if any(k in cl for k in ("date", "_at", "timestamp", "month", "created", "updated")):
        return "date"
    return "text"


def _infer_foreign_keys(ordered_tables, schema, explicit_fks=None):
    """Combine explicit FKs with inferred shared *_id primary-foreign key links."""
    fks = []
    seen = set()
    for fk in explicit_fks or []:
        ft, fc, tt, tc = (
            fk.get("from_table"),
            fk.get("from_column"),
            fk.get("to_table"),
            fk.get("to_column"),
        )
        if ft in schema and tt in schema and fc in schema[ft] and tc in schema[tt]:
            key = (ft.lower(), fc.lower(), tt.lower(), tc.lower())
            if key not in seen:
                seen.add(key)
                fks.append((ft, fc, tt, tc))

    for t1 in ordered_tables:
        cols1 = schema.get(t1, [])
        for t2 in ordered_tables:
            if t1 == t2:
                continue
            cols2 = schema.get(t2, [])
            for c1 in cols1:
                if c1.endswith("_id") and c1 in cols2:
                    t2_stem = t2.lower().rstrip("s")
                    if c1[:-3].lower() in {t2.lower(), t2_stem}:
                        key = (t1.lower(), c1.lower(), t2.lower(), c1.lower())
                        if key not in seen:
                            seen.add(key)
                            fks.append((t1, c1, t2, c1))
    return fks


@dataclass
class GroundingBindings:
    """Maps canonical placeholder tokens (<tbl_i>, <col_j>, <str_k>, <num_m>) to live entities."""

    table_to_token: dict = field(default_factory=dict)
    token_to_table: dict = field(default_factory=dict)
    column_to_token: dict = field(default_factory=dict)
    token_to_column: dict = field(default_factory=dict)
    str_to_token: dict = field(default_factory=dict)
    token_to_str: dict = field(default_factory=dict)
    num_to_token: dict = field(default_factory=dict)
    token_to_num: dict = field(default_factory=dict)
    table_column_to_token: dict = field(default_factory=dict)
    token_to_table_column: dict = field(default_factory=dict)

    def placeholder_tokens(self):
        return (
            set(self.token_to_table)
            | set(self.token_to_column)
            | set(self.token_to_table_column)
            | set(self.token_to_str)
            | set(self.token_to_num)
        )


def _match_spans(text, alias_to_canonical):
    """Find non-overlapping longest matches of schema aliases in text."""
    candidates = []
    lowered = text.lower()
    for alias, canonical in sorted(alias_to_canonical.items(), key=lambda x: len(x[0]), reverse=True):
        pattern = re.sub(r"\s+", lambda _: r"[\s_-]+", re.escape(alias))
        for match in re.finditer(rf"(?<!\w){pattern}(?!\w)", lowered):
            candidates.append((match.start(), match.end(), canonical))

    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    accepted = []
    occupied_end = -1
    for start, end, canonical in candidates:
        if start >= occupied_end:
            accepted.append((start, end, canonical))
            occupied_end = end
    return accepted


def _extract_unquoted_string_cues(question, schema, occupied_ranges, sample_values=None):
    """Identify likely unquoted filter string values (e.g., 'from Chennai', 'Hybrid fuel_type', 'ICU ward')."""
    all_schema_words = set()
    all_col_tokens = []
    for table, cols in schema.items():
        all_schema_words.update(_table_aliases(table))
        for col in cols:
            all_schema_words.update(_column_aliases(col))
            all_col_tokens.append(col)

    stop_words = {
        "the", "a", "an", "each", "every", "all", "table", "row", "rows",
        "descending", "ascending", "desc", "asc", "order", "sort", "group",
        "limit", "null", "not", "and", "or", "between", "where", "with",
        "average", "mean", "highest", "lowest", "maximum", "minimum",
        "any", "some", "their", "this", "that", "those", "these",
        "is", "are", "was", "were", "have", "has", "had",
    } | all_schema_words

    cues = []

    def _overlaps(s, e):
        return any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied_ranges) or any(
            not (e <= cs or s >= ce) for cs, ce, _ in cues
        )

    # 0. Exact live sample value matches from database (if available)
    if sample_values:
        flat_samples = []
        for tbl_samples in sample_values.values():
            for vals in tbl_samples.values():
                for v in vals:
                    sv = str(v).strip()
                    if len(sv) >= 2 and sv.lower() not in stop_words:
                        flat_samples.append(sv)
        for sv in sorted(set(flat_samples), key=len, reverse=True):
            for m in re.finditer(rf"(?<!\w){re.escape(sv)}(?!\w)", question, re.IGNORECASE):
                s, e = m.span()
                if not _overlaps(s, e):
                    cues.append((s, e, sv))

    # 1. Prefix / suffix / contains patterns
    for match in re.finditer(r"\b(?:starts?|begins?)\s+with\s+([A-Za-z0-9])\b", question, re.IGNORECASE):
        s, e = match.span(1)
        if not _overlaps(s, e):
            cues.append((s, e, f"{match.group(1)}%"))

    # 2. Value right before a known column/category noun (e.g. "in Hybrid fuel_type", "to ICU ward")
    col_suffix_words = {
        "department", "team", "category", "city", "status", "ward", "genre",
        "fuel_type", "fuel type", "grade", "vendor", "region", "country", "type",
    }
    for col in all_col_tokens:
        col_suffix_words.add(col.lower())
        col_suffix_words.add(col.lower().replace("_", " "))
    suffix_alt = "|".join(re.escape(w) for w in sorted(col_suffix_words, key=len, reverse=True))

    patterns = (
        rf"\b(?:in|to|of|for|with|from)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_.'-]{{0,30}})\s+(?:{suffix_alt})\b",
        r"\b(?:from|city|named|called|located\s+in|based\s+in|belong\s+to|assigned\s+to)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_.'-]{1,30}?)(?=\s+(?:and|or|order|sort|group|limit|with|where|ward|department|city|category)\b|[.,;?!]|$)",
        r"\b(?:equals?|equal\s+to|is|=)\s+(?:to\s+)?([A-Za-z][A-Za-z0-9_.'-]{1,30}?)(?=\s+(?:and|or|order|sort|group|limit|where)\b|[.,;?!]|$)",
        r"\b(?:change|modify|edit|set)\s+(?:the\s+)?[A-Za-z_][A-Za-z0-9_]*\s+(?:to|is)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_.'-]{1,30}?)(?=\s+(?:where|whose|with|and|or|for|in|on|from|[.,;?!]|$))",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, question, re.IGNORECASE):
            s, e = match.span(1)
            raw_val = match.group(1).strip()
            if raw_val.lower() in stop_words:
                continue
            if _overlaps(s, e):
                continue
            cues.append((s, e, raw_val))
    return cues


def build_schema_prompt_and_bindings(
    question,
    schema,
    dialect="sqlite",
    sql=None,
    table_metadata=None,
    foreign_keys=None,
    sample_values=None,
    use_table_specific_columns=True,
    structured_intent=None,
):
    """Delexicalize question (and optional gold SQL) against rich schema metadata into canonical tokens."""
    bindings = GroundingBindings()

    # 1. Rank tables: matched in question/sql first, then remaining tables
    table_alias_map = {}
    for table in schema:
        for alias in _table_aliases(table):
            table_alias_map[alias] = table

    q_table_spans = _match_spans(question, table_alias_map)
    matched_tables = []
    for _, _, table in q_table_spans:
        if table not in matched_tables:
            matched_tables.append(table)
    if sql:
        for _, _, table in _match_spans(sql, table_alias_map):
            if table not in matched_tables:
                matched_tables.append(table)

    # Also prioritize tables whose columns are mentioned in the question
    for table, cols in schema.items():
        if table in matched_tables:
            continue
        col_alias_map = {}
        for col in cols:
            for alias in _column_aliases(col):
                col_alias_map[alias] = col
        if _match_spans(question, col_alias_map):
            matched_tables.append(table)

    ordered_tables = matched_tables + [t for t in schema if t not in matched_tables]
    for idx, table in enumerate(ordered_tables[:8]):
        tok = f"<tbl_{idx}>"
        bindings.table_to_token[table] = tok
        bindings.token_to_table[tok] = table

    # 2. Rank columns: mentioned in question/sql first, then rest from active tables
    col_alias_map = {}
    for table in ordered_tables[:8]:
        for col in schema[table]:
            for alias in _column_aliases(col):
                col_alias_map.setdefault(alias, col)

    q_col_spans = _match_spans(question, col_alias_map)
    matched_cols = []
    for _, _, col in q_col_spans:
        if col not in matched_cols:
            matched_cols.append(col)
    if sql:
        for _, _, col in _match_spans(sql, col_alias_map):
            if col not in matched_cols:
                matched_cols.append(col)

    ordered_cols = list(matched_cols)
    for table in ordered_tables[:8]:
        for col in schema[table]:
            if col not in ordered_cols:
                ordered_cols.append(col)

    for idx, col in enumerate(ordered_cols[:24]):
        tok = f"<col_{idx}>"
        bindings.column_to_token[col] = tok
        bindings.token_to_column[tok] = col

    if use_table_specific_columns:
        table_col_idx = 24
        for table in ordered_tables[:6]:
            for col in schema[table]:
                if table_col_idx >= 48:
                    break
                tok = f"<col_{table_col_idx}>"
                bindings.table_column_to_token[(table, col)] = tok
                bindings.token_to_table_column[tok] = (table, col)
                table_col_idx += 1
            if table_col_idx >= 48:
                break

    # 3. Extract quoted string literals, numbers, spelled-out numbers, and unquoted string cues
    occupied = [(s, e) for s, e, _ in q_table_spans + q_col_spans]

    replacements = []
    for s, e, table in q_table_spans:
        if table in bindings.table_to_token:
            replacements.append((s, e, bindings.table_to_token[table]))
    for s, e, col in q_col_spans:
        if col in bindings.column_to_token:
            replacements.append((s, e, bindings.column_to_token[col]))

    # Quoted strings
    for match in re.finditer(r"'((?:''|[^'])*)'|\"([^\"]*)\"", question):
        s, e = match.span()
        val = match.group(1) if match.group(1) is not None else match.group(2)
        val = val.replace("''", "'")
        if val not in bindings.str_to_token:
            if len(bindings.str_to_token) >= 12:
                continue
            tok = f"<str_{len(bindings.str_to_token)}>"
            bindings.str_to_token[val] = tok
            bindings.token_to_str[tok] = val
        replacements.append((s, e, bindings.str_to_token[val]))
        occupied.append((s, e))

    # Numeric literals
    for match in re.finditer(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)", question):
        s, e = match.span()
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            continue
        raw_num = match.group(0).replace(",", "")
        if raw_num not in bindings.num_to_token:
            if len(bindings.num_to_token) >= 12:
                continue
            tok = f"<num_{len(bindings.num_to_token)}>"
            bindings.num_to_token[raw_num] = tok
            bindings.token_to_num[tok] = raw_num
        replacements.append((s, e, bindings.num_to_token[raw_num]))
        occupied.append((s, e))

    # Spelled-out numbers in numeric contexts (e.g., "top five customers", "at least three")
    word_alt = "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    spelled_pat = rf"\b(?:top|first|last|bottom|limit|least|most|than|above|below|over|under|equals?|exceeds?)\s+({word_alt})\b|\b({word_alt})\s+(?:highest|lowest|top|bottom|best|worst|most|records?|rows?)\b"
    for match in re.finditer(spelled_pat, question, re.IGNORECASE):
        grp_idx = 1 if match.group(1) is not None else 2
        s, e = match.span(grp_idx)
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            continue
        raw_num = _WORD_NUMBERS[match.group(grp_idx).lower()]
        if raw_num not in bindings.num_to_token:
            if len(bindings.num_to_token) >= 12:
                continue
            tok = f"<num_{len(bindings.num_to_token)}>"
            bindings.num_to_token[raw_num] = tok
            bindings.token_to_num[tok] = raw_num
        replacements.append((s, e, bindings.num_to_token[raw_num]))
        occupied.append((s, e))

    # Unquoted string value cues
    for s, e, val in _extract_unquoted_string_cues(question, schema, occupied, sample_values=sample_values):
        existing = next((k for k in bindings.str_to_token if k.lower() == val.lower()), None)
        if existing is None:
            if len(bindings.str_to_token) >= 12:
                continue
            tok = f"<str_{len(bindings.str_to_token)}>"
            bindings.str_to_token[val] = tok
            bindings.token_to_str[tok] = val
            existing = val
        replacements.append((s, e, bindings.str_to_token[existing]))
        occupied.append((s, e))

    canonical_question = _apply_span_replacements(question, replacements)

    # 4. Build rich structured schema header (dialect, tables, column types/PKs, and FK relationships)
    table_parts = []
    shown_tables = ordered_tables[:6]
    for table in shown_tables:
        if table not in bindings.table_to_token:
            continue
        t_tok = bindings.table_to_token[table]
        col_descs = []
        for col_idx, col in enumerate(schema[table]):
            if col in bindings.column_to_token:
                type_tag = _infer_col_type_and_constraints(
                    table, col, table_metadata=table_metadata, col_idx=col_idx
                )
                col_tok = bindings.table_column_to_token.get(
                    (table, col),
                    bindings.column_to_token[col],
                )
                col_descs.append(f"{col_tok} {type_tag}")
        table_parts.append(f"{t_tok} ( {' , '.join(col_descs)} )")

    fk_links = _infer_foreign_keys(shown_tables, schema, explicit_fks=foreign_keys)
    fk_parts = []
    for ft, fc, tt, tc in fk_links[:6]:
        if ft in bindings.table_to_token and tt in bindings.table_to_token and fc in bindings.column_to_token and tc in bindings.column_to_token:
            fk_parts.append(
                f"{bindings.table_to_token[ft]}.{bindings.column_to_token[fc]} -> "
                f"{bindings.table_to_token[tt]}.{bindings.column_to_token[tc]}"
            )

    fk_segment = f" fk {' ; '.join(fk_parts)}" if fk_parts else ""
    operation = str(
        (structured_intent or {}).get("operation") or ""
    ).upper()
    structured_segment = (
        _canonicalize_structured_intent(structured_intent, bindings, schema)
        if operation in {"INSERT", "UPDATE", "DELETE", "CREATE_TABLE", "ALTER_TABLE", "DROP_TABLE"}
        else ""
    )
    canonical_source = (
        f"dialect {dialect.lower()} tables {' ; '.join(table_parts)}{fk_segment} "
        f"question {canonical_question}"
        + (f" structured {structured_segment}" if structured_segment else "")
    )

    canonical_target = None
    if sql is not None:
        canonical_target = _delexicalize_sql(sql, bindings)

    return canonical_source, canonical_target, bindings


def _canonicalize_structured_intent(structured_intent, bindings, schema):
    """Render schema-grounded structured intent without exposing JSON field-name values."""
    if not isinstance(structured_intent, dict):
        return ""

    def _value_token(value):
        if value is None:
            return "NULL"
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        if isinstance(value, (int, float)):
            raw = str(value)
            if raw not in bindings.num_to_token:
                if len(bindings.num_to_token) >= 12:
                    return raw
                tok = f"<num_{len(bindings.num_to_token)}>"
                bindings.num_to_token[raw] = tok
                bindings.token_to_num[tok] = raw
            return bindings.num_to_token[raw]
        raw = str(value)
        existing = next(
            (key for key in bindings.str_to_token if key.lower() == raw.lower()),
            None,
        )
        if existing is not None:
            return bindings.str_to_token[existing]
        if len(bindings.str_to_token) >= 12:
            return raw
        tok = f"<str_{len(bindings.str_to_token)}>"
        bindings.str_to_token[raw] = tok
        bindings.token_to_str[tok] = raw
        return tok

    def _column_token(name):
        return bindings.column_to_token.get(
            name,
            next(
                (
                    bindings.column_to_token[col]
                    for cols in schema.values()
                    for col in cols
                    if col.lower() == str(name).lower()
                ),
                str(name),
            ),
        )

    parts = []
    operation = str(structured_intent.get("operation") or "").upper()
    if operation:
        parts.append(f"operation {operation}")

    table = structured_intent.get("table")
    if table:
        parts.append(f"table {bindings.table_to_token.get(table, table)}")

    assignments = structured_intent.get("assignments") or {}
    if isinstance(assignments, dict) and assignments:
        parts.append(
            "assignments "
            + " ; ".join(
                f"{_column_token(col)}={_value_token(value)}"
                for col, value in assignments.items()
            )
        )

    conditions = structured_intent.get("conditions") or []
    if isinstance(conditions, list) and conditions:
        condition_parts = []
        for condition in conditions:
            if not isinstance(condition, dict):
                continue
            column = _column_token(condition.get("column"))
            operator = str(condition.get("operator") or "=")
            condition_parts.append(
                f"{column}{operator}{_value_token(condition.get('value'))}"
            )
        if condition_parts:
            parts.append("conditions " + " ; ".join(condition_parts))

    for key, label in (
        ("group_by", "group_by"),
        ("order_by", "order_by"),
        ("aggregations", "aggregations"),
    ):
        values = structured_intent.get(key) or []
        if values:
            parts.append(f"{label} {' ; '.join(str(value) for value in values)}")

    limit = structured_intent.get("limit")
    if limit is not None:
        parts.append(f"limit {_value_token(limit)}")

    return " ".join(parts)


def _apply_span_replacements(text, replacements):
    replacements = sorted(replacements, key=lambda item: item[0])
    filtered = []
    last_end = -1
    for start, end, token in replacements:
        if start >= last_end:
            filtered.append((start, end, token))
            last_end = end

    out = text
    for start, end, token in reversed(filtered):
        out = out[:start] + f" {token} " + out[end:]
    return re.sub(r"\s+", " ", out).strip()


def _delexicalize_sql(sql, bindings):
    """Convert a concrete SQL query into canonical placeholder form for training."""
    replacements = []
    occupied = []

    # Quoted strings first so identifiers inside strings aren't touched
    for match in re.finditer(r"'((?:''|[^'])*)'", sql):
        s, e = match.span()
        val = match.group(1).replace("''", "'")
        existing = next((k for k in bindings.str_to_token if k.lower() == val.lower()), None)
        if existing is not None:
            replacements.append((s, e, bindings.str_to_token[existing]))
            occupied.append((s, e))

    # Numbers
    for match in re.finditer(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)", sql):
        s, e = match.span()
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            continue
        raw_num = match.group(0)
        if raw_num in bindings.num_to_token:
            replacements.append((s, e, bindings.num_to_token[raw_num]))
            occupied.append((s, e))

    # Fully qualified table-column identifiers must retain their table identity.
    for (table, col), tok in bindings.table_column_to_token.items():
        pattern = (
            rf"`?{re.escape(table)}`?\s*\.\s*"
            rf"`?{re.escape(col)}`?"
        )
        for match in re.finditer(pattern, sql, re.IGNORECASE):
            s, e = match.span()
            if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
                continue
            replacements.append((s, e, tok))
            occupied.append((s, e))

    # Table and unqualified column identifiers (handle backticks too)
    ident_map = {}
    for col, tok in bindings.column_to_token.items():
        ident_map[col.lower()] = tok
    for table, tok in bindings.table_to_token.items():
        ident_map[table.lower()] = tok

    for match in re.finditer(r"`([A-Za-z_][A-Za-z0-9_]*)`|(?<!\w)([A-Za-z_][A-Za-z0-9_]*)(?!\w)", sql):
        s, e = match.span()
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            continue
        ident = (match.group(1) or match.group(2)).lower()
        if ident in ident_map:
            replacements.append((s, e, ident_map[ident]))
            occupied.append((s, e))

    return _apply_span_replacements(sql, replacements)


_SQL_UPPERCASE_KEYWORDS = (
    "SELECT", "DISTINCT", "FROM", "WHERE", "AND", "OR", "NOT", "IN", "LIKE",
    "BETWEEN", "IS", "NULL", "AS", "JOIN", "INNER JOIN", "LEFT JOIN", "RIGHT JOIN",
    "CROSS JOIN", "ON", "GROUP BY", "HAVING", "ORDER BY", "ASC", "DESC",
    "LIMIT", "OFFSET", "COUNT", "AVG", "SUM", "MAX", "MIN",
    "COALESCE", "IFNULL", "NULLIF", "ROUND", "ABS", "LOWER", "UPPER",
    "LENGTH", "SUBSTR", "SUBSTRING", "STRFTIME", "DATE_FORMAT", "YEAR", "MONTH", "DAY",
    "CASE", "WHEN", "THEN", "ELSE", "END", "WITH", "RECURSIVE",
    "OVER", "PARTITION BY", "ROW_NUMBER", "RANK", "DENSE_RANK",
    "UNION ALL", "UNION", "INTERSECT", "EXCEPT", "EXISTS",
    "INSERT INTO", "VALUES", "UPDATE", "SET", "DELETE FROM", "REPLACE INTO",
    "ON CONFLICT", "DO UPDATE", "ON DUPLICATE KEY UPDATE",
    "CREATE TABLE", "ALTER TABLE", "ADD COLUMN", "DROP COLUMN", "RENAME COLUMN",
    "TO", "DROP TABLE", "TRUNCATE TABLE", "CREATE INDEX", "DROP INDEX",
    "PRIMARY KEY", "FOREIGN KEY", "REFERENCES", "UNIQUE", "DEFAULT", "NOT NULL",
    "INTEGER", "TEXT", "REAL", "VARCHAR", "INT", "DECIMAL", "DATE", "DATETIME", "BOOLEAN",
)


def reconstruct_sql(canonical_sql, bindings, quote_identifiers=True):
    """Replace canonical placeholders back with concrete identifiers and literals."""
    sql = canonical_sql.strip().rstrip(";").strip()

    for tok, table in bindings.token_to_table.items():
        replacement = f"`{table}`" if quote_identifiers else table
        sql = re.sub(re.escape(tok), lambda _, r=replacement: r, sql, flags=re.IGNORECASE)

    for tok, (table, col) in bindings.token_to_table_column.items():
        if quote_identifiers:
            replacement = f"`{table}`.`{col}`"
        else:
            replacement = f"{table}.{col}"
        sql = re.sub(re.escape(tok), lambda _, r=replacement: r, sql, flags=re.IGNORECASE)

    for tok, col in bindings.token_to_column.items():
        replacement = f"`{col}`" if quote_identifiers else col
        sql = re.sub(re.escape(tok), lambda _, r=replacement: r, sql, flags=re.IGNORECASE)

    for tok, val in bindings.token_to_str.items():
        escaped = "'" + val.replace("'", "''") + "'"
        sql = re.sub(re.escape(tok), lambda _, r=escaped: r, sql, flags=re.IGNORECASE)

    for tok, num in bindings.token_to_num.items():
        sql = re.sub(re.escape(tok), lambda _, r=num: r, sql, flags=re.IGNORECASE)

    if re.search(r"<(?:tbl|col|str|num)_\d+>|<unk>", sql, re.IGNORECASE):
        raise ValueError(f"Generated SQL contains unresolved placeholders: {sql}")

    # Clean identifier, dot, function, and keyword spacing
    sql = re.sub(r"`\s*([A-Za-z_][A-Za-z0-9_]*)\s*`", r"`\1`", sql)
    sql = re.sub(r"\s*\.\s*", ".", sql)
    sql = re.sub(
        r"\b(count|avg|sum|max|min|coalesce|ifnull|nullif|round|abs|lower|upper|length|substr|substring|strftime|date_format|year|month|day|row_number|rank|dense_rank)\s+\(",
        lambda m: f"{m.group(1).upper()}(",
        sql,
        flags=re.IGNORECASE,
    )
    sql = re.sub(r"(`|\bvalues|\binto)\(", r"\1 (", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\(\s+", "(", sql)
    sql = re.sub(r"\s+\)", ")", sql)
    sql = re.sub(r"\s+,", ",", sql)
    sql = re.sub(r"\s+", " ", sql).strip()

    for kw in sorted(_SQL_UPPERCASE_KEYWORDS, key=len, reverse=True):
        sql = re.sub(rf"(?<!`)\b{re.escape(kw)}\b(?!`)", kw, sql, flags=re.IGNORECASE)

    return sql
