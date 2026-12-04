import re
from dataclasses import dataclass, field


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


@dataclass
class GroundingBindings:
    """Maps canonical placeholder tokens (<TBL_i>, <COL_j>, <STR_k>, <NUM_m>) to live entities."""

    table_to_token: dict = field(default_factory=dict)
    token_to_table: dict = field(default_factory=dict)
    column_to_token: dict = field(default_factory=dict)
    token_to_column: dict = field(default_factory=dict)
    str_to_token: dict = field(default_factory=dict)
    token_to_str: dict = field(default_factory=dict)
    num_to_token: dict = field(default_factory=dict)
    token_to_num: dict = field(default_factory=dict)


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


def _extract_unquoted_string_cues(question, schema, occupied_ranges):
    """Identify likely unquoted filter string values (e.g., 'from Chennai', 'in IT department')."""
    all_schema_words = set()
    for table, cols in schema.items():
        all_schema_words.update(_table_aliases(table))
        for col in cols:
            all_schema_words.update(_column_aliases(col))

    stop_words = {
        "the", "a", "an", "each", "every", "all", "table", "row", "rows",
        "descending", "ascending", "desc", "asc", "order", "sort", "group",
        "limit", "null", "not", "and", "or", "between", "where", "with",
        "average", "mean", "highest", "lowest", "maximum", "minimum",
    } | all_schema_words

    cues = []
    prefix_pattern = (
        r"\b(?:starts?|begins?)\s+with\s+([A-Za-z0-9])\b"
    )
    for match in re.finditer(prefix_pattern, question, re.IGNORECASE):
        start, end = match.span(1)
        if not any(not (end <= s or start >= e) for s, e in occupied_ranges):
            cues.append((start, end, f"{match.group(1)}%"))

    patterns = (
        r"\b(?:from|city|named|called|located\s+in|based\s+in)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_.'-]{1,30}?)(?=\s+(?:and|or|order|sort|group|limit|with|where)\b|[.,;]|$)",
        r"\b(?:in)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9_.'-]{1,30})\s+(?:department|team|category|city|status|ward|genre)\b",
        r"\b(?:equals?|equal\s+to|is|=)\s+(?:to\s+)?([A-Za-z][A-Za-z0-9_.'-]{1,30}?)(?=\s+(?:and|or|order|sort|group|limit|where)\b|[.,;]|$)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, question, re.IGNORECASE):
            start, end = match.span(1)
            raw_val = match.group(1).strip()
            if raw_val.lower() in stop_words:
                continue
            if any(not (end <= s or start >= e) for s, e in occupied_ranges):
                continue
            cues.append((start, end, raw_val))
    return cues


def build_schema_prompt_and_bindings(question, schema, dialect="sqlite", sql=None):
    """Delexicalize question (and optional gold SQL) against schema into canonical tokens."""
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
    for idx, table in enumerate(ordered_tables[:6]):
        tok = f"<tbl_{idx}>"
        bindings.table_to_token[table] = tok
        bindings.token_to_table[tok] = table

    # 2. Rank columns: mentioned in question/sql first, then rest from active tables
    col_alias_map = {}
    for table in ordered_tables[:6]:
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
    for table in ordered_tables[:6]:
        for col in schema[table]:
            if col not in ordered_cols:
                ordered_cols.append(col)

    for idx, col in enumerate(ordered_cols[:16]):
        tok = f"<col_{idx}>"
        bindings.column_to_token[col] = tok
        bindings.token_to_column[tok] = col

    # 3. Extract quoted string literals and numbers from question (and sql if training)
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
            tok = f"<str_{len(bindings.str_to_token)}>"
            bindings.str_to_token[val] = tok
            bindings.token_to_str[tok] = val
        replacements.append((s, e, bindings.str_to_token[val]))
        occupied.append((s, e))

    # Numbers
    for match in re.finditer(r"(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)", question):
        s, e = match.span()
        if any(not (e <= os_ or s >= oe_) for os_, oe_ in occupied):
            continue
        raw_num = match.group(0).replace(",", "")
        if raw_num not in bindings.num_to_token:
            tok = f"<num_{len(bindings.num_to_token)}>"
            bindings.num_to_token[raw_num] = tok
            bindings.token_to_num[tok] = raw_num
        replacements.append((s, e, bindings.num_to_token[raw_num]))
        occupied.append((s, e))

    # Unquoted string value cues
    for s, e, val in _extract_unquoted_string_cues(question, schema, occupied):
        key = val
        existing = next((k for k in bindings.str_to_token if k.lower() == key.lower()), None)
        if existing is None:
            tok = f"<str_{len(bindings.str_to_token)}>"
            bindings.str_to_token[key] = tok
            bindings.token_to_str[tok] = key
            existing = key
        replacements.append((s, e, bindings.str_to_token[existing]))
        occupied.append((s, e))

    # Apply replacements right-to-left on question
    canonical_question = _apply_span_replacements(question, replacements)

    # Build schema header
    table_parts = []
    for table in ordered_tables[:4]:
        if table not in bindings.table_to_token:
            continue
        t_tok = bindings.table_to_token[table]
        c_toks = [
            bindings.column_to_token[col]
            for col in schema[table]
            if col in bindings.column_to_token
        ]
        table_parts.append(f"{t_tok} ( {' , '.join(c_toks)} )")

    canonical_source = (
        f"dialect {dialect.lower()} tables {' ; '.join(table_parts)} "
        f"question {canonical_question}"
    )

    canonical_target = None
    if sql is not None:
        canonical_target = _delexicalize_sql(sql, bindings)

    return canonical_source, canonical_target, bindings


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

    # Table and column identifiers (handle backticks too)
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
    "BETWEEN", "IS", "NULL", "AS", "JOIN", "INNER", "LEFT", "RIGHT", "ON",
    "GROUP BY", "HAVING", "ORDER BY", "ASC", "DESC", "LIMIT", "COUNT", "AVG",
    "SUM", "MAX", "MIN", "INSERT INTO", "VALUES", "UPDATE", "SET",
    "DELETE FROM", "CREATE TABLE", "ALTER TABLE", "ADD COLUMN",
    "DROP COLUMN", "RENAME COLUMN", "TO", "DROP TABLE", "PRIMARY KEY",
    "NOT NULL", "INTEGER", "TEXT", "REAL", "VARCHAR", "INT", "DECIMAL",
)


def reconstruct_sql(canonical_sql, bindings, quote_identifiers=True):
    """Replace canonical placeholders back with concrete identifiers and literals."""
    sql = canonical_sql.strip().rstrip(";").strip()

    for tok, table in bindings.token_to_table.items():
        replacement = f"`{table}`" if quote_identifiers else table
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
    sql = re.sub(r"\b(count|avg|sum|max|min)\s+\(", lambda m: f"{m.group(1).upper()}(", sql, flags=re.IGNORECASE)
    sql = re.sub(r"(`|\bvalues|\binto)\(", r"\1 (", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\(\s+", "(", sql)
    sql = re.sub(r"\s+\)", ")", sql)
    sql = re.sub(r"\s+,", ",", sql)
    sql = re.sub(r"\s+", " ", sql).strip()

    for kw in sorted(_SQL_UPPERCASE_KEYWORDS, key=len, reverse=True):
        sql = re.sub(rf"(?<!`)\b{re.escape(kw)}\b(?!`)", kw, sql, flags=re.IGNORECASE)

    return sql
