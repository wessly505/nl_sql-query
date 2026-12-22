import re

from database.sql_safety import (
    is_read_only_select,
    parse_generated_write,
    quote_identifier,
)
from model.grounding import build_schema_prompt_and_bindings, reconstruct_sql
from model.llm_engine import detect_llm_config, generate_sql_with_llm


_IDENTIFIER_PATTERN = r"(?:`[A-Za-z_][A-Za-z0-9_]*`|[A-Za-z_][A-Za-z0-9_]*)"


def _alias_regex(alias):
    parts = [re.escape(part) for part in re.split(r"[_\s]+", alias) if part]
    return r"[\s_-]+".join(parts) if parts else re.escape(alias)


def _table_matches_list(question, schema):
    lowered = question.lower()
    matches = []
    for table in schema:
        normalized = table.lower().replace("_", " ")
        aliases = {normalized}
        if normalized.endswith("ies"):
            aliases.add(normalized[:-3] + "y")
        elif normalized.endswith("s"):
            aliases.add(normalized[:-1])
        for alias in aliases:
            pattern = _alias_regex(alias)
            for match in re.finditer(rf"(?<!\w){pattern}(?!\w)", lowered):
                matches.append((match.end() - match.start(), match.start(), table))
    return matches


def _table_matches(question, schema):
    matches = _table_matches_list(question, schema)
    if not matches:
        return None
    longest = max(length for length, _, _ in matches)
    tables = {table for length, _, table in matches if length == longest}
    if len(tables) != 1:
        raise ValueError("The request matches more than one database table.")
    return tables.pop()


def _unmatched_explicit_table(question, schema):
    match = re.search(
        r"\b(?:all|every|each)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
        question,
        re.IGNORECASE,
    )
    if not match or _table_matches_list(question, schema):
        return None
    requested_table = match.group(1)
    available_tables = ", ".join(schema) if schema else "(none)"
    raise ValueError(
        f"Requested table '{requested_table}' is not in the active database "
        f"schema. Available tables: {available_tables}."
    )


def _column_aliases(columns, table=None):
    aliases = {}
    column_names = {column.lower() for column in columns}
    for column in columns:
        normalized = column.lower()
        column_aliases = {normalized, normalized.replace("_", " ")}
        if normalized.endswith("y"):
            column_aliases.add(normalized[:-1] + "ies")
        elif not normalized.endswith("s"):
            column_aliases.add(normalized + "s")
        if normalized == "salary":
            column_aliases.update(
                {"pay", "paid", "wage", "compensation", "earning", "earnings"}
            )
        for alias in column_aliases:
            aliases[alias] = column
        if table and normalized.endswith("_id"):
            table_stem = table.lower().replace("_", " ")
            if table_stem.endswith("ies"):
                table_stem = table_stem[:-3] + "y"
            elif table_stem.endswith("s"):
                table_stem = table_stem[:-1]
            if normalized[:-3].replace("_", " ") == table_stem:
                aliases["id"] = column
                table_id_alias = table.lower().replace(" ", "_") + "_id"
                if table_id_alias not in column_names:
                    aliases[table_id_alias] = column
    return aliases


def _find_column(question, columns):
    lowered = question.lower()
    matches = []
    for alias, column in _column_aliases(columns).items():
        pattern = _alias_regex(alias)
        for match in re.finditer(rf"(?<!\w){pattern}(?!\w)", lowered):
            matches.append((match.end() - match.start(), column, match.start()))
    if not matches:
        return None
    longest = max(length for length, _, _ in matches)
    columns_found = {column for length, column, _ in matches if length == longest}
    if len(columns_found) != 1:
        raise ValueError("The request could refer to multiple columns.")
    return next(
        (column, position)
        for length, column, position in matches
        if length == longest
    )


def _mentioned_columns(question, columns):
    lowered = question.lower()
    matches = []
    for alias, column in _column_aliases(columns).items():
        pattern = _alias_regex(alias)
        for match in re.finditer(rf"(?<!\w){pattern}(?!\w)", lowered):
            matches.append((match.start(), match.end(), column))
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    result = []
    occupied_end = -1
    for start, end, column in matches:
        if start >= occupied_end:
            if column not in result:
                result.append(column)
            occupied_end = end
    return result


def _aggregate_column(question, columns):
    aggregate_cue = re.search(
        r"\b(?:average|avg|mean|sum|total|maximum|max|highest|minimum|min|"
        r"lowest)\b(?:\s+of)?",
        question,
        re.IGNORECASE,
    )
    if aggregate_cue:
        candidate = _find_column(question[aggregate_cue.end():], columns)
        if candidate:
            return candidate[0]
    return None


_COMPARATORS = (
    (r"is\s+not\s+equal\s+to|does\s+not\s+equal|not\s+equal\s+to|<>|!=", "<>"),
    (r"greater\s+than\s+or\s+equal\s+to|at\s+least|no\s+less\s+than|>=", ">="),
    (r"less\s+than\s+or\s+equal\s+to|at\s+most|no\s+more\s+than|<=", "<="),
    (r"greater\s+than|more\s+than|older\s+than|above|over|>", ">"),
    (r"less\s+than|fewer\s+than|younger\s+than|below|under|<", "<"),
    (r"between", "BETWEEN"),
    (r"is\s+not\s+null|not\s+null", "IS NOT NULL"),
    (r"is\s+null", "IS NULL"),
    (r"not\s+in", "NOT IN"),
    (r"not\s+like|does\s+not\s+contain", "NOT LIKE"),
    (r"is\s+not|isn't", "<>"),
    (r"equals?|equal\s+to|is|=|:", "="),
    (r"contains?|like", "LIKE"),
    (r"in", "IN"),
)
_STOP_VALUE = re.compile(
    r"\s+(?:and|or|order\s+by|sort\s+by|group\s+by|having|limit|top\s+\d+)\b",
    re.IGNORECASE,
)
_NUMBER_WORD_VALUES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER_WORDS_PATTERN = "|".join(
    sorted(_NUMBER_WORD_VALUES, key=len, reverse=True)
)
_NUMBER_WORD_TOKEN_PATTERN = (
    rf"(?:{_NUMBER_WORDS_PATTERN}|hundred|thousand|million|billion|trillion|and|a|an)"
)
_SPELLED_NUMBER_COMPARISON = re.compile(
    rf"\b(?:greater\s+than|more\s+than|less\s+than|fewer\s+than|above|over|"
    rf"below|under|at\s+least|no\s+less\s+than|at\s+most|no\s+more\s+than|"
    rf"older\s+than|younger\s+than)\s+"
    rf"(?P<number>{_NUMBER_WORD_TOKEN_PATTERN}(?:[\s-]+{_NUMBER_WORD_TOKEN_PATTERN})*)\b",
    re.IGNORECASE,
)


def _parse_number_words(value):
    tokens = re.findall(r"[a-z]+", value.lower())
    allowed_scales = {
        "hundred": 100,
        "thousand": 1_000,
        "million": 1_000_000,
        "billion": 1_000_000_000,
        "trillion": 1_000_000_000_000,
    }
    if not tokens or any(
        token not in _NUMBER_WORD_VALUES
        and token not in allowed_scales
        and token not in {"and", "a", "an"}
        for token in tokens
    ):
        return None

    total = 0
    group = 0
    for token in tokens:
        if token in {"and"}:
            continue
        if token in {"a", "an"}:
            group += 1
        elif token in _NUMBER_WORD_VALUES:
            group += _NUMBER_WORD_VALUES[token]
        elif token == "hundred":
            group = max(group, 1) * 100
        else:
            total += max(group, 1) * allowed_scales[token]
            group = 0
    return total + group


def has_spelled_number_comparison(question):
    return any(
        _parse_number_words(match.group("number")) is not None
        for match in _SPELLED_NUMBER_COMPARISON.finditer(question or "")
    )


def _literal(value):
    value = value.strip().rstrip(" .,;")
    if not value:
        raise ValueError("A filter condition is missing its value.")
    was_quoted = (
        len(value) >= 2
        and value[0] == value[-1]
        and value[0] in {"'", '"'}
    )
    if was_quoted:
        value = value[1:-1].replace("''", "'").replace('""', '"')
    if re.fullmatch(
        r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)",
        value,
    ):
        return value.replace(",", "")
    if not was_quoted:
        number_value = _parse_number_words(value)
        if number_value is not None:
            return str(number_value)
    if value.upper() == "NULL":
        return "NULL"
    return "'" + value.replace("'", "''") + "'"


def _relative_date_condition(col_ref, raw_period, dialect="MySQL"):
    low = (raw_period or "").lower().strip()
    is_mysql = str(dialect).lower() == "mysql"
    m_days = re.search(r"\b(?:last|past)\s+(\d+)\s+days?\b", low)
    if m_days:
        n_days = int(m_days.group(1))
        if is_mysql:
            return f"{col_ref} >= DATE_SUB(CURDATE(), INTERVAL {n_days} DAY)"
        return f"{col_ref} >= DATE('now', '-{n_days} days')"
    if "last month" in low or "past month" in low:
        if is_mysql:
            return (
                f"{col_ref} >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 1 MONTH), '%Y-%m-01') "
                f"AND {col_ref} < DATE_FORMAT(CURDATE(), '%Y-%m-01')"
            )
        return (
            f"{col_ref} >= DATE('now', 'start of month', '-1 month') "
            f"AND {col_ref} < DATE('now', 'start of month')"
        )
    if "this month" in low:
        if is_mysql:
            return f"{col_ref} >= DATE_FORMAT(CURDATE(), '%Y-%m-01')"
        return f"{col_ref} >= DATE('now', 'start of month')"
    if "last year" in low or "past year" in low:
        if is_mysql:
            return (
                f"{col_ref} >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 1 YEAR), '%Y-01-01') "
                f"AND {col_ref} < DATE_FORMAT(CURDATE(), '%Y-01-01')"
            )
        return (
            f"{col_ref} >= DATE('now', 'start of year', '-1 year') "
            f"AND {col_ref} < DATE('now', 'start of year')"
        )
    if "this year" in low:
        if is_mysql:
            return f"{col_ref} >= DATE_FORMAT(CURDATE(), '%Y-01-01')"
        return f"{col_ref} >= DATE('now', 'start of year')"
    return None


def _where_clause(question, columns, table=None, dialect="MySQL"):
    lowered = question.lower()
    aliases = _column_aliases(columns)
    conditions = []
    explicit_positions = []

    alias_list = sorted(aliases, key=len, reverse=True)
    for alias in alias_list:
        column = aliases[alias]
        pattern = re.sub(r"\s+", lambda _: r"[\s_-]+", re.escape(alias))
        for match in re.finditer(rf"(?<!\w){pattern}(?!\w)", lowered):
            # Skip if this position is inside an already-matched longer alias
            if any(s <= match.start() < e for s, e in explicit_positions):
                continue

            tail = lowered[match.end():]
            comparator_match = None
            comparator = None
            for comparator_pattern, sql_operator in _COMPARATORS:
                candidate = re.match(
                    rf"\s*(?:is\s+)?(?:{comparator_pattern})(?:\b|(?=\s|$))\s*",
                    tail,
                    re.IGNORECASE,
                )
                if (
                    candidate
                    and sql_operator == "IN"
                    and re.match(r"\s*in\s+(?:descending|ascending|each)\b", tail, re.IGNORECASE)
                ):
                    continue
                if candidate and candidate.end() > 0 and candidate.group(0).strip():
                    comparator_match = candidate
                    comparator = sql_operator
                    break
            if not comparator_match:
                continue

            if comparator in {"IS NULL", "IS NOT NULL"}:
                conditions.append((
                    match.start(),
                    f"{quote_identifier(column)} {comparator}",
                    match.end() + comparator_match.end(),
                ))
                explicit_positions.append((match.start(), match.end() + comparator_match.end()))
                continue

            value_start = match.end() + comparator_match.end()
            value_tail = question[value_start:]

            if comparator == "BETWEEN":
                interval = re.match(
                    r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+|'(?:''|[^'])*'))"
                    r"\s+and\s+"
                    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+|'(?:''|[^'])*'))",
                    value_tail,
                    re.IGNORECASE,
                )
                if not interval:
                    raise ValueError(
                        "A BETWEEN filter needs two explicit values, such as "
                        "'age between 20 and 30'."
                    )
                literal = f"{_literal(interval.group(1))} AND {_literal(interval.group(2))}"
                end_pos = value_start + interval.end()
                conditions.append((
                    match.start(),
                    f"{quote_identifier(column)} BETWEEN {literal}",
                    end_pos,
                ))
                explicit_positions.append((match.start(), end_pos))
                continue

            # For IN / NOT IN, allow comma-separated items before stopping on AND/OR/clauses
            stop = _STOP_VALUE.search(value_tail)
            raw_value = value_tail[:stop.start()] if stop else value_tail
            raw_value = raw_value.strip()
            if not raw_value or raw_value.lower() in {"the", "a", "an", "employees", "customers"}:
                continue

            end_pos = value_start + (stop.start() if stop else len(value_tail))
            if comparator in {"IN", "="}:
                rel_date = _relative_date_condition(quote_identifier(column), raw_value, dialect=dialect)
                if rel_date:
                    conditions.append((match.start(), rel_date, end_pos))
                    explicit_positions.append((match.start(), end_pos))
                    continue

            if table and comparator in {">", ">=", "<", "<=", "=", "<>"} and re.fullmatch(
                r"(?:the\s+)?(?:average|avg|mean)(?:\s+[A-Za-z_][A-Za-z0-9_\s]*)?",
                raw_value.strip(" .?!"),
                re.IGNORECASE,
            ):
                subq = f"(SELECT AVG({quote_identifier(column)}) FROM {quote_identifier(table)})"
                conditions.append((match.start(), f"{quote_identifier(column)} {comparator} {subq}", end_pos))
                explicit_positions.append((match.start(), end_pos))
                continue

            literal = _literal(raw_value)
            if literal == "NULL":
                if comparator == "=":
                    comparator = "IS"
                elif comparator == "<>":
                    comparator = "IS NOT"
                else:
                    raise ValueError("NULL only supports equality filters.")
            if comparator in {"LIKE", "NOT LIKE"}:
                inner = literal[1:-1].replace("''", "'")
                literal = "'" + f"%{inner}%".replace("'", "''") + "'"
            if comparator in {"IN", "NOT IN"}:
                choices = [item.strip() for item in raw_value.split(",") if item.strip()]
                if not choices:
                    continue
                literal = "(" + ", ".join(_literal(item) for item in choices) + ")"

            conditions.append((
                match.start(),
                f"{quote_identifier(column)} {comparator} {literal}",
                end_pos,
            ))
            explicit_positions.append((match.start(), end_pos))

    age_column = next((col for col in columns if col.lower() == "age"), None)
    if age_column and not any(f"`{age_column}`" in sql for _, sql, _ in conditions):
        age_match = re.search(
            r"\b(older\s+than|younger\s+than|aged\s+over|aged\s+under)"
            r"\s+([+-]?\d+(?:\.\d+)?)\b",
            question,
            re.IGNORECASE,
        )
        if age_match:
            operator = (
                ">"
                if age_match.group(1).lower() in {"older than", "aged over"}
                else "<"
            )
            conditions.append((
                age_match.start(),
                f"{quote_identifier(age_column)} {operator} {age_match.group(2)}",
                age_match.end(),
            ))

    inferred_value = re.search(
        r"\b(from|in)\s+(?:the\s+)?(.+?)(?:\s+order\s+by|\s+sort\s+by|"
        r"\s+group\s+by|\s+having|\s+limit|\s+top\s+\d+|\s+and\s+|\s+or\s+|[.;]|$)",
        question,
        re.IGNORECASE,
    )
    if inferred_value:
        preposition, raw_value = inferred_value.groups()
        lowered_value = raw_value.strip().lower()
        candidate_columns = []
        table_aliases = set()
        if table:
            table_alias = table.lower().replace("_", " ")
            table_aliases.add(table_alias)
            if table_alias.endswith("ies"):
                table_aliases.add(table_alias[:-3] + "y")
            elif table_alias.endswith("s"):
                table_aliases.add(table_alias[:-1])
        if lowered_value in table_aliases or lowered_value.startswith(("each ", "every ")):
            candidate_columns = []
        elif preposition.lower() == "from":
            candidate_columns = [
                column for column in columns
                if column.lower() in {"city", "town", "location", "country", "state"}
            ]
        else:
            for semantic in (
                "department", "team", "category", "ward", "genre",
                "status", "city", "country", "state", "location",
            ):
                if re.search(rf"\b{semantic}\b", lowered_value):
                    candidate_columns = [
                        column for column in columns
                        if column.lower() == semantic
                    ]
                    break
        if (
            len(candidate_columns) == 1
            and not any(f"`{candidate_columns[0]}`" in sql for _, sql, _ in conditions)
        ):
            value = re.sub(
                r"\s+(?:department|team|category|ward|genre|status|city|country|state|location)$",
                "",
                raw_value.strip(),
                flags=re.IGNORECASE,
            )
            conditions.append((
                inferred_value.start(),
                f"{quote_identifier(candidate_columns[0])} = {_literal(value)}",
                inferred_value.end(),
            ))

    if not conditions:
        return ""

    conditions.sort(key=lambda item: item[0])
    parts = [conditions[0][1]]
    for idx in range(1, len(conditions)):
        prev_end = conditions[idx - 1][2]
        curr_start = conditions[idx][0]
        between_text = lowered[min(prev_end, curr_start):max(prev_end, curr_start)]
        connector = "OR" if re.search(r"\bor\b", between_text) else "AND"
        parts.append(f"{connector} {conditions[idx][1]}")

    return " WHERE " + " ".join(parts)


def _delete_sql(question, schema):
    lowered = question.lower()
    if not re.search(r"\b(?:delete|remove)\b", lowered):
        return None
    if re.search(r"\b(?:column|table)\b", lowered) and re.search(r"\b(?:drop|remove)\b", lowered):
        return None

    table_matches = _table_matches_list(question, schema)
    if not table_matches:
        raise ValueError("For a delete request, name a table that exists in the database.")

    longest_match = max(length for length, _, _ in table_matches)
    best_matches = [
        (table, start, start + length)
        for length, start, table in table_matches
        if length == longest_match
    ]
    matched_tables = {table for table, _, _ in best_matches}
    if len(matched_tables) != 1:
        raise ValueError("The delete request could refer to more than one table.")
    table, table_start, table_end = best_matches[0]
    columns = schema[table]

    clause_match = re.search(r"\b(?:where|with|whose)\b", lowered)
    if clause_match:
        if clause_match.start() >= table_end:
            condition_text = question[clause_match.end():].strip()
        else:
            condition_text = question[clause_match.end():table_start].strip()
    else:
        of_matches = list(re.finditer(r"\bof\b", lowered[:table_start]))
        if not of_matches:
            raise ValueError(
                "Specify the row to delete with a condition, such as "
                "'delete from employees where employee_id = 42'."
            )
        condition_text = question[of_matches[-1].end():table_start].strip()

    condition_text = re.sub(
        r"\s+from(?:\s+(?:the\s+)?table)?\s*$",
        "",
        condition_text,
        flags=re.IGNORECASE,
    ).strip()
    if condition_text.lower().startswith("the "):
        condition_text = condition_text[4:].lstrip()

    column_aliases = _column_aliases(columns, table=table)
    alias_pattern = "|".join(
        re.escape(alias).replace(r"\ ", r"[\s_-]+")
        for alias in sorted(column_aliases, key=len, reverse=True)
    )
    condition_pattern = re.compile(
        rf"^\s*(?:and\s+)?({alias_pattern})\b\s*"
        rf"(?:=|:|is\b|equals?\b(?:\s+to\b)?|equal\s+to\b)?\s*",
        re.IGNORECASE,
    )
    parsed_conditions = []
    remaining = condition_text
    while remaining:
        match = condition_pattern.match(remaining)
        if not match:
            raise ValueError(
                "State each delete condition using a schema column and an "
                f"exact value, for example 'employee_id = 42'. Valid columns "
                f"for `{table}`: {', '.join(columns)}."
            )
        column = column_aliases[match.group(1).lower().replace("-", " ")]
        remaining = remaining[match.end():]
        next_condition = re.search(
            rf"\s+(?:and|,)\s+(?=(?:{alias_pattern})\b)",
            remaining,
            re.IGNORECASE,
        )
        if next_condition:
            raw_value = remaining[:next_condition.start()].strip()
            remaining = remaining[next_condition.end():]
        else:
            raw_value = remaining.strip()
            remaining = ""
        raw_value = raw_value.rstrip(" .;")
        if not raw_value:
            raise ValueError(f"Provide a value for delete condition '{column}'.")
        parsed_conditions.append((column, _literal(raw_value)))

    if not parsed_conditions:
        raise ValueError("At least one delete condition is required.")

    table_sql = quote_identifier(table)
    where_clause = " AND ".join(
        f"{quote_identifier(column)} = {literal}"
        for column, literal in parsed_conditions
    )
    return f"DELETE FROM {table_sql} WHERE {where_clause}"


def _split_assignments(value, split_and=True):
    parts = []
    start = 0
    quote = None
    index = 0
    while index < len(value):
        character = value[index]
        if quote:
            if character == quote:
                if index + 1 < len(value) and value[index + 1] == quote:
                    index += 2
                    continue
                quote = None
        elif character in {"'", '"'}:
            quote = character
        elif character == ",":
            parts.append(value[start:index].strip())
            start = index + 1
        if split_and and not quote and re.match(
            r"\s+and\s+[A-Za-z_][A-Za-z0-9_\s]*?(?:=|:\s*|\bis\b\s+|\bto\b\s+)",
            value[index:],
            re.IGNORECASE,
        ):
            and_match = re.match(r"\s+and\s+", value[index:], re.IGNORECASE)
            parts.append(value[start:index].strip())
            index += and_match.end()
            start = index
            continue
        index += 1

    if quote:
        raise ValueError("Close the quote around each text value.")
    parts.append(value[start:].strip())
    return [part for part in parts if part]


def _parse_assignments(text, table, columns):
    aliases = _column_aliases(columns, table=table)
    assignments = {}
    assignment_pattern = re.compile(
        r"^\s*(.+?)\s*(?:=|:\s*|\bto\b\s+|\bis\b\s+)\s*(.*?)\s*$",
        re.IGNORECASE,
    )
    for raw_assignment in _split_assignments(text):
        raw_assignment = re.sub(r"^and\s+", "", raw_assignment, flags=re.I)
        if not raw_assignment:
            continue
        match = assignment_pattern.fullmatch(raw_assignment)
        if not match:
            raise ValueError(
                "Provide each column change as 'column = value', for example "
                "'city = ''Chennai'''."
            )
        raw_column, raw_value = match.groups()
        column_alias = raw_column.strip().strip("`").lower()
        column = aliases.get(column_alias)
        if column is None:
            normalized_aliases = {
                alias.replace(" ", "_"): name
                for alias, name in aliases.items()
            }
            column = normalized_aliases.get(column_alias.replace(" ", "_"))
        if column is None:
            raise ValueError(
                f"Unknown column '{raw_column.strip()}' in table '{table}'."
            )
        if column in assignments:
            raise ValueError(f"Repeated column assignment: {column}")
        if not raw_value:
            raise ValueError(f"Provide a value for column '{column}'.")
        if raw_value.startswith("'") or raw_value.startswith('"'):
            if len(raw_value) < 2 or raw_value[-1] != raw_value[0]:
                raise ValueError(f"Close the quote around '{column}'.")
        assignments[column] = _literal(raw_value)
    return assignments


def _old_to_new_update_sql(question, schema):
    request = re.split(
        r"\s+\(continuing previous query on\b",
        question,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if not re.match(r"\s*(?:change|modify|edit)\b", request, re.IGNORECASE):
        return None

    table = _table_matches(request, schema)
    if table is None:
        table = _table_matches(question, schema)
    if table is None and len(schema) == 1:
        table = next(iter(schema))
    if table is None:
        return None

    table_alias = table.lower().replace("_", " ")
    table_aliases = {table_alias}
    if table_alias.endswith("ies"):
        table_aliases.add(table_alias[:-3] + "y")
    elif table_alias.endswith("s"):
        table_aliases.add(table_alias[:-1])
    table_pattern = "|".join(
        re.escape(alias).replace(r"\ ", r"[\s_-]+")
        for alias in sorted(table_aliases, key=len, reverse=True)
    )
    match = re.fullmatch(
        rf"\s*(?:change|modify|edit)\s+(?:the\s+)?"
        rf"(?:(?:{table_pattern})\s+)?(.+?)\s+(?:of|from)\s+"
        r"(.+?)\s+(?:into|to)\s+(.+?)\s*",
        request,
        re.IGNORECASE,
    )
    if not match:
        return None

    column, old_value, new_value = match.groups()
    columns = schema[table]
    assignments = _parse_assignments(f"{column} = {new_value}", table, columns)
    conditions = _parse_assignments(f"{column} = {old_value}", table, columns)
    set_sql = ", ".join(
        f"{quote_identifier(name)} = {value}"
        for name, value in assignments.items()
    )
    where_sql = " AND ".join(
        f"{quote_identifier(name)} = {value}"
        for name, value in conditions.items()
    )
    return f"UPDATE {quote_identifier(table)} SET {set_sql} WHERE {where_sql}"


def _update_sql(question, schema):
    lowered = question.lower()
    if not re.search(r"\b(?:update|change|modify|edit|set)\b", lowered):
        return None
    if re.search(r"\b(?:select|show|list|find|count|create|drop|alter|insert|delete)\b", lowered):
        # Avoid intercepting SELECT/DDL/INSERT/DELETE requests that happen to contain 'set'
        if not re.search(r"\b(?:update|change|modify|edit)\b", lowered):
            return None

    old_to_new_sql = _old_to_new_update_sql(question, schema)
    if old_to_new_sql is not None:
        return old_to_new_sql

    table = _table_matches(question, schema)
    if table is None:
        return None
    columns = schema[table]

    table_alias = table.lower().replace("_", " ")
    table_aliases = {table_alias}
    if table_alias.endswith("ies"):
        table_aliases.add(table_alias[:-3] + "y")
    elif table_alias.endswith("s"):
        table_aliases.add(table_alias[:-1])
    table_pattern = "|".join(
        re.escape(alias).replace(r"\ ", r"[\s_-]+")
        for alias in sorted(table_aliases, key=len, reverse=True)
    )
    old_to_new = re.fullmatch(
        rf"\s*edit\s+(?:the\s+)?(?:{table_pattern})\s+(?:the\s+)?"
        r"(.+?)\s+of\s+(.+?)\s+into\s+(.+?)\s*",
        question,
        re.IGNORECASE,
    )
    if old_to_new:
        column, old_value, new_value = old_to_new.groups()
        assignments = _parse_assignments(
            f"{column} = {new_value}", table, columns
        )
        conditions = _parse_assignments(
            f"{column} = {old_value}", table, columns
        )
        set_sql = ", ".join(
            f"{quote_identifier(name)} = {value}"
            for name, value in assignments.items()
        )
        where_sql = " AND ".join(
            f"{quote_identifier(name)} = {value}"
            for name, value in conditions.items()
        )
        return (
            f"UPDATE {quote_identifier(table)} SET {set_sql} "
            f"WHERE {where_sql}"
        )

    where_match = re.search(r"\b(?:where|whose|with)\b", lowered)
    if not where_match:
        raise ValueError(
            "A data edit must specify both the new value and which row to "
            "change, for example 'edit id to 42 in employees where id = 1'."
        )

    before_where = question[:where_match.start()].strip()
    condition_text = question[where_match.end():].strip()

    set_match = re.search(r"\bset\b", before_where, re.IGNORECASE)
    if set_match:
        assign_text = before_where[set_match.end():].strip()
    else:
        change_match = re.search(
            r"\b(?:change|modify|edit)\s+(?:the\s+)?",
            before_where,
            re.IGNORECASE,
        )
        if not change_match:
            return None
        assign_text = before_where[change_match.end():].strip()
        assign_text = re.sub(
            rf"\s+(?:in|on|of|for|from)\s+(?:the\s+)?"
            rf"(?:table\s+)?{re.escape(table)}\b.*$",
            "",
            assign_text,
            flags=re.IGNORECASE,
        ).strip()

    if not assign_text:
        raise ValueError("Specify at least one column = value change after SET.")

    assignments = _parse_assignments(assign_text, table, columns)
    if not assignments:
        raise ValueError("Specify at least one column = value change.")

    conditions = _parse_assignments(condition_text, table, columns)
    if not conditions:
        raise ValueError("Specify at least one WHERE condition for UPDATE.")

    set_sql = ", ".join(
        f"{quote_identifier(col)} = {val}" for col, val in assignments.items()
    )
    where_sql = " AND ".join(
        f"{quote_identifier(col)} = {val}" for col, val in conditions.items()
    )
    return f"UPDATE {quote_identifier(table)} SET {set_sql} WHERE {where_sql}"


def _top_products_sql(question, schema):
    lowered = question.lower()
    asks_for_top_sales = (
        "product" in lowered
        and any(term in lowered for term in ("sales", "revenue", "sold"))
        and any(
            term in lowered
            for term in ("top", "highest", "best", "bottom", "lowest", "worst")
        )
    )
    if not asks_for_top_sales:
        return None

    product_tables = [
        (table, columns)
        for table, columns in schema.items()
        if "product" in table.lower()
        or any("product" in column.lower() for column in columns)
    ]

    for table, columns in product_tables:
        normalized_columns = {column.lower(): column for column in columns}
        product_column = next(
            (
                normalized_columns[name]
                for name in ("product_name", "product", "name")
                if name in normalized_columns
            ),
            None,
        )
        sales_column = next(
            (
                normalized_columns[name]
                for name in ("sales", "total_sales", "revenue", "amount")
                if name in normalized_columns
            ),
            None,
        )

        if product_column and sales_column:
            match = re.search(r"\b(?:top|bottom)\s+(\d+)\b", lowered)
            limit = int(match.group(1)) if match else 5
            if not 1 <= limit <= 100:
                raise ValueError("The requested top-N limit must be 1-100.")
            direction = (
                "ASC"
                if re.search(r"\b(?:bottom|lowest|worst)\b", lowered)
                else "DESC"
            )

            product_sql = quote_identifier(product_column)
            sales_sql = quote_identifier(sales_column)
            table_sql = quote_identifier(table)
            return (
                f"SELECT {product_sql}, SUM({sales_sql}) AS total_sales "
                f"FROM {table_sql}"
                f"{_where_clause(question, columns, table)} "
                f"GROUP BY {product_sql} "
                f"ORDER BY total_sales {direction} "
                f"LIMIT {limit}"
            )

    raise ValueError(
        "This question needs a product table with a product-name column "
        "and a numeric sales or revenue column."
    )


def _join_select_sql(question, schema):
    """Detect simple 2-table JOIN queries when two schema tables share a join key."""
    matches = _table_matches_list(question, schema)
    unique_tables = []
    for _, _, tbl in sorted(matches, key=lambda m: m[1]):
        if tbl not in unique_tables:
            unique_tables.append(tbl)
    if len(unique_tables) != 2:
        return None

    t1, t2 = unique_tables[0], unique_tables[1]
    shared_keys = [
        c for c in schema[t1]
        if c in set(schema[t2]) and (c.lower().endswith("_id") or c.lower() == "id")
    ]
    if not shared_keys:
        return None
    join_key = shared_keys[0]

    lowered = question.lower()
    t1_cols = _mentioned_columns(question, schema[t1])
    t2_cols = _mentioned_columns(question, schema[t2])
    selected = []
    for col in t1_cols:
        if col != join_key or not t2_cols:
            selected.append(f"{quote_identifier(t1)}.{quote_identifier(col)}")
    for col in t2_cols:
        if col != join_key:
            selected.append(f"{quote_identifier(t2)}.{quote_identifier(col)}")

    aggregate = None
    for terms, function in (
        (r"\b(?:average|avg|mean)\b", "AVG"),
        (r"\b(?:sum|total)\b", "SUM"),
        (r"\b(?:count|how\s+many|number(?:\s+of)?)\b", "COUNT"),
    ):
        if re.search(terms, lowered):
            aggregate = function
            break

    join_clause = (
        f"FROM {quote_identifier(t1)} "
        f"INNER JOIN {quote_identifier(t2)} "
        f"ON {quote_identifier(t1)}.{quote_identifier(join_key)} = "
        f"{quote_identifier(t2)}.{quote_identifier(join_key)}"
    )

    if aggregate and (t1_cols or t2_cols):
        group_col = None
        group_match = re.search(
            r"(?:\bgroup(?:ed)?\s+by\b|\b(?:in\s+each|per|for\s+each)\b)\s+(.+?)"
            r"(?:\s+(?:having|order(?:ed)?\s+by|sort(?:ed)?\s+by|limit|top\s+\d+)\b|$)",
            question,
            re.IGNORECASE,
        )
        if group_match:
            g1 = _find_column(group_match.group(1), schema[t1])
            g2 = _find_column(group_match.group(1), schema[t2])
            if g1:
                group_col = f"{quote_identifier(t1)}.{quote_identifier(g1[0])}"
            elif g2:
                group_col = f"{quote_identifier(t2)}.{quote_identifier(g2[0])}"

        if aggregate == "COUNT":
            agg_expr = "COUNT(*) AS row_count"
        else:
            agg_scope = re.split(
                r"\b(?:group(?:ed)?\s+by|order(?:ed)?\s+by|sort(?:ed)?\s+by|in\s+each|per|for\s+each|limit)\b",
                question,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            group_bare = group_col.split(".")[-1].strip("`") if group_col else None
            agg_col = _aggregate_column(agg_scope, schema[t1])
            agg_table = t1
            if not agg_col or agg_col == group_bare:
                agg_col = _aggregate_column(agg_scope, schema[t2])
                agg_table = t2
            if not agg_col:
                return None
            alias = "average_value" if aggregate == "AVG" else "total_value"
            agg_expr = f"{aggregate}({quote_identifier(agg_table)}.{quote_identifier(agg_col)}) AS {alias}"

        order_suffix = ""
        direction = (
            "ASC"
            if re.search(r"\b(?:lowest|least|ascending|asc|worst)\b", lowered)
            else "DESC"
        )
        if re.search(r"\b(?:order(?:ed)?|sort(?:ed)?)\s+by\b|\b(?:highest|lowest|top|most|least|best|worst)\b", lowered):
            order_target = alias if aggregate != "COUNT" else "row_count"
            order_suffix = f" ORDER BY {order_target} {direction}"

        limit_suffix = ""
        limit_match = re.search(r"\b(?:top|limit)\s+(\d+)\b", lowered)
        if limit_match:
            limit_suffix = f" LIMIT {int(limit_match.group(1))}"

        if group_col:
            return f"SELECT {group_col}, {agg_expr} {join_clause} GROUP BY {group_col}{order_suffix}{limit_suffix}"
        return f"SELECT {agg_expr} {join_clause}{order_suffix}{limit_suffix}"

    select_clause = ", ".join(selected) if selected else "*"
    return f"SELECT {select_clause} {join_clause}"


def _schema_select_sql(question, schema, dialect="MySQL"):
    lowered = question.lower()
    if not re.search(
        r"\b(?:show|list|find|get|select|display|return|sort|order|rank|arrange|count|how\s+many|"
        r"average|avg|sum|total|maximum|max|minimum|min|top|highest|"
        r"lowest|most|least|calculate|unique|distinct)\b",
        lowered,
    ):
        return None

    table = _table_matches(question, schema)
    table_was_named = table is not None
    if table is None:
        scored_tables = [
            (len(_mentioned_columns(question, table_columns)), name)
            for name, table_columns in schema.items()
            if _mentioned_columns(question, table_columns)
        ]
        if scored_tables:
            best_score = max(score for score, _ in scored_tables)
            possible_tables = [name for score, name in scored_tables if score == best_score]
        else:
            possible_tables = []
        if len(possible_tables) == 1:
            table = possible_tables[0]
        elif not possible_tables:
            _unmatched_explicit_table(question, schema)
            if len(schema) == 1:
                table = next(iter(schema))
    if table is None:
        raise ValueError(
            "Name a table from the active database so the query can be "
            "matched to its schema."
        )
    columns = schema[table]
    table_sql = quote_identifier(table)

    count_requested = bool(
        re.search(r"\b(?:count|how\s+many|number(?:\s+of)?)\b", lowered)
    )
    aggregate = None
    for terms, function in (
        (r"\b(?:average|avg|mean)\b", "AVG"),
        (r"\b(?:sum|total)\b", "SUM"),
        (r"\b(?:maximum|max|highest)\b", "MAX"),
        (r"\b(?:minimum|min|lowest)\b", "MIN"),
    ):
        if re.search(terms, lowered):
            aggregate = function
            break
    if (
        table_was_named
        and aggregate in {"MAX", "MIN"}
        and re.search(r"\b(?:highest|lowest)\b", lowered)
        and not re.search(r"\b(?:maximum|max|minimum|min)\b", lowered)
    ):
        aggregate = None

    metric = _find_column(question, columns) if not aggregate else None
    aggregate_metric = _aggregate_column(question, columns)
    if metric is None and not aggregate:
        try:
            metric = _find_column(question, columns)
        except ValueError:
            metric = None

    group_match = re.search(
        r"(?:\bgroup(?:ed)?\s+by\b|\b(?:in\s+each|per|for\s+each)\b|"
        r"\b(?:count|number(?:\s+of)?|how\s+many|sum|average|avg|total)\b"
        r".{0,30}\bby\b)"
        r"\s+(.+?)(?:\s+(?:having|order\s+by|sort\s+by|limit|top\s+\d+)\b|$)",
        question,
        re.IGNORECASE,
    )
    group_column = None
    if group_match:
        group_column = _find_column(group_match.group(1), columns)
        if group_column is None:
            raise ValueError("The GROUP BY field is not a column in this table.")
        group_column = group_column[0]

    distinct_requested = bool(re.search(r"\b(?:distinct|unique)\b", lowered))

    if count_requested:
        if group_column:
            select_sql = f"{quote_identifier(group_column)}, COUNT(*) AS row_count"
        else:
            select_sql = "COUNT(*) AS row_count"
    elif aggregate:
        if aggregate_metric is not None:
            metric_column = aggregate_metric
        else:
            try:
                single_metric = _find_column(question, columns)
            except ValueError:
                single_metric = None
            if single_metric is None:
                candidates = [
                    column for column in columns
                    if re.search(
                        r"\b(?:salary|age|sales|revenue|amount|price|quantity|score|bill_amount|charge)\b",
                        column,
                        re.IGNORECASE,
                    )
                ]
                if len(candidates) != 1:
                    raise ValueError("Name the numeric column for the requested aggregate.")
                metric_column = candidates[0]
            else:
                metric_column = single_metric[0]

        alias = "average_value" if aggregate == "AVG" else "total_value"
        if aggregate in {"MAX", "MIN"}:
            alias = "extreme_value"
        if group_column:
            select_sql = (
                f"{quote_identifier(group_column)}, "
                f"{aggregate}({quote_identifier(metric_column)}) AS {alias}"
            )
        else:
            select_sql = f"{aggregate}({quote_identifier(metric_column)}) AS {alias}"
    else:
        projected = []
        if re.search(r"\b(?:only|just|distinct|unique)\b", lowered):
            projected = _mentioned_columns(question, columns)
        elif not re.search(
            r"\b(?:all|every|rows|records|where|whose|with|having|earning|above|"
            r"below|greater|less|between|exceeding|over|under|older|younger|"
            r"from|order|sort)\b",
            lowered,
        ):
            # Explicit column list before table name, e.g. "Get name and salary of employees"
            pre_table = re.split(rf"\b(?:from|of|in)\s+{re.escape(table)}\b", lowered, maxsplit=1)[0]
            projected = _mentioned_columns(pre_table, columns)
        prefix = "DISTINCT " if (distinct_requested and projected) else ""
        select_sql = (
            prefix + ", ".join(quote_identifier(column) for column in projected)
            if projected else "*"
        )

    sql = f"SELECT {select_sql} FROM {table_sql}"
    where_clause = _where_clause(question, columns, table, dialect=dialect)
    if re.search(r"\b(?:where|whose|between)\b", lowered) and not where_clause:
        raise ValueError(
            "The requested filter could not be matched to a condition on a "
            "column in the selected table."
        )
    sql += where_clause
    if group_column and not count_requested and not aggregate:
        raise ValueError("Grouping requires a count or aggregate in the request.")
    if group_column:
        sql += f" GROUP BY {quote_identifier(group_column)}"

    order_column = None
    order_match = re.search(
        r"\b(?:order(?:ed)?|sort(?:ed)?)\b.{0,40}?\bby\s+(.+?)(?:\s+limit|\s+top\s+\d+|$)",
        question,
        re.IGNORECASE,
    )
    if order_match:
        order = _find_column(order_match.group(1), columns)
        if order:
            order_column = order[0]
        else:
            raise ValueError("The ORDER BY field is not a column in this table.")
    elif not aggregate and re.search(r"\b(?:top|highest|lowest|most|least)\b", lowered):
        ranking = re.search(
            r"\b(?:top\s+\d+\s+\w+\s+by|by)\s+(.+)$",
            question,
            re.IGNORECASE,
        )
        ranking_column = (
            _find_column(ranking.group(1), columns)
            if ranking
            else metric
        )
        if ranking_column:
            order_column = ranking_column[0]

    limit_match = re.search(r"\b(?:top|limit)\s+(\d+)\b", lowered)
    limit = int(limit_match.group(1)) if limit_match else None
    if limit is not None and not 1 <= limit <= 1000:
        raise ValueError("The requested row limit must be between 1 and 1000.")

    if order_column:
        direction = (
            "ASC"
            if re.search(r"\b(?:lowest|least|ascending|asc|youngest|smallest)\b", lowered)
            else "DESC"
        )
        sql += f" ORDER BY {quote_identifier(order_column)} {direction}"
    if limit is not None:
        sql += f" LIMIT {limit}"
    elif (
        not aggregate
        and table_was_named
        and re.search(r"\b(?:highest|lowest)\b", lowered)
    ):
        sql += " LIMIT 1"
    return sql


_DDL_TYPE_KEYWORDS = (
    r"TINYINT|SMALLINT|MEDIUMINT|INT|INTEGER|BIGINT|DECIMAL|NUMERIC|"
    r"FLOAT|DOUBLE|REAL|CHAR|VARCHAR|TEXT|DATE|DATETIME|TIMESTAMP|"
    r"BOOLEAN|BOOL|STRING|STR|NUMBER|NUM"
)


def _split_top_level_commas(text):
    parts = []
    start = 0
    depth = 0
    quote = None
    for idx, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in {"'", '"'}:
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_ddl_spec(raw_spec):
    spec = re.sub(r"\s+", " ", raw_spec.strip())
    replacements = (
        (r"\bprimary_key\b|\bpk\b", "PRIMARY KEY"),
        (r"\bnot_null\b", "NOT NULL"),
        (r"\bauto_increment\b|\bautoincrement\b", "AUTO_INCREMENT"),
        (r"\b(?:string|str)\b", "VARCHAR(255)"),
        (r"\b(?:number|num)\b", "INT"),
        (r"\binteger\b", "INTEGER"),
    )
    for pattern, repl in replacements:
        spec = re.sub(pattern, repl, spec, flags=re.IGNORECASE)

    tokens = spec.split()
    if not tokens:
        return "VARCHAR(255)"
    first_upper = tokens[0].upper().split("(")[0]
    if first_upper in {"PRIMARY", "NOT", "NULL", "AUTO_INCREMENT", "UNIQUE", "DEFAULT"}:
        return f"INT {spec}"
    return spec


def _parse_nl_column_definitions(raw_definitions):
    cleaned = raw_definitions.strip()
    # Strip balanced outer parentheses only when the whole list is wrapped like "(id INT, name TEXT)"
    if cleaned.startswith("(") and cleaned.endswith(")"):
        depth = 0
        wraps_all = True
        for idx, ch in enumerate(cleaned):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(cleaned) - 1:
                    wraps_all = False
                    break
        if wraps_all:
            cleaned = cleaned[1:-1].strip()

    formatted = []
    for item in _split_top_level_commas(cleaned):
        if not item:
            continue
        # Case 1: "<col name> [as] (<type/constraints>)" where inner text is NOT just digits like "(50)"
        paren_spec = re.fullmatch(
            r"([A-Za-z_][A-Za-z0-9_\s]*?)\s*(?:\bas\b\s*)?\(([^()]+)\)",
            item,
            re.IGNORECASE,
        )
        if paren_spec and not re.fullmatch(r"\s*\d+(?:\s*,\s*\d+)?\s*", paren_spec.group(2)):
            raw_col, raw_spec = paren_spec.groups()
            col_name = re.sub(r"\s+", "_", raw_col.strip())
            formatted.append(f"{col_name} {_normalize_ddl_spec(raw_spec)}")
            continue

        # Case 2: "<col name> as <type/constraints>"
        as_spec = re.fullmatch(
            r"([A-Za-z_][A-Za-z0-9_\s]*?)\s+\bas\b\s+(.+)",
            item,
            re.IGNORECASE,
        )
        if as_spec:
            raw_col, raw_spec = as_spec.groups()
            col_name = re.sub(r"\s+", "_", raw_col.strip())
            formatted.append(f"{col_name} {_normalize_ddl_spec(raw_spec)}")
            continue

        # Case 3: Standard SQL "<col> <TYPE> [CONSTRAINTS]" or bare "<col>"
        sql_col = re.match(
            rf"^\s*({_IDENTIFIER_PATTERN})\s+(.+)$",
            item,
            re.IGNORECASE,
        )
        if sql_col:
            col_name, raw_spec = sql_col.groups()
            formatted.append(f"{col_name} {_normalize_ddl_spec(raw_spec)}")
            continue

        bare_col = re.sub(r"\s+", "_", item.strip())
        formatted.append(f"{bare_col} VARCHAR(255)")

    return ", ".join(formatted)


def _schema_ddl_sql(question, schema):
    statement = question.strip().rstrip(";")
    if re.match(
        rf"^(?:CREATE\s+TABLE\s+{_IDENTIFIER_PATTERN}\s*\(.*\)|"
        rf"DROP\s+TABLE\s+{_IDENTIFIER_PATTERN}|"
        rf"ALTER\s+TABLE\s+{_IDENTIFIER_PATTERN}\s+.+)$",
        statement,
        re.IGNORECASE | re.DOTALL,
    ):
        if re.search(r";", statement):
            raise ValueError("Only one schema operation can be drafted at a time.")
        return statement

    lowered = question.lower()
    explicit_create_match = re.fullmatch(
        r"\s*(?:create|make|build)\s+(?:a\s+)?(?:new\s+)?table\s+"
        r"(?:named?\s+|called\s+)?([A-Za-z_][A-Za-z0-9_]*)"
        r"\s+(?:with\s+|of\s+)?(?:columns?|colums|cols|fields?)\s*"
        r"\((.*)\)\s*",
        question,
        re.IGNORECASE | re.DOTALL,
    )
    if explicit_create_match:
        table_name, inner = explicit_create_match.groups()
        if re.search(r";", inner):
            raise ValueError("Only one schema operation can be drafted at a time.")
        return f"CREATE TABLE {quote_identifier(table_name)} ({inner.strip()})"

    create_match = re.fullmatch(
        r"\s*(?:create|make|build)\s+(?:a\s+)?(?:new\s+)?table\s+"
        r"(?:named?\s+|called\s+)?([A-Za-z_][A-Za-z0-9_]*)"
        r"\s+(?:(?:with|of|having|using|containing)\s+)?"
        r"(?:(?:colou?mns?|colums|cols|fields?)\s*)?"
        r"(?:(?:of|with|as|:)\s*)?(.+?)\s*",
        question,
        re.IGNORECASE | re.DOTALL,
    )
    if create_match:
        table_name, definitions = create_match.groups()
        if re.fullmatch(
            r"\s*create\s+(?:a\s+)?table\s+[A-Za-z_][A-Za-z0-9_]*"
            r"\s+(?:with\s+)?(?:columns?\s*)?\((.+)\)\s*",
            question,
            re.IGNORECASE,
        ):
            inner = definitions.strip()
            if inner.startswith("(") and inner.endswith(")"):
                inner = inner[1:-1]
            return f"CREATE TABLE {quote_identifier(table_name)} ({inner})"
        parsed_defs = _parse_nl_column_definitions(definitions)
        if not parsed_defs:
            raise ValueError("Specify at least one column for the new table.")
        return f"CREATE TABLE {quote_identifier(table_name)} ({parsed_defs})"

    add_column_match = re.fullmatch(
        r"\s*add\s+(?:a\s+)?(?:new\s+)?column\s+([A-Za-z_][A-Za-z0-9_]*)"
        rf"\s*(?:(?:of\s+type|as)\s*)?\(?((?:{_DDL_TYPE_KEYWORDS})"
        r"(?:\s*\(\s*\d+(?:\s*,\s*\d+)?\s*\))?"
        r"(?:\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|PRIMARY_KEY|DEFAULT\s+\S+))*)\)?\s+"
        r"(?:to|in)\s+([A-Za-z_][A-Za-z0-9_]*)\s*",
        question,
        re.IGNORECASE,
    )
    if add_column_match:
        column, definition, table_name = add_column_match.groups()
        return (
            f"ALTER TABLE {quote_identifier(table_name)} "
            f"ADD COLUMN {quote_identifier(column)} {_normalize_ddl_spec(definition)}"
        )

    drop_column_match = re.fullmatch(
        r"\s*(?:drop|remove)\s+(?:the\s+)?column\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s+(?:from|in)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*",
        question,
        re.IGNORECASE,
    )
    if drop_column_match:
        column, table_name = drop_column_match.groups()
        return (
            f"ALTER TABLE {quote_identifier(table_name)} "
            f"DROP COLUMN {quote_identifier(column)}"
        )

    rename_column_match = re.fullmatch(
        r"\s*rename\s+(?:the\s+)?column\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s+to\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s+(?:in|on)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)\s*",
        question,
        re.IGNORECASE,
    )
    if rename_column_match:
        old_column, new_column, table_name = rename_column_match.groups()
        return (
            f"ALTER TABLE {quote_identifier(table_name)} "
            f"RENAME COLUMN {quote_identifier(old_column)} "
            f"TO {quote_identifier(new_column)}"
        )

    table = _table_matches(question, schema)
    if re.search(
        r"\b(?:drop|remove|delete)\s+(?:the\s+)?(?:\w+\s+)?table\b|"
        r"\b(?:drop|remove|delete)\s+table\b",
        lowered,
    ):
        if table is None:
            raise ValueError("Name an existing table to drop.")
        return f"DROP TABLE {quote_identifier(table)}"
    return None


def _is_optional_insert_column(column_metadata):
    extra = str(column_metadata.get("extra") or "").lower()
    return "auto_increment" in extra or column_metadata.get("default") is not None


def _positional_insert_literal(raw_value, column_metadata):
    raw_value = raw_value.strip()
    quoted = (
        len(raw_value) >= 2
        and raw_value[0] == raw_value[-1]
        and raw_value[0] in {"'", '"'}
    )
    value = raw_value[1:-1] if quoted else raw_value
    data_type = str(column_metadata.get("data_type") or "").lower()

    if not quoted and value.upper() == "NULL":
        return "NULL" if column_metadata.get("nullable") else None

    if data_type in {"bool", "boolean"}:
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            return "1"
        if normalized in {"false", "0"}:
            return "0"
        return None

    integer_type = re.match(
        r"^(?:tinyint|smallint|mediumint|int|integer|bigint|serial|year)\b",
        data_type,
    )
    numeric_type = re.match(r"^(?:decimal|numeric|real|float|double)\b", data_type)
    if integer_type or numeric_type:
        literal = _literal(value)
        integer_literal = re.fullmatch(r"[+-]?\d+", literal)
        numeric_literal = re.fullmatch(
            r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)",
            literal,
        )
        if integer_type and integer_literal:
            return literal
        if numeric_type and numeric_literal:
            return literal.replace(",", "")
        return None

    if any(
        token in data_type
        for token in ("char", "text", "enum", "set", "date", "time", "json")
    ):
        if quoted:
            value = value.replace(raw_value[0] * 2, raw_value[0])
        return "'" + value.replace("'", "''") + "'"

    return _literal(raw_value)


def _positional_insert_sql(table, columns, values, table_metadata):
    if not values:
        raise ValueError(f"Specify positional values to insert into `{table}`.")

    metadata_rows = (table_metadata or {}).get(table, [])
    metadata_by_column = {
        row["name"]: row for row in metadata_rows if row.get("name")
    }
    has_complete_metadata = all(
        column in metadata_by_column for column in columns
    )

    if not has_complete_metadata:
        if len(values) != len(columns):
            raise ValueError(
                f"Positional inserts into `{table}` need one value per column "
                "unless database metadata confirms omitted columns have a default "
                "or are auto-generated."
            )
        mapped = [
            (
                column,
                _positional_insert_literal(
                    value, metadata_by_column.get(column, {})
                ),
            )
            for column, value in zip(columns, values)
        ]
    else:
        matches = []

        def find_mappings(column_index, value_index, mapped_values):
            if value_index == len(values):
                if all(
                    _is_optional_insert_column(metadata_by_column[column])
                    for column in columns[column_index:]
                ):
                    matches.append(mapped_values)
                return
            if column_index == len(columns):
                return

            column = columns[column_index]
            column_metadata = metadata_by_column[column]
            literal = _positional_insert_literal(
                values[value_index], column_metadata
            )
            if literal is not None:
                find_mappings(
                    column_index + 1,
                    value_index + 1,
                    mapped_values + [(column, literal)],
                )
            if _is_optional_insert_column(column_metadata):
                find_mappings(column_index + 1, value_index, mapped_values)

        find_mappings(0, 0, [])
        if not matches:
            raise ValueError(
                f"Positional values do not match the ordered column types for "
                f"`{table}`, or a required column value is missing."
            )
        if len(matches) > 1:
            raise ValueError(
                f"Positional values are ambiguous for `{table}`. Name the columns "
                "or provide values for the defaulted/auto-generated columns too."
            )
        mapped = matches[0]

    if any(literal is None for _, literal in mapped):
        raise ValueError(
            f"One or more positional values do not match the column types for `{table}`."
        )
    column_sql = ", ".join(quote_identifier(column) for column, _ in mapped)
    values_sql = ", ".join(literal for _, literal in mapped)
    return (
        f"INSERT INTO {quote_identifier(table)} ({column_sql}) "
        f"VALUES ({values_sql})"
    )


def _insert_sql(question, schema, table_metadata=None):
    stripped = question.strip().rstrip(";")
    if re.fullmatch(
        rf"INSERT\s+INTO\s+{_IDENTIFIER_PATTERN}\s*\(.*\)\s*VALUES\s*\(.*\)",
        stripped,
        re.IGNORECASE | re.DOTALL,
    ):
        return stripped

    lowered = question.lower()
    asks_to_insert = bool(
        re.search(r"\b(?:insert|add)\b", lowered)
        and re.search(r"\b(?:row|record|values?|data|details)\b|\binto\b", lowered)
    )
    if not asks_to_insert:
        return None

    table = _table_matches(question, schema)
    if table is None:
        raise ValueError(
            "Name an existing table for the new row, such as "
            "'insert a row into employees'."
        )

    table_pattern = r"[\s_-]+".join(
        re.escape(part) for part in table.lower().split("_")
    )
    table_match = re.search(rf"(?<!\w){table_pattern}(?!\w)", lowered)
    if not table_match:
        raise ValueError("Could not locate the requested table name.")

    data_text = question[table_match.end():].strip()
    data_text = re.sub(
        r"^(?:(?:table|of|with|using|values?|containing|having|for|where|as|details)\b\s*)+",
        "",
        data_text,
        flags=re.IGNORECASE,
    ).strip(" :")
    if data_text.startswith("(") and data_text.endswith(")"):
        data_text = data_text[1:-1].strip()
    if not data_text:
        raise ValueError(
            f"Specify the values to insert into `{table}`. For example: "
            "insert a row with name = Sam, age = 25."
        )

    if data_text.startswith("(") and data_text.endswith(")"):
        data_text = data_text[1:-1].strip()

    if re.match(
        r"\s*[A-Za-z_][A-Za-z0-9_\s]*?\s*(?:=|:|\bto\b|\bis\b)\s*",
        data_text,
        re.IGNORECASE,
    ):
        assignments = _parse_assignments(data_text, table, schema[table])
        if not assignments:
            raise ValueError(f"Specify at least one value for `{table}`.")

        column_sql = ", ".join(quote_identifier(column) for column in assignments)
        values_sql = ", ".join(assignments.values())
        return f"INSERT INTO {quote_identifier(table)} ({column_sql}) VALUES ({values_sql})"

    values = _split_assignments(data_text, split_and=False)
    return _positional_insert_sql(
        table,
        schema[table],
        values,
        table_metadata,
    )


def _generate_with_local_transformer(
    question,
    schema,
    model,
    tokenizer,
    device,
    dialect="sqlite",
    table_metadata=None,
    foreign_keys=None,
    sample_values=None,
    structured_intent=None,
):
    """Run rich schema-grounded and constrained inference with the local PyTorch Transformer."""
    if model is None or tokenizer is None or device is None:
        raise ValueError("Local PyTorch Transformer is not loaded. Run `python main.py train` first.")

    import torch

    canonical_source, _, bindings = build_schema_prompt_and_bindings(
        question,
        schema,
        dialect=dialect.lower(),
        table_metadata=table_metadata,
        foreign_keys=foreign_keys,
        sample_values=sample_values,
        structured_intent=structured_intent,
    )
    source_ids = tokenizer.encode(canonical_source)
    source_tensor = torch.tensor([source_ids], device=device)

    # Constrained decoding: block placeholder tokens that are not bound to the current schema/question
    valid_placeholders = bindings.placeholder_tokens()
    blocked_ids = [
        tid
        for tok, tid in tokenizer.word_to_id.items()
        if re.fullmatch(r"<(?:tbl|col|str|num)_\d+>", tok) and tok not in valid_placeholders
    ]
    if "<UNK>" in tokenizer.word_to_id:
        blocked_ids.append(tokenizer.word_to_id["<UNK>"])

    gen_kwargs = {
        "sos_id": tokenizer.word_to_id.get("<SOS>", 2),
        "eos_id": tokenizer.word_to_id.get("<EOS>", 3),
        "max_len": min(384, getattr(model, "max_len", 384)),
        "beam_size": 3,
    }
    try:
        generated = model.generate(
            source_tensor,
            blocked_token_ids=blocked_ids,
            **gen_kwargs,
        )
    except TypeError:
        generated = model.generate(source_tensor, **gen_kwargs)

    canonical_sql = tokenizer.decode(generated.cpu().tolist())
    reconstructed = reconstruct_sql(canonical_sql, bindings, quote_identifiers=True)

    if is_read_only_select(reconstructed):
        return reconstructed
    parse_generated_write(reconstructed, schema)
    return reconstructed


def _generate_with_rules(question, schema, dialect="MySQL"):
    for builder in (
        _schema_ddl_sql,
        _insert_sql,
        _update_sql,
        _delete_sql,
        _top_products_sql,
        _join_select_sql,
    ):
        sql = builder(question, schema)
        if sql is not None:
            return sql
    return _schema_select_sql(question, schema, dialect=dialect)


def _explicit_table_from_question(question, schema):
    matches = _table_matches_list(question, schema)
    if not matches:
        return None
    longest = max(length for length, _, _ in matches)
    tables = {table for length, _, table in matches if length == longest}
    return next(iter(tables)) if len(tables) == 1 else None


def _references_table(sql, table):
    table_pattern = re.escape(table)
    return bool(re.search(
        rf"\b(?:FROM|JOIN)\s+(?:`{table_pattern}`|{table_pattern})(?![\w])",
        sql,
        re.IGNORECASE,
    ))


def generate_sql_detailed(
    question,
    schema,
    model=None,
    tokenizer=None,
    device=None,
    mode="auto",
    llm_config=None,
    dialect="MySQL",
    rich_schema=None,
    history=None,
    validator=None,
):
    """Generate schema-grounded SQL using LLM, local Transformer, and/or deterministic rules."""
    resolved_llm = llm_config if llm_config is not None else detect_llm_config()

    if mode == "llm":
        if not resolved_llm:
            raise ValueError(
                "No LLM provider configured. Add a Gemini, OpenAI, or Ollama "
                "configuration in the sidebar or environment variables."
            )
        result = generate_sql_with_llm(
            question=question,
            schema=schema,
            llm_config=resolved_llm,
            dialect=dialect,
            rich_schema=rich_schema,
            history=history,
            validator=validator,
        )
        return {
            "sql": result["sql"],
            "engine": f"LLM ({result['provider']}:{result['model']})",
            "explanation": result.get("explanation", ""),
            "attempts": result.get("attempts", 1),
        }

    if mode == "neural":
        _unmatched_explicit_table(question, schema)
        sql = _generate_with_local_transformer(question, schema, model, tokenizer, device, dialect)
        expected_table = _explicit_table_from_question(question, schema)
        corrected = False
        if (
            expected_table
            and is_read_only_select(sql)
            and not _references_table(sql, expected_table)
        ):
            sql = _schema_select_sql(question, schema)
            if sql is None:
                raise ValueError(
                    "The local Transformer returned SQL for a different table, "
                    "and the request could not be safely corrected from the active schema."
                )
            corrected = True
        if validator is not None:
            validator(sql)
        return {
            "sql": sql,
            "engine": (
                "Deterministic Schema Rules (local Transformer correction)"
                if corrected
                else "Local PyTorch Transformer (Schema-Grounded)"
            ),
            "explanation": (
                "The Transformer selected a different table, so this query was "
                "corrected using the active database schema."
                if corrected
                else "Generated locally by the schema-conditioned Transformer."
            ),
            "attempts": 1,
        }

    if mode == "rules":
        sql = _generate_with_rules(question, schema)
        if sql is not None:
            if validator is not None:
                validator(sql)
            return {
                "sql": sql,
                "engine": "Deterministic Schema Rules",
                "explanation": "Matched directly against active database schema rules.",
                "attempts": 1,
            }
        raise ValueError(
            "Could not match this request with deterministic rules. "
            "Try enabling LLM or Local Transformer mode."
        )

    # AUTO MODE: 1) Configured LLM -> 2) Deterministic Schema Rules -> 3) Local Transformer
    llm_error = None
    if resolved_llm:
        try:
            result = generate_sql_with_llm(
                question=question,
                schema=schema,
                llm_config=resolved_llm,
                dialect=dialect,
                rich_schema=rich_schema,
                history=history,
                validator=validator,
            )
            return {
                "sql": result["sql"],
                "engine": f"LLM ({result['provider']}:{result['model']})",
                "explanation": result.get("explanation", ""),
                "attempts": result.get("attempts", 1),
            }
        except Exception as exc:
            llm_error = str(exc)

    rules_error = None
    try:
        sql = _generate_with_rules(question, schema)
        if sql is not None:
            if validator is not None:
                validator(sql)
            return {
                "sql": sql,
                "engine": "Deterministic Schema Rules",
                "explanation": (
                    f"LLM fallback ({llm_error})" if llm_error else "Matched against active schema."
                ),
                "attempts": 1,
            }
    except Exception as exc:
        rules_error = exc

    if model is not None and tokenizer is not None and device is not None:
        try:
            sql = _generate_with_local_transformer(question, schema, model, tokenizer, device, dialect)
            if validator is not None:
                validator(sql)
            return {
                "sql": sql,
                "engine": "Local PyTorch Transformer (Schema-Grounded)",
                "explanation": "Generated locally using schema-grounded neural decoding.",
                "attempts": 1,
            }
        except Exception:
            pass

    if rules_error is not None:
        raise rules_error

    if llm_error:
        raise ValueError(f"GenAI generation failed: {llm_error}")

    raise ValueError(
        "I could not map this request to a supported query using the active "
        "database schema. Specify the table, columns, filters, and requested "
        "operation more explicitly, or configure an LLM provider in the sidebar."
    )


def generate_sql(
    question,
    schema,
    model=None,
    tokenizer=None,
    device=None,
    mode="auto",
    llm_config=None,
    dialect="MySQL",
    rich_schema=None,
    history=None,
    validator=None,
):
    """Backward-compatible entry point returning the generated SQL string."""
    return generate_sql_detailed(
        question=question,
        schema=schema,
        model=model,
        tokenizer=tokenizer,
        device=device,
        mode=mode,
        llm_config=llm_config,
        dialect=dialect,
        rich_schema=rich_schema,
        history=history,
        validator=validator,
    )["sql"]
