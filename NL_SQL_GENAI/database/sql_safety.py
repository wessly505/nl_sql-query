import re
from decimal import Decimal


_SQL_IDENTIFIER = r"(?:`[A-Za-z_][A-Za-z0-9_]*`|[A-Za-z_][A-Za-z0-9_]*)"
_SQL_LITERAL = r"(?:'(?:''|[^'])*'|[+-]?(?:\d+(?:\.\d*)?|\.\d+)|NULL)"


def quote_identifier(identifier):
    """Validate and backtick-quote a SQL identifier."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
        raise ValueError(f"Unsupported SQL identifier: {identifier}")
    return f"`{identifier}`"


def unquote_identifier(identifier):
    """Strip surrounding backticks or double quotes from a SQL identifier."""
    if (
        len(identifier) >= 2
        and identifier[0] == identifier[-1]
        and identifier[0] in {"`", '"'}
    ):
        return identifier[1:-1]
    return identifier


def sql_value(literal):
    """Convert a SQL literal string into a Python parameter value."""
    if literal.upper() == "NULL":
        return None
    if literal.startswith("'"):
        return literal[1:-1].replace("''", "'")
    if "." in literal:
        return Decimal(literal)
    return int(literal)


def split_sql_list(value):
    """Split a comma-separated SQL list while respecting single-quoted strings."""
    parts = []
    start = 0
    in_string = False
    index = 0

    while index < len(value):
        character = value[index]
        if character == "'":
            if in_string and index + 1 < len(value) and value[index + 1] == "'":
                index += 2
                continue
            in_string = not in_string
        elif character == "," and not in_string:
            parts.append(value[start:index].strip())
            start = index + 1
        index += 1

    if in_string:
        raise ValueError("Unterminated string literal.")
    parts.append(value[start:].strip())
    return parts


def _strip_single_quoted_strings(query):
    """Replace single-quoted string contents with empty quotes for safe keyword inspection."""
    return re.sub(r"'(?:''|[^'])*'", "''", query)


def is_read_only_select(query):
    """Return True if query is a single read-only SELECT or WITH...SELECT statement."""
    if not query or not isinstance(query, str):
        return False
    normalized = query.strip()
    if normalized.endswith(";"):
        normalized = normalized[:-1].strip()
    if not normalized:
        return False

    stripped = _strip_single_quoted_strings(normalized)
    if ";" in stripped:
        return False
    if re.search(r"--|/\*", stripped):
        return False

    lowered = stripped.lstrip().lower()
    if not (lowered.startswith("select ") or lowered.startswith("with ")):
        return False

    forbidden = re.search(
        r"\b(?:INTO\s+(?:OUTFILE|DUMPFILE)|FOR\s+UPDATE|"
        r"LOCK\s+IN\s+SHARE\s+MODE|INSERT|UPDATE|DELETE|DROP|ALTER|"
        r"CREATE|TRUNCATE|REPLACE|ATTACH|DETACH|PRAGMA|GRANT|REVOKE|"
        r"LOAD_FILE|EXEC|CALL)\b",
        stripped,
        re.IGNORECASE,
    )
    return forbidden is None


def resolve_schema_names(schema, table, columns):
    """Resolve case-insensitive table and column names against the active schema."""
    tables = {
        name.lower(): (name, column_names)
        for name, column_names in schema.items()
    }
    match = tables.get(table.lower())
    if not match:
        raise ValueError(f"Unknown table: {table}")

    actual_table, actual_columns = match
    column_map = {name.lower(): name for name in actual_columns}
    for column in columns:
        if column.lower() not in column_map:
            raise ValueError(
                f"Unknown column '{column}' in table '{actual_table}'."
            )

    return actual_table, column_map


def parse_write_conditions(conditions, column_map):
    """Parse equality conditions joined with AND for safe parameterized writes."""
    condition_pattern = re.compile(
        rf"\s*({_SQL_IDENTIFIER})\s*=\s*({_SQL_LITERAL})"
        rf"(?:\s+AND\s+|$)",
        re.IGNORECASE,
    )
    parsed = {}
    remaining = conditions
    while remaining.strip():
        match = condition_pattern.match(remaining)
        if not match:
            raise ValueError(
                "Natural-language changes support only equality conditions "
                "joined with AND."
            )
        column = unquote_identifier(match.group(1))
        column_key = column.lower()
        if column_key not in column_map:
            raise ValueError(f"Unknown condition column: {column}")
        if column_key in parsed:
            raise ValueError(f"Repeated condition column: {column}")
        parsed[column_key] = (
            column_map[column_key],
            "=",
            sql_value(match.group(2)),
        )
        remaining = remaining[match.end():]

    if not parsed:
        raise ValueError("An UPDATE must include at least one WHERE condition.")
    return parsed


def parse_delete_conditions(conditions, column_map):
    """Parse simple comparison conditions joined with AND for a DELETE."""
    condition_pattern = re.compile(
        rf"\s*({_SQL_IDENTIFIER})\s*(<=|>=|<>|!=|=|<|>)\s*({_SQL_LITERAL})"
        rf"(?:\s+AND\s+|$)",
        re.IGNORECASE,
    )
    parsed = {}
    remaining = conditions
    while remaining.strip():
        match = condition_pattern.match(remaining)
        if not match:
            raise ValueError(
                "DELETE conditions must use simple column comparisons joined with AND."
            )
        column = unquote_identifier(match.group(1))
        column_key = column.lower()
        if column_key not in column_map:
            raise ValueError(f"Unknown condition column: {column}")
        if column_key in parsed:
            raise ValueError(f"Repeated condition column: {column}")
        parsed[column_key] = (
            column_map[column_key],
            match.group(2),
            sql_value(match.group(3)),
        )
        remaining = conditions[match.end():]

    if not parsed:
        raise ValueError("A DELETE must include at least one WHERE condition.")
    return parsed


def build_write_where_clause(conditions, placeholder):
    """Build a parameterized AND-only WHERE clause from validated write conditions."""
    if placeholder not in {"?", "%s"}:
        raise ValueError("Unsupported SQL parameter placeholder.")

    clauses = []
    parameters = []
    allowed_operators = {"=", "<", "<=", ">", ">=", "<>", "!="}
    for column, operator, value in conditions.values():
        if operator not in allowed_operators:
            raise ValueError(f"Unsupported write condition operator: {operator}")
        clauses.append(
            f"{quote_identifier(column)} {operator} {placeholder}"
        )
        parameters.append(value)

    if not clauses:
        raise ValueError("At least one write condition is required.")
    return " AND ".join(clauses), tuple(parameters)


def parse_generated_write(query, schema):
    """Validate and parse a single INSERT, UPDATE, DELETE, or DDL statement."""
    statement = query.strip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()
    if not statement or ";" in _strip_single_quoted_strings(statement):
        raise ValueError(
            "Only one INSERT, UPDATE, or conditional DELETE statement is allowed."
        )

    create_match = re.fullmatch(
        rf"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?({_SQL_IDENTIFIER})\s*\((.*)\)",
        statement,
        re.IGNORECASE | re.DOTALL,
    )
    if create_match:
        raw_table, definitions = create_match.groups()
        table = unquote_identifier(raw_table)
        if any(name.lower() == table.lower() for name in schema):
            raise ValueError(f"Table already exists: {table}")
        column_definitions = []
        seen_columns = set()
        type_pattern = (
            r"(?:TINYINT|SMALLINT|MEDIUMINT|INT|INTEGER|BIGINT|"
            r"DECIMAL|NUMERIC|FLOAT|DOUBLE|REAL|CHAR|VARCHAR|TEXT|"
            r"DATE|DATETIME|TIMESTAMP|BOOLEAN|BOOL)"
            r"(?:\s*\(\s*\d+(?:\s*,\s*\d+)?\s*\))?"
        )
        definition_pattern = re.compile(
            rf"\s*({_SQL_IDENTIFIER})\s+({type_pattern})"
            rf"((?:\s+(?:NOT\s+NULL|NULL|AUTO_INCREMENT|AUTOINCREMENT|"
            rf"PRIMARY\s+KEY|UNIQUE|DEFAULT\s+(?:{_SQL_LITERAL})))*)\s*",
            re.IGNORECASE,
        )
        for definition in split_sql_list(definitions):
            match = definition_pattern.fullmatch(definition)
            if not match:
                raise ValueError(
                    "CREATE TABLE supports simple typed columns with optional "
                    "NULL, DEFAULT, AUTO_INCREMENT, and PRIMARY KEY clauses."
                )
            raw_column, data_type, constraints = match.groups()
            column = unquote_identifier(raw_column)
            if column.lower() in seen_columns:
                raise ValueError(f"Repeated CREATE TABLE column: {column}")
            seen_columns.add(column.lower())
            column_definitions.append(
                f"{quote_identifier(column)} {data_type.upper()}"
                f"{constraints}"
            )
        if not column_definitions:
            raise ValueError("A table must contain at least one column.")
        return {
            "operation": "CREATE_TABLE",
            "table": table,
            "sql": (
                f"CREATE TABLE {quote_identifier(table)} "
                f"({', '.join(column_definitions)})"
            ),
        }

    drop_match = re.fullmatch(
        rf"DROP\s+TABLE\s+({_SQL_IDENTIFIER})",
        statement,
        re.IGNORECASE,
    )
    if drop_match:
        table, _ = resolve_schema_names(
            schema,
            unquote_identifier(drop_match.group(1)),
            [],
        )
        return {
            "operation": "DROP_TABLE",
            "table": table,
            "sql": f"DROP TABLE {quote_identifier(table)}",
        }

    alter_match = re.fullmatch(
        rf"ALTER\s+TABLE\s+({_SQL_IDENTIFIER})\s+"
        rf"(ADD\s+(?:COLUMN\s+)?({_SQL_IDENTIFIER})\s+(.+)|"
        rf"DROP\s+(?:COLUMN\s+)?({_SQL_IDENTIFIER})|"
        rf"RENAME\s+COLUMN\s+({_SQL_IDENTIFIER})\s+TO\s+({_SQL_IDENTIFIER}))",
        statement,
        re.IGNORECASE | re.DOTALL,
    )
    if alter_match:
        raw_table, _, raw_add_column, add_definition, raw_drop_column, raw_old, raw_new = (
            alter_match.groups()
        )
        table, column_map = resolve_schema_names(
            schema,
            unquote_identifier(raw_table),
            [],
        )
        if raw_add_column:
            column = unquote_identifier(raw_add_column)
            if column.lower() in column_map:
                raise ValueError(f"Column already exists: {column}")
            definition = f"{column} {add_definition}"
            create_sql = parse_generated_write(
                f"CREATE TABLE `temporary_table` ({definition})",
                {},
            )["sql"]
            validated_definition = create_sql[
                create_sql.index("(") + 1:-1
            ]
            return {
                "operation": "ADD_COLUMN",
                "table": table,
                "sql": (
                    f"ALTER TABLE {quote_identifier(table)} "
                    f"ADD COLUMN {validated_definition}"
                ),
            }
        if raw_drop_column:
            column = unquote_identifier(raw_drop_column)
            actual_column = column_map.get(column.lower())
            if actual_column is None:
                raise ValueError(f"Unknown column: {column}")
            return {
                "operation": "DROP_COLUMN",
                "table": table,
                "sql": (
                    f"ALTER TABLE {quote_identifier(table)} "
                    f"DROP COLUMN {quote_identifier(actual_column)}"
                ),
            }

        old_column = unquote_identifier(raw_old)
        new_column = unquote_identifier(raw_new)
        actual_old = column_map.get(old_column.lower())
        if actual_old is None:
            raise ValueError(f"Unknown column: {old_column}")
        if new_column.lower() in column_map:
            raise ValueError(f"Column already exists: {new_column}")
        return {
            "operation": "RENAME_COLUMN",
            "table": table,
            "sql": (
                f"ALTER TABLE {quote_identifier(table)} "
                f"RENAME COLUMN {quote_identifier(actual_old)} "
                f"TO {quote_identifier(new_column)}"
            ),
        }

    delete_match = re.fullmatch(
        rf"DELETE\s+FROM\s+({_SQL_IDENTIFIER})\s+WHERE\s+(.+)",
        statement,
        re.IGNORECASE | re.DOTALL,
    )
    if delete_match:
        raw_table, conditions = delete_match.groups()
        table, column_map = resolve_schema_names(
            schema,
            unquote_identifier(raw_table),
            [],
        )
        parsed_conditions = parse_delete_conditions(conditions, column_map)
        return {
            "operation": "DELETE",
            "table": table,
            "conditions": parsed_conditions,
        }

    update_match = re.fullmatch(
        rf"UPDATE\s+({_SQL_IDENTIFIER})\s+SET\s+(.+?)\s+WHERE\s+(.+)",
        statement,
        re.IGNORECASE | re.DOTALL,
    )
    if update_match:
        raw_table, assignments, conditions = update_match.groups()
        table, column_map = resolve_schema_names(
            schema,
            unquote_identifier(raw_table),
            [],
        )
        assignment_pattern = re.compile(
            rf"\s*({_SQL_IDENTIFIER})\s*=\s*({_SQL_LITERAL})\s*",
            re.IGNORECASE,
        )
        changes = {}
        for assignment in split_sql_list(assignments):
            match = assignment_pattern.fullmatch(assignment)
            if not match:
                raise ValueError(
                    "Updates support simple column = value assignments only."
                )
            column = unquote_identifier(match.group(1))
            key = column.lower()
            if key not in column_map:
                raise ValueError(f"Unknown update column: {column}")
            if key in changes:
                raise ValueError(f"Repeated update column: {column}")
            changes[key] = (column_map[key], sql_value(match.group(2)))

        if not changes:
            raise ValueError("Provide at least one field to update.")
        parsed_conditions = parse_write_conditions(conditions, column_map)
        return {
            "operation": "UPDATE",
            "table": table,
            "changes": {column: value for column, value in changes.values()},
            "conditions": parsed_conditions,
        }

    insert_match = re.fullmatch(
        rf"INSERT\s+INTO\s+({_SQL_IDENTIFIER})\s*"
        rf"\((.*?)\)\s*VALUES\s*\((.*?)\)",
        statement,
        re.IGNORECASE | re.DOTALL,
    )
    if insert_match:
        raw_table, raw_columns, raw_values = insert_match.groups()
        raw_column_list = split_sql_list(raw_columns)
        raw_value_list = split_sql_list(raw_values)
        if len(raw_column_list) != len(raw_value_list):
            raise ValueError("INSERT columns and values must have matching counts.")

        table, column_map = resolve_schema_names(
            schema,
            unquote_identifier(raw_table),
            [unquote_identifier(column) for column in raw_column_list],
        )
        values = {}
        for column, literal in zip(raw_column_list, raw_value_list):
            if not re.fullmatch(_SQL_IDENTIFIER, column):
                raise ValueError("Unsupported INSERT column syntax.")
            if not re.fullmatch(_SQL_LITERAL, literal, re.IGNORECASE):
                raise ValueError("INSERT values must be simple literals.")
            name = unquote_identifier(column)
            key = name.lower()
            if key in values:
                raise ValueError(f"Repeated INSERT column: {name}")
            values[key] = (column_map[key], sql_value(literal))

        return {
            "operation": "INSERT",
            "table": table,
            "values": {column: value for column, value in values.values()},
        }

    raise ValueError(
        "Only one simple INSERT, conditional UPDATE, conditional DELETE, "
        "or validated CREATE, DROP, or ALTER TABLE operation is supported."
    )
