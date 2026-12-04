from dataclasses import dataclass
import re

from database.sql_safety import is_read_only_select, parse_generated_write


@dataclass
class ValidationResult:
    """Result returned by SQLValidationAgent."""

    is_valid: bool
    statement_type: str  # read | write | ddl | invalid
    sql: str
    error_message: str = ""
    requires_confirmation: bool = False


_DDL_OPERATIONS = {
    "CREATE_TABLE", "DROP_TABLE", "ADD_COLUMN", "DROP_COLUMN", "RENAME_COLUMN",
}


def _strip_literals_and_aliases(sql):
    return re.sub(r"'(?:''|[^'])*'", "''", sql)


def _validate_select_schema_references(sql, schema):
    """Verify FROM/JOIN tables and qualified table.column references against active schema."""
    if not schema:
        return
    cleaned = _strip_literals_and_aliases(sql)
    schema_lower = {t.lower(): {c.lower() for c in cols} for t, cols in schema.items()}

    # Collect CTE names defined via WITH <name> AS (...)
    cte_names = {
        m.group(1).lower()
        for m in re.finditer(r"\b(?:WITH|,)\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s+AS\s*\(", cleaned, re.IGNORECASE)
    }

    referenced_tables = {}
    table_ref_pattern = re.compile(
        r"\b(?:FROM|JOIN)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?"
        r"(?:\s+(?:AS\s+)?`?([A-Za-z_][A-Za-z0-9_]*)`?)?",
        re.IGNORECASE,
    )
    reserved_after_table = {
        "where", "join", "inner", "left", "right", "cross", "on", "group",
        "having", "order", "limit", "union", "set",
    }
    for match in table_ref_pattern.finditer(cleaned):
        raw_table, raw_alias = match.groups()
        t_lower = raw_table.lower()
        if t_lower in cte_names:
            continue
        if t_lower not in schema_lower:
            raise ValueError(f"Unknown table '{raw_table}' in generated SQL.")
        referenced_tables[t_lower] = schema_lower[t_lower]
        if raw_alias and raw_alias.lower() not in reserved_after_table:
            referenced_tables[raw_alias.lower()] = schema_lower[t_lower]

    if not referenced_tables and not cte_names:
        raise ValueError("Generated SELECT query must reference an existing schema table.")

    # Collect AS aliases so SELECT expressions like SUM(x) AS total_value are allowed in ORDER BY / HAVING
    select_aliases = {
        m.group(1).lower()
        for m in re.finditer(r"\bAS\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", cleaned, re.IGNORECASE)
    }
    all_valid_columns = set()
    for cols in referenced_tables.values():
        all_valid_columns.update(cols)

    # Verify table-qualified columns (table.column)
    for q_match in re.finditer(
        r"`?([A-Za-z_][A-Za-z0-9_]*)`?\.`?([A-Za-z_][A-Za-z0-9_]*)`?",
        cleaned,
    ):
        tbl_ref, col_ref = q_match.group(1).lower(), q_match.group(2).lower()
        if tbl_ref in referenced_tables and col_ref not in referenced_tables[tbl_ref]:
            raise ValueError(f"Unknown column '{q_match.group(2)}' on '{q_match.group(1)}'.")

    # Verify backticked unqualified column identifiers exist in referenced tables
    if referenced_tables and not cte_names:
        for b_match in re.finditer(r"(?<!\.)`([A-Za-z_][A-Za-z0-9_]*)`(?!\.)", cleaned):
            ident = b_match.group(1)
            ident_l = ident.lower()
            if ident_l in referenced_tables or ident_l in select_aliases:
                continue
            if ident_l not in all_valid_columns:
                raise ValueError(f"Unknown column '{ident}' in referenced table(s).")


class SQLValidationAgent:
    """Centralized safety and schema validation agent; cannot be bypassed."""

    name = "SQLValidationAgent"

    def run(self, sql, schema, adapter=None, custom_validator=None):
        candidate = (sql or "").strip().rstrip(";").strip()
        if not candidate:
            return ValidationResult(
                is_valid=False,
                statement_type="invalid",
                sql="",
                error_message="Generated SQL is empty.",
            )

        try:
            if is_read_only_select(candidate):
                _validate_select_schema_references(candidate, schema)
                if custom_validator is not None:
                    custom_validator(candidate)
                elif adapter is not None:
                    adapter.validate_select_sql(candidate)
                return ValidationResult(
                    is_valid=True,
                    statement_type="read",
                    sql=candidate,
                    requires_confirmation=False,
                )

            operation = parse_generated_write(candidate, schema)
            if custom_validator is not None:
                custom_validator(candidate)
            stmt_type = "ddl" if operation["operation"] in _DDL_OPERATIONS else "write"
            return ValidationResult(
                is_valid=True,
                statement_type=stmt_type,
                sql=operation.get("sql", candidate),
                requires_confirmation=True,
            )
        except Exception as exc:
            return ValidationResult(
                is_valid=False,
                statement_type="invalid",
                sql=candidate,
                error_message=str(exc),
                requires_confirmation=True,
            )
