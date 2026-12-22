from dataclasses import dataclass, field
import re

from agents.context_agent import parse_sql_state
from database.sql_safety import is_read_only_select, parse_generated_write


@dataclass
class ValidationResult:
    """Result returned by SQLValidationAgent."""

    is_valid: bool
    statement_type: str  # read | write | ddl | invalid
    sql: str
    error_message: str = ""
    requires_confirmation: bool = False
    validation_checks: dict = field(default_factory=lambda: {
        "syntax": "pending",
        "safety": "pending",
        "semantic": "pending",
    })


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


def _validate_semantic_and_dialect(
    sql,
    question=None,
    dialect=None,
    understanding=None,
    schema=None,
):
    """Level 3 validation: dialect compatibility, GROUP BY consistency, and question/understanding alignment."""
    cleaned = _strip_literals_and_aliases(sql)
    low = cleaned.lower()
    d_low = (dialect or "").strip().lower()

    # 1. Dialect compatibility checks
    if d_low == "sqlite":
        if re.search(r"\bright\s+join\b", low):
            raise ValueError("SQLite does not support RIGHT JOIN; rewrite as LEFT JOIN.")
        if re.search(r"\btruncate\s+table\b", low):
            raise ValueError("SQLite does not support TRUNCATE TABLE; use DELETE FROM.")
        if re.search(r"\bon\s+duplicate\s+key\s+update\b", low):
            raise ValueError("SQLite does not support ON DUPLICATE KEY UPDATE; use ON CONFLICT DO UPDATE.")
        if re.search(r"\bdate_format\s*\(", low):
            raise ValueError("SQLite does not support DATE_FORMAT(); use strftime().")
    elif d_low == "mysql":
        if re.search(r"\bstrftime\s*\(", low):
            raise ValueError("MySQL does not support strftime(); use DATE_FORMAT().")
        if re.search(r"\bon\s+conflict\s*\(", low):
            raise ValueError("MySQL does not support ON CONFLICT; use ON DUPLICATE KEY UPDATE.")

    # 2. HAVING without GROUP BY
    if re.search(r"\bhaving\b", low) and not re.search(r"\bgroup\s+by\b", low):
        raise ValueError("Semantic error: HAVING clause requires a GROUP BY clause.")

    # 3. Mix of aggregate and non-aggregated columns without GROUP BY (ignore window OVER and subqueries/CTEs)
    if is_read_only_select(sql) and not re.search(r"\bgroup\s+by\b|\bover\s*\(|\bwith\b|\bunion\b|\bintersect\b|\bexcept\b", low):
        m_sel = re.match(r"^\s*SELECT\s+(?:DISTINCT\s+)?(.*?)\s+\bFROM\b", cleaned, re.IGNORECASE | re.DOTALL)
        if m_sel:
            sel_clause = m_sel.group(1)
            # Only inspect simple top-level select items without nested scalar subqueries
            if "(" not in re.sub(r"\b(?:COUNT|SUM|AVG|MIN|MAX|COALESCE|ROUND|UPPER|LOWER|ABS)\s*\([^()]*\)", "", sel_clause, flags=re.IGNORECASE):
                items = [it.strip() for it in sel_clause.split(",") if it.strip()]
                has_agg = any(re.search(r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", it, re.IGNORECASE) for it in items)
                has_bare_col = any(
                    not re.search(r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", it, re.IGNORECASE)
                    and re.search(r"[A-Za-z_][A-Za-z0-9_]*", it)
                    for it in items
                )
                if has_agg and has_bare_col:
                    raise ValueError(
                        "Semantic error: query mixes aggregated and non-aggregated columns without GROUP BY."
                    )

    # 4. Question-to-SQL sort direction alignment check (only when unambiguous)
    if question and is_read_only_select(sql):
        q_low = question.lower()
        if re.search(r"\b(?:highest|most|largest|greatest|top\s+\d+|maximum)\b", q_low) and not re.search(
            r"\b(?:lowest|least|smallest|minimum|bottom|ascending|asc)\b", q_low
        ):
            if re.search(r"\border\s+by\b[^;]*\basc\b", low) and not re.search(r"\bdesc\b", low):
                raise ValueError(
                    "Semantic mismatch: question requests highest/top results, but ORDER BY uses ASC instead of DESC."
                )
        if re.search(r"\b(?:lowest|least|smallest|minimum|bottom\s+\d+)\b", q_low) and not re.search(
            r"\b(?:highest|most|largest|greatest|maximum|top|descending|desc)\b", q_low
        ):
            if re.search(r"\border\s+by\b[^;]*\bdesc\b", low) and not re.search(r"\basc\b", low):
                raise ValueError(
                    "Semantic mismatch: question requests lowest/bottom results, but ORDER BY uses DESC instead of ASC."
                )

    # 5. Structured Input Understanding semantic verification (operation, tables, assignments vs conditions)
    if isinstance(understanding, dict) and understanding.get("used_llm"):
        exp_op = (understanding.get("operation") or "").upper()
        if exp_op in {"SELECT", "INSERT", "UPDATE", "DELETE"}:
            if exp_op == "SELECT" and not is_read_only_select(sql):
                raise ValueError(f"Semantic mismatch: expected SELECT query, got non-SELECT SQL.")
            if exp_op != "SELECT":
                first_kw = cleaned.lstrip().split(maxsplit=1)[0].upper() if cleaned.split() else ""
                if first_kw != exp_op:
                    raise ValueError(f"Semantic mismatch: expected {exp_op} operation, got {first_kw or 'UNKNOWN'}.")

        exp_tables = understanding.get("tables") or []
        for tbl in exp_tables:
            if not re.search(rf"(?<!\w)`?{re.escape(tbl.lower())}`?(?!\w)", low):
                raise ValueError(f"Semantic mismatch: generated SQL does not reference understood table `{tbl}`.")

        if exp_op == "UPDATE" and schema:
            op_parsed = parse_generated_write(sql, schema)
            if op_parsed.get("operation") == "UPDATE":
                actual_changes = {k.lower(): v for k, v in (op_parsed.get("changes") or {}).items()}
                actual_conds_details = {
                    col.lower(): (operator, val)
                    for col, operator, val in (op_parsed.get("conditions") or {}).values()
                }
                actual_conds = {
                    column: details[1]
                    for column, details in actual_conds_details.items()
                }
                for col, exp_val in (understanding.get("assignments") or {}).items():
                    cl = col.lower()
                    if cl not in actual_changes:
                        raise ValueError(
                            f"Semantic mismatch: UPDATE SET is missing understood assignment `{col} = {exp_val!r}`."
                        )
                    if str(actual_changes[cl]).strip().lower() != str(exp_val).strip().lower():
                        raise ValueError(
                            f"Semantic mismatch: UPDATE SET `{col}` has {actual_changes[cl]!r}, expected {exp_val!r}."
                        )
                for cond in understanding.get("conditions") or []:
                    cl = str(cond.get("column") or "").lower()
                    exp_val = cond.get("value")
                    if cl and cl not in actual_conds:
                        raise ValueError(
                            f"Semantic mismatch: UPDATE WHERE is missing understood condition `{cond.get('column')} = {exp_val!r}`."
                        )
                    if cl and str(actual_conds[cl]).strip().lower() != str(exp_val).strip().lower():
                        raise ValueError(
                            f"Semantic mismatch: UPDATE WHERE `{cond.get('column')}` has {actual_conds[cl]!r}, expected {exp_val!r}."
                        )
                _validate_value_types(
                    understanding.get("value_types") or {},
                    actual_changes,
                    actual_conds_details,
                )

        if exp_op == "DELETE" and schema:
            op_parsed = parse_generated_write(sql, schema)
            if op_parsed.get("operation") == "DELETE":
                actual_conds = {
                    col.lower(): (operator, val)
                    for col, operator, val in (op_parsed.get("conditions") or {}).values()
                }
                _validate_understood_conditions(
                    understanding.get("conditions") or [],
                    actual_conds,
                    statement_type="DELETE",
                )
                _validate_value_types(
                    understanding.get("value_types") or {},
                    {},
                    actual_conds,
                )

        if exp_op == "INSERT" and schema:
            op_parsed = parse_generated_write(sql, schema)
            if op_parsed.get("operation") == "INSERT":
                actual_values = {
                    col.lower(): val
                    for col, val in (op_parsed.get("values") or {}).items()
                }
                _validate_understood_assignments(
                    understanding.get("assignments") or {},
                    actual_values,
                    statement_type="INSERT",
                )
                _validate_value_types(
                    understanding.get("value_types") or {},
                    actual_values,
                    {},
                )

        if exp_op == "SELECT":
            state = parse_sql_state(sql)
            if state is None:
                raise ValueError("Semantic mismatch: expected SELECT query could not be parsed.")
            actual_tables = {table.lower() for table in state.tables}
            expected_tables = {
                str(table).lower()
                for table in (understanding.get("tables") or [])
            }
            if expected_tables and actual_tables != expected_tables:
                raise ValueError(
                    "Semantic mismatch: SELECT tables do not match the structured request "
                    f"(expected {sorted(expected_tables)}, got {sorted(actual_tables)})."
                )
            actual_conditions = _parse_select_conditions(state.where_conditions)
            _validate_understood_conditions(
                understanding.get("conditions") or [],
                actual_conditions,
                statement_type="SELECT",
            )
            _validate_value_types(
                understanding.get("value_types") or {},
                {},
                actual_conditions,
            )


def _parse_select_conditions(condition_sql_list):
    parsed = {}
    for condition in condition_sql_list or []:
        in_match = re.match(
            r"^\s*(?:`?[A-Za-z_][A-Za-z0-9_]*`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?"
            r"\s+IN\s*\((.+)\)\s*$",
            condition,
            re.IGNORECASE,
        )
        if in_match:
            column, values_text = in_match.groups()
            values = []
            for raw in values_text.split(","):
                value = raw.strip()
                if len(value) >= 2 and value[0] == value[-1] == "'":
                    value = value[1:-1].replace("''", "'")
                values.append(value)
            parsed[column.lower()] = ("IN", values)
            continue

        match = re.match(
            r"^\s*(?:`?[A-Za-z_][A-Za-z0-9_]*`?\.)?`?([A-Za-z_][A-Za-z0-9_]*)`?"
            r"\s*(<=|>=|<>|!=|=|<|>)\s*(.+?)\s*$",
            condition,
            re.IGNORECASE,
        )
        if not match:
            raise ValueError(
                f"Semantic mismatch: unsupported WHERE condition `{condition}`."
            )
        column, operator, raw_value = match.groups()
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] == "'":
            value = value[1:-1].replace("''", "'")
        elif re.fullmatch(r"-?\d+", value):
            value = int(value)
        elif re.fullmatch(r"-?\d+\.\d+", value):
            value = float(value)
        parsed[column.lower()] = (operator, value)
    return parsed


def _validate_understood_conditions(expected_conditions, actual_conditions, statement_type):
    expected = {}
    for condition in expected_conditions or []:
        if not isinstance(condition, dict):
            continue
        column = str(condition.get("column") or "").lower()
        if column:
            expected[column] = (
                str(condition.get("operator") or "=").upper(),
                str(condition.get("value")).strip(),
            )

    actual = {
        column.lower(): (
            str(details[0]).upper(),
            details[1],
        )
        for column, details in (actual_conditions or {}).items()
    }
    equivalent = expected.keys() == actual.keys()
    if equivalent:
        for column, (operator, value) in expected.items():
            actual_operator, actual_value = actual[column]
            if actual_operator == "IN" and operator == "=":
                values = [
                    str(item).strip().lower()
                    for item in (actual_value if isinstance(actual_value, list) else [])
                ]
                if str(value).strip().lower() not in values:
                    equivalent = False
            elif (
                actual_operator != operator
                or str(actual_value).strip().lower() != str(value).strip().lower()
            ):
                equivalent = False
    if not equivalent:
        raise ValueError(
            f"Semantic mismatch: {statement_type} WHERE conditions do not match "
            f"the structured request (expected {expected}, got {actual})."
        )


def _validate_understood_assignments(expected_assignments, actual_assignments, statement_type):
    expected = {
        str(column).lower(): str(value).strip()
        for column, value in (expected_assignments or {}).items()
    }
    actual = {
        str(column).lower(): str(value).strip()
        for column, value in (actual_assignments or {}).items()
    }
    if expected != actual:
        raise ValueError(
            f"Semantic mismatch: {statement_type} assignment values do not match "
            f"the structured request (expected {expected}, got {actual})."
        )


def _validate_value_types(expected_types, actual_assignments, actual_conditions):
    expected_types = {
        str(column).lower(): str(value_type).lower()
        for column, value_type in (expected_types or {}).items()
    }
    actual_values = {
        str(column).lower(): value
        for column, value in (actual_assignments or {}).items()
    }
    for column, details in (actual_conditions or {}).items():
        if isinstance(details, tuple) and len(details) >= 2:
            actual_values[str(column).lower()] = details[1]
        elif not isinstance(details, tuple):
            actual_values[str(column).lower()] = details

    for column, expected_type in expected_types.items():
        if column not in actual_values:
            continue
        value = actual_values[column]
        values = value if isinstance(value, list) else [value]
        if expected_type == "number" and not isinstance(value, (int, float)):
            if not all(isinstance(item, (int, float)) for item in values):
                raise ValueError(
                    f"Semantic mismatch: `{column}` is expected to be numeric, "
                    f"but SQL uses {value!r}."
                )
        if expected_type == "string" and not isinstance(value, str):
            if not all(isinstance(item, str) for item in values):
                raise ValueError(
                    f"Semantic mismatch: `{column}` is expected to be text, "
                    f"but SQL uses {value!r}."
                )
        if expected_type == "boolean" and not isinstance(value, bool):
            raise ValueError(
                f"Semantic mismatch: `{column}` is expected to be boolean, "
                f"but SQL uses {value!r}."
            )


def _validate_generated_explanation(explanation, understanding, schema=None):
    if not isinstance(explanation, str) or not explanation.strip():
        return
    lowered = explanation.lower()
    operation = str(understanding.get("operation") or "").upper()
    operation_words = {
        "SELECT": ("select", "show", "find", "retrieve"),
        "INSERT": ("insert", "add", "create"),
        "UPDATE": ("update", "change", "modify"),
        "DELETE": ("delete", "remove"),
    }
    for other_operation, words in operation_words.items():
        if other_operation != operation and any(
            re.search(rf"\b{re.escape(word)}\w*\b", lowered)
            for word in words
        ):
            raise ValueError(
                "Semantic mismatch: generated explanation describes a different "
                "SQL operation."
            )

    expected_tables = {
        str(table).lower()
        for table in (understanding.get("tables") or [])
    }
    mentioned_tables = set(
        re.findall(
            r"\b(?:from|into|update|table)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?",
            lowered,
        )
    )
    mentioned_tables -= {"set", "assignments", "where", "conditions"}
    if schema:
        schema_names = {str(table).lower() for table in schema}
        mentioned_tables &= schema_names
    if mentioned_tables and expected_tables and not mentioned_tables <= expected_tables:
        raise ValueError(
            "Semantic mismatch: generated explanation mentions a different table."
        )


class SQLValidationAgent:
    """Centralized safety and schema validation agent; cannot be bypassed."""

    name = "SQLValidationAgent"

    def run(
        self,
        sql,
        schema,
        adapter=None,
        custom_validator=None,
        auth_ctx=None,
        rbac_manager=None,
        question=None,
        dialect=None,
        understanding=None,
        generated_explanation=None,
    ):
        candidate = (sql or "").strip().rstrip(";").strip()
        checks = {
            "syntax": "pending",
            "safety": "pending",
            "semantic": "pending",
        }
        if not candidate:
            return ValidationResult(
                is_valid=False,
                statement_type="invalid",
                sql="",
                error_message="Generated SQL is empty.",
                validation_checks=checks,
            )

        if auth_ctx is not None:
            from database.rbac import authorize_sql

            allowed, auth_err, op_type, tables = authorize_sql(candidate, auth_ctx, full_schema=schema)
            if not allowed:
                if rbac_manager is not None:
                    rbac_manager.log_audit(
                        username=auth_ctx.username,
                        role=auth_ctx.role,
                        action="ACCESS_DENIED",
                        outcome="denied",
                        table_names=tables,
                        sql_preview=candidate,
                        detail=auth_err,
                    )
                return ValidationResult(
                    is_valid=False,
                    statement_type="invalid",
                    sql=candidate,
                    error_message=auth_err,
                    requires_confirmation=True,
                    validation_checks={**checks, "safety": "failed"},
                )

        checks["safety"] = "passed"
        stage = "syntax"
        try:
            eff_dialect = dialect or (getattr(adapter, "dialect", None) if adapter is not None else None)
            if is_read_only_select(candidate):
                stage = "syntax"
                _validate_select_schema_references(candidate, schema)
                checks["syntax"] = "passed"
                stage = "semantic"
                _validate_semantic_and_dialect(
                    candidate,
                    question=question,
                    dialect=eff_dialect,
                    understanding=understanding,
                    schema=schema,
                )
                checks["semantic"] = "passed"
                stage = "syntax"
                if isinstance(understanding, dict) and understanding.get("used_llm"):
                    _validate_generated_explanation(
                        generated_explanation,
                        understanding,
                        schema,
                    )
                if custom_validator is not None:
                    custom_validator(candidate)
                elif adapter is not None:
                    adapter.validate_select_sql(candidate)
                checks["syntax"] = "passed"
                return ValidationResult(
                    is_valid=True,
                    statement_type="read",
                    sql=candidate,
                    requires_confirmation=False,
                    validation_checks=checks,
                )

            stage = "semantic"
            _validate_semantic_and_dialect(
                candidate,
                question=question,
                dialect=eff_dialect,
                understanding=understanding,
                schema=schema,
            )
            checks["semantic"] = "passed"
            stage = "syntax"
            if isinstance(understanding, dict) and understanding.get("used_llm"):
                _validate_generated_explanation(
                    generated_explanation,
                    understanding,
                    schema,
                )
            operation = parse_generated_write(candidate, schema)
            checks["syntax"] = "passed"
            if custom_validator is not None:
                custom_validator(candidate)
            stmt_type = "ddl" if operation["operation"] in _DDL_OPERATIONS else "write"
            return ValidationResult(
                is_valid=True,
                statement_type=stmt_type,
                sql=operation.get("sql", candidate),
                requires_confirmation=True,
                validation_checks=checks,
            )
        except Exception as exc:
            checks[stage] = "failed"
            return ValidationResult(
                is_valid=False,
                statement_type="invalid",
                sql=candidate,
                error_message=str(exc),
                requires_confirmation=True,
                validation_checks=checks,
            )
