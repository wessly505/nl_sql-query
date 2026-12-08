import sqlite3
from pathlib import Path

from database.sql_safety import (
    build_write_where_clause,
    is_read_only_select,
    parse_generated_write,
    quote_identifier,
)

DB_PATH = Path(__file__).resolve().parent / "company.db"


def get_connection(db_path=None):
    target = Path(db_path) if db_path else DB_PATH
    return sqlite3.connect(target)


def execute_query(query, db_path=None):
    if not is_read_only_select(query):
        raise ValueError("Only one read-only SELECT query can be executed.")

    target = Path(db_path) if db_path else DB_PATH
    connection = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)

    try:
        connection.execute("PRAGMA query_only = ON")
        cursor = connection.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        columns = [
            description[0]
            for description in cursor.description
        ] if cursor.description else []
        return columns, results
    finally:
        connection.close()


def execute_query_limited(query, max_rows=500, db_path=None):
    if not is_read_only_select(query):
        raise ValueError("Only one read-only SELECT query can be executed.")
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or not 1 <= max_rows <= 500:
        raise ValueError("The result row limit must be an integer between 1 and 500.")

    target = Path(db_path) if db_path else DB_PATH
    connection = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        cursor = connection.cursor()
        cursor.execute(query)
        rows = cursor.fetchmany(max_rows + 1)
        columns = [
            description[0]
            for description in cursor.description
        ] if cursor.description else []
        truncated = len(rows) > max_rows
        return columns, rows[:max_rows], truncated
    finally:
        connection.close()


def validate_select_sql(query, db_path=None):
    """Validate a read-only SELECT query against SQLite via EXPLAIN QUERY PLAN."""
    if not is_read_only_select(query):
        raise ValueError("Only one read-only SELECT query can be executed.")
    target = Path(db_path) if db_path else DB_PATH
    connection = sqlite3.connect(f"{target.as_uri()}?mode=ro", uri=True)
    try:
        connection.execute("PRAGMA query_only = ON")
        connection.execute(f"EXPLAIN QUERY PLAN {query.strip().rstrip(';')}")
    finally:
        connection.close()


def get_database_schema(db_path=None):
    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]
        schema = {}
        for table in tables:
            cursor.execute(f"PRAGMA table_info({quote_identifier(table)})")
            schema[table] = [row[1] for row in cursor.fetchall()]
        return schema
    finally:
        connection.close()


def get_database_table_metadata(db_path=None):
    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]
        metadata = {}
        for table in tables:
            cursor.execute(f"PRAGMA table_info({quote_identifier(table)})")
            cols = []
            for row in cursor.fetchall():
                name = row[1]
                col_type = row[2]
                notnull = row[3]
                default_val = row[4]
                pk = row[5]
                cols.append({
                    "name": name,
                    "data_type": (col_type or "text").lower(),
                    "nullable": not bool(notnull),
                    "default": default_val,
                    "extra": "auto_increment" if pk and "int" in (col_type or "").lower() else "",
                    "key": "PRI" if pk else "",
                })
            metadata[table] = cols
        return metadata
    finally:
        connection.close()


def get_database_foreign_keys(db_path=None):
    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        tables = [row[0] for row in cursor.fetchall()]
        fks = []
        for table in tables:
            cursor.execute(f"PRAGMA foreign_key_list({quote_identifier(table)})")
            for row in cursor.fetchall():
                fks.append({
                    "from_table": table,
                    "from_column": row[3],
                    "to_table": row[2],
                    "to_column": row[4],
                })
        return fks
    finally:
        connection.close()


def fetch_table_rows(table, limit=100, db_path=None):
    table_sql = quote_identifier(table)
    if not 1 <= limit <= 500:
        raise ValueError("The row limit must be between 1 and 500.")
    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(f"SELECT * FROM {table_sql} LIMIT ?", (limit,))
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description]
        return columns, rows
    finally:
        connection.close()


def update_table_row(table, key_values, changes, db_path=None):
    if not key_values:
        raise ValueError("A primary key is required to update a row.")
    if not changes:
        raise ValueError("Change at least one field before saving.")

    table_sql = quote_identifier(table)
    set_clause = ", ".join(f"{quote_identifier(col)} = ?" for col in changes)
    where_clause = " AND ".join(f"{quote_identifier(col)} = ?" for col in key_values)
    params = tuple(
        float(v) if type(v).__name__ == "Decimal" else v
        for v in list(changes.values()) + list(key_values.values())
    )

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(f"UPDATE {table_sql} SET {set_clause} WHERE {where_clause}", params)
        affected = cursor.rowcount
        connection.commit()
        return affected
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def insert_table_row(table, values, db_path=None):
    if not values:
        raise ValueError("Provide at least one value to insert.")

    table_sql = quote_identifier(table)
    cols_sql = ", ".join(quote_identifier(col) for col in values)
    placeholders = ", ".join("?" for _ in values)
    params = tuple(
        float(v) if type(v).__name__ == "Decimal" else v
        for v in values.values()
    )

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"INSERT INTO {table_sql} ({cols_sql}) VALUES ({placeholders})",
            params,
        )
        affected = cursor.rowcount
        connection.commit()
        return affected
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_table_row(table, key_values, db_path=None):
    if not key_values:
        raise ValueError("A primary key is required to delete a row.")

    table_sql = quote_identifier(table)
    where_clause = " AND ".join(f"{quote_identifier(col)} = ?" for col in key_values)
    params = tuple(
        float(v) if type(v).__name__ == "Decimal" else v
        for v in key_values.values()
    )

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(f"DELETE FROM {table_sql} WHERE {where_clause}", params)
        affected = cursor.rowcount
        connection.commit()
        return affected
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def preview_generated_write(query, schema, db_path=None):
    operation = parse_generated_write(query, schema)
    if operation["operation"] == "INSERT":
        return operation, 1
    if operation["operation"] in {
        "CREATE_TABLE", "DROP_TABLE", "ADD_COLUMN",
        "DROP_COLUMN", "RENAME_COLUMN",
    }:
        return operation, None

    table_sql = quote_identifier(operation["table"])
    conditions = operation["conditions"]
    where_clause, parameters = build_write_where_clause(conditions, "?")
    params = tuple(
        float(value) if type(value).__name__ == "Decimal" else value
        for value in parameters
    )
    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"SELECT COUNT(*) FROM {table_sql} WHERE {where_clause}",
            params,
        )
        return operation, cursor.fetchone()[0]
    finally:
        connection.close()


def _delete_generated_rows(table, conditions, db_path=None):
    table_sql = quote_identifier(table)
    where_clause, parameters = build_write_where_clause(conditions, "?")
    params = tuple(
        float(value) if type(value).__name__ == "Decimal" else value
        for value in parameters
    )

    connection = get_connection(db_path)
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"DELETE FROM {table_sql} WHERE {where_clause}",
            params,
        )
        affected = cursor.rowcount
        connection.commit()
        return affected
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def execute_generated_write(operation, db_path=None):
    if operation["operation"] == "INSERT":
        return insert_table_row(operation["table"], operation["values"], db_path=db_path)
    if operation["operation"] in {
        "CREATE_TABLE", "DROP_TABLE", "ADD_COLUMN",
        "DROP_COLUMN", "RENAME_COLUMN",
    }:
        connection = get_connection(db_path)
        try:
            cursor = connection.cursor()
            cursor.execute(operation["sql"])
            affected = cursor.rowcount
            connection.commit()
            return affected
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    if operation["operation"] == "DELETE":
        return _delete_generated_rows(
            operation["table"],
            operation["conditions"],
            db_path=db_path,
        )
    conditions = {
        column: value
        for column, _, value in operation["conditions"].values()
    }
    return update_table_row(
        operation["table"],
        conditions,
        operation["changes"],
        db_path=db_path,
    )
