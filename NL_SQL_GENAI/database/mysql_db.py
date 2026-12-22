import os

import mysql.connector
from mysql.connector import Error

from database.sql_safety import (
    build_write_where_clause,
    is_read_only_select,
    parse_generated_write as _parse_generated_write,
    quote_identifier,
)


def get_connection(read_only=False):
    database = os.environ.get("MYSQL_DATABASE")
    if read_only and os.environ.get("MYSQL_RO_USER") and os.environ.get("MYSQL_RO_PASSWORD") is not None:
        user = os.environ.get("MYSQL_RO_USER")
        password = os.environ.get("MYSQL_RO_PASSWORD")
    else:
        user = os.environ.get("MYSQL_USER")
        password = os.environ.get("MYSQL_PASSWORD")

    if not database:
        raise ValueError(
            "Set MYSQL_DATABASE to the name of an existing MySQL database."
        )

    if not user or password is None:
        raise ValueError(
            "Set MYSQL_USER and MYSQL_PASSWORD in your environment before "
            "connecting to MySQL."
        )

    return mysql.connector.connect(
        host=os.environ.get("MYSQL_HOST", "127.0.0.1"),
        port=int(os.environ.get("MYSQL_PORT", "3306")),
        database=database,
        user=user,
        password=password,
    )


def get_database_schema():
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT TABLE_NAME, COLUMN_NAME
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = DATABASE()
            ORDER BY TABLE_NAME, ORDINAL_POSITION
            """
        )

        schema = {}
        for table_name, column_name in cursor.fetchall():
            schema.setdefault(table_name, []).append(column_name)

        return schema
    finally:
        connection.close()


def get_database_table_metadata():
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, IS_NULLABLE,
                   COLUMN_DEFAULT, EXTRA, COLUMN_KEY
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = DATABASE()
              AND TABLE_NAME IN (
                  SELECT TABLE_NAME
                  FROM INFORMATION_SCHEMA.TABLES
                  WHERE TABLE_SCHEMA = DATABASE()
                    AND TABLE_TYPE = 'BASE TABLE'
              )
            ORDER BY TABLE_NAME, ORDINAL_POSITION
            """
        )

        tables = {}
        for (
            table,
            column,
            data_type,
            nullable,
            default,
            extra,
            key,
        ) in cursor.fetchall():
            tables.setdefault(table, []).append({
                "name": column,
                "data_type": data_type.lower(),
                "nullable": nullable == "YES",
                "default": default,
                "extra": extra.lower(),
                "key": key,
            })

        return tables
    finally:
        connection.close()


def get_database_foreign_keys():
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            SELECT TABLE_NAME, COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
            FROM INFORMATION_SCHEMA.KEY_COLUMN_USAGE
            WHERE TABLE_SCHEMA = DATABASE()
              AND REFERENCED_TABLE_NAME IS NOT NULL
            ORDER BY TABLE_NAME, COLUMN_NAME
            """
        )
        return [
            {
                "from_table": row[0],
                "from_column": row[1],
                "to_table": row[2],
                "to_column": row[3],
            }
            for row in cursor.fetchall()
        ]
    finally:
        connection.close()


def fetch_table_rows(table, limit=100):
    table_sql = quote_identifier(table)
    if not 1 <= limit <= 500:
        raise ValueError("The row limit must be between 1 and 500.")

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(f"SELECT * FROM {table_sql} LIMIT %s", (limit,))
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description]
        return columns, rows
    finally:
        connection.close()


def update_table_row(table, key_values, changes):
    if not key_values:
        raise ValueError("A primary key is required to update a row.")
    if not changes:
        raise ValueError("Change at least one field before saving.")

    table_sql = quote_identifier(table)
    set_clause = ", ".join(
        f"{quote_identifier(column)} = %s"
        for column in changes
    )
    where_clause = " AND ".join(
        f"{quote_identifier(column)} = %s"
        for column in key_values
    )
    parameters = tuple(changes.values()) + tuple(key_values.values())

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"UPDATE {table_sql} SET {set_clause} WHERE {where_clause}",
            parameters,
        )
        affected = cursor.rowcount
        connection.commit()
        return affected
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def insert_table_row(table, values):
    if not values:
        raise ValueError("Provide at least one value to insert.")

    table_sql = quote_identifier(table)
    columns_sql = ", ".join(quote_identifier(column) for column in values)
    placeholders = ", ".join("%s" for _ in values)

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"INSERT INTO {table_sql} ({columns_sql}) VALUES ({placeholders})",
            tuple(values.values()),
        )
        connection.commit()
        return cursor.rowcount
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def delete_table_row(table, key_values):
    if not key_values:
        raise ValueError("A primary key is required to delete a row.")

    table_sql = quote_identifier(table)
    where_clause = " AND ".join(
        f"{quote_identifier(column)} = %s"
        for column in key_values
    )

    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"DELETE FROM {table_sql} WHERE {where_clause}",
            tuple(key_values.values()),
        )
        affected = cursor.rowcount
        connection.commit()
        return affected
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def _delete_generated_rows(table, conditions):
    table_sql = quote_identifier(table)
    where_clause, parameters = build_write_where_clause(conditions, "%s")
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"DELETE FROM {table_sql} WHERE {where_clause}",
            parameters,
        )
        affected = cursor.rowcount
        connection.commit()
        return affected
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def preview_generated_write(query, schema):
    operation = _parse_generated_write(query, schema)
    if operation["operation"] == "INSERT":
        return operation, 1
    if operation["operation"] in {
        "CREATE_TABLE", "DROP_TABLE", "ADD_COLUMN",
        "DROP_COLUMN", "RENAME_COLUMN",
    }:
        return operation, None

    table_sql = quote_identifier(operation["table"])
    conditions = operation["conditions"]
    where_clause, parameters = build_write_where_clause(conditions, "%s")
    connection = get_connection()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"SELECT COUNT(*) FROM {table_sql} WHERE {where_clause}",
            parameters,
        )
        return operation, cursor.fetchone()[0]
    finally:
        connection.close()


def execute_generated_write(operation):
    if operation["operation"] == "INSERT":
        return insert_table_row(operation["table"], operation["values"])
    if operation["operation"] in {
        "CREATE_TABLE", "DROP_TABLE", "ADD_COLUMN",
        "DROP_COLUMN", "RENAME_COLUMN",
    }:
        connection = get_connection()
        try:
            cursor = connection.cursor()
            cursor.execute(operation["sql"])
            affected = cursor.rowcount
            connection.commit()
            return affected
        except Error:
            connection.rollback()
            raise
        finally:
            connection.close()
    if operation["operation"] == "DELETE":
        return _delete_generated_rows(
            operation["table"],
            operation["conditions"],
        )
    conditions = {
        column: value
        for column, _, value in operation["conditions"].values()
    }
    return update_table_row(
        operation["table"],
        conditions,
        operation["changes"],
    )


def validate_select_sql(query):
    """Validate a read-only SELECT query in MySQL using EXPLAIN."""
    if not is_read_only_select(query):
        raise ValueError("Only one read-only SELECT query can be executed.")
    connection = get_connection(read_only=True)
    try:
        connection.start_transaction(readonly=True)
        cursor = connection.cursor()
        cursor.execute(f"EXPLAIN {query.strip().rstrip(';')}")
        cursor.fetchall()
        connection.rollback()
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def execute_query(query):
    if not is_read_only_select(query):
        raise ValueError("Only one read-only SELECT query can be executed.")

    connection = get_connection(read_only=True)

    try:
        connection.start_transaction(readonly=True)
        cursor = connection.cursor()
        cursor.execute(query)
        rows = cursor.fetchall()
        columns = [
            description[0]
            for description in cursor.description
        ] if cursor.description else []
        connection.rollback()
        return columns, rows
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def execute_query_limited(query, max_rows=500):
    if not is_read_only_select(query):
        raise ValueError("Only one read-only SELECT query can be executed.")
    if not isinstance(max_rows, int) or isinstance(max_rows, bool) or not 1 <= max_rows <= 500:
        raise ValueError("The result row limit must be an integer between 1 and 500.")

    connection = get_connection(read_only=True)
    try:
        connection.start_transaction(readonly=True)
        cursor = connection.cursor()
        cursor.execute(query)
        rows = cursor.fetchmany(max_rows + 1)
        columns = [
            description[0]
            for description in cursor.description
        ] if cursor.description else []
        truncated = len(rows) > max_rows
        connection.rollback()
        return columns, rows[:max_rows], truncated
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()


def setup_demo_products():
    connection = get_connection()

    try:
        cursor = connection.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                product_id INT PRIMARY KEY,
                product_name VARCHAR(100) NOT NULL,
                sales DECIMAL(12, 2) NOT NULL
            )
            """
        )
        cursor.execute("SELECT COUNT(*) FROM products")
        is_empty = cursor.fetchone()[0] == 0

        if is_empty:
            cursor.executemany(
                """
                INSERT INTO products (product_id, product_name, sales)
                VALUES (%s, %s, %s)
                """,
                [
                    (1, "Laptop", 12000.00),
                    (2, "Phone", 9800.00),
                    (3, "Headphones", 6400.00),
                    (4, "Monitor", 5900.00),
                    (5, "Keyboard", 4200.00),
                    (6, "Laptop", 3500.00),
                    (7, "Phone", 2100.00),
                    (8, "Mouse", 1800.00),
                ],
            )

        connection.commit()
        print("MySQL products demo table is ready.")
    except Error:
        connection.rollback()
        raise
    finally:
        connection.close()
