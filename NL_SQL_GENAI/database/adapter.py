from database import db as sqlite_db
from database import mysql_db
from database.sql_safety import quote_identifier


class DatabaseAdapter:
    """Unified interface for SQLite and MySQL database introspection and execution."""

    def __init__(self, backend="sqlite", sqlite_path=None):
        if backend not in {"sqlite", "mysql"}:
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend = backend
        self.dialect = "SQLite" if backend == "sqlite" else "MySQL"
        self.sqlite_path = sqlite_path

    def get_schema(self):
        if self.backend == "sqlite":
            return sqlite_db.get_database_schema(self.sqlite_path)
        return mysql_db.get_database_schema()

    def get_table_metadata(self):
        if self.backend == "sqlite":
            return sqlite_db.get_database_table_metadata(self.sqlite_path)
        return mysql_db.get_database_table_metadata()

    def get_foreign_keys(self):
        if self.backend == "sqlite":
            return sqlite_db.get_database_foreign_keys(self.sqlite_path)
        return mysql_db.get_database_foreign_keys()

    def get_sample_values(self, max_values=4):
        """Fetch distinct sample values for text-like columns to ground GenAI prompts."""
        metadata = self.get_table_metadata()
        samples = {}
        for table, columns in metadata.items():
            table_samples = {}
            for col in columns:
                dtype = col["data_type"]
                if any(t in dtype for t in ("text", "char", "varchar", "enum")):
                    col_sql = quote_identifier(col["name"])
                    table_sql = quote_identifier(table)
                    try:
                        _, rows = self.execute_query(
                            f"SELECT DISTINCT {col_sql} FROM {table_sql} "
                            f"WHERE {col_sql} IS NOT NULL LIMIT {int(max_values)}"
                        )
                        values = [row[0] for row in rows if row[0] is not None]
                        if values:
                            table_samples[col["name"]] = values
                    except Exception:
                        continue
            if table_samples:
                samples[table] = table_samples
        return samples

    def format_rich_schema(self):
        """Format full DDL, keys, relationships, and sample values for GenAI prompts."""
        metadata = self.get_table_metadata()
        fks = self.get_foreign_keys()
        samples = self.get_sample_values()

        lines = []
        for table, columns in metadata.items():
            col_defs = []
            for col in columns:
                parts = [f"  `{col['name']}` {col['data_type'].upper()}"]
                if col["key"] == "PRI":
                    parts.append("PRIMARY KEY")
                if not col["nullable"]:
                    parts.append("NOT NULL")
                sample_vals = samples.get(table, {}).get(col["name"])
                if sample_vals:
                    preview = ", ".join(repr(str(v)) for v in sample_vals)
                    parts.append(f"-- examples: {preview}")
                col_defs.append(" ".join(parts))

            for fk in fks:
                if fk["from_table"] == table:
                    col_defs.append(
                        f"  FOREIGN KEY (`{fk['from_column']}`) "
                        f"REFERENCES `{fk['to_table']}`(`{fk['to_column']}`)"
                    )

            lines.append(f"CREATE TABLE `{table}` (\n" + ",\n".join(col_defs) + "\n);")

        return "\n\n".join(lines)

    def execute_query(self, query):
        if self.backend == "sqlite":
            return sqlite_db.execute_query(query, db_path=self.sqlite_path)
        return mysql_db.execute_query(query)

    def execute_query_limited(self, query, max_rows=500):
        if self.backend == "sqlite":
            return sqlite_db.execute_query_limited(
                query,
                max_rows=max_rows,
                db_path=self.sqlite_path,
            )
        return mysql_db.execute_query_limited(query, max_rows=max_rows)

    def validate_select_sql(self, query):
        if self.backend == "sqlite":
            sqlite_db.validate_select_sql(query, db_path=self.sqlite_path)
        else:
            mysql_db.validate_select_sql(query)

    def fetch_table_rows(self, table, limit=100):
        if self.backend == "sqlite":
            return sqlite_db.fetch_table_rows(table, limit=limit, db_path=self.sqlite_path)
        return mysql_db.fetch_table_rows(table, limit=limit)

    def update_table_row(self, table, key_values, changes):
        if self.backend == "sqlite":
            return sqlite_db.update_table_row(table, key_values, changes, db_path=self.sqlite_path)
        return mysql_db.update_table_row(table, key_values, changes)

    def insert_table_row(self, table, values):
        if self.backend == "sqlite":
            return sqlite_db.insert_table_row(table, values, db_path=self.sqlite_path)
        return mysql_db.insert_table_row(table, values)

    def delete_table_row(self, table, key_values):
        if self.backend == "sqlite":
            return sqlite_db.delete_table_row(table, key_values, db_path=self.sqlite_path)
        return mysql_db.delete_table_row(table, key_values)

    def preview_generated_write(self, query, schema):
        if self.backend == "sqlite":
            return sqlite_db.preview_generated_write(query, schema, db_path=self.sqlite_path)
        return mysql_db.preview_generated_write(query, schema)

    def execute_generated_write(self, operation):
        if self.backend == "sqlite":
            return sqlite_db.execute_generated_write(operation, db_path=self.sqlite_path)
        return mysql_db.execute_generated_write(operation)
