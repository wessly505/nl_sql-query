from dataclasses import dataclass, field
import re

from database.sql_safety import quote_identifier


@dataclass
class SchemaContext:
    """Relevant schema subset, relationships, and follow-up table context."""

    full_schema: dict
    relevant_schema: dict
    relevant_tables: list = field(default_factory=list)
    foreign_keys: list = field(default_factory=list)
    rich_schema: str = ""
    active_history_table: str | None = None


def _table_aliases(table):
    norm = table.lower().replace("_", " ")
    aliases = {table.lower(), norm}
    if norm.endswith("ies"):
        aliases.add(norm[:-3] + "y")
    elif norm.endswith("s"):
        aliases.add(norm[:-1])
    return aliases


def _extract_tables_from_sql(sql, schema):
    if not sql:
        return []
    found = []
    for table in schema:
        pattern = re.escape(table)
        if re.search(rf"(?<!\w)(?:`{pattern}`|{pattern})(?!\w)", sql, re.IGNORECASE):
            found.append(table)
    return found


class DatabaseSchemaAgent:
    """Dynamically inspects active DB schema, selects relevant tables/FKs, and never invents identifiers."""

    name = "DatabaseSchemaAgent"

    def run(
        self,
        question,
        adapter=None,
        schema=None,
        rich_schema=None,
        foreign_keys=None,
        history=None,
        memory_context=None,
    ):
        if adapter is not None:
            full_schema = schema if schema is not None else adapter.get_schema()
            fks = foreign_keys if foreign_keys is not None else adapter.get_foreign_keys()
            rich_ddl = rich_schema if rich_schema is not None else adapter.format_rich_schema()
        else:
            full_schema = schema or {}
            fks = foreign_keys or []
            rich_ddl = rich_schema or self._format_basic_ddl(full_schema, fks)

        lowered = (question or "").lower()
        matched_tables = []

        # Match explicit table names or singular/plural aliases
        for table in full_schema:
            for alias in _table_aliases(table):
                if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", lowered):
                    if table not in matched_tables:
                        matched_tables.append(table)

        # Match tables via mentioned columns
        for table, cols in full_schema.items():
            if table in matched_tables:
                continue
            for col in cols:
                col_variants = {col.lower(), col.lower().replace("_", " ")}
                if any(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", lowered) for v in col_variants):
                    matched_tables.append(table)
                    break

        # Carry over active table from previous SQL turn for follow-ups
        active_history_table = None
        if history:
            last_sql = history[-1].get("sql", "")
            prev_tables = _extract_tables_from_sql(last_sql, full_schema)
            if prev_tables:
                active_history_table = prev_tables[0]
                for pt in prev_tables:
                    if pt not in matched_tables:
                        matched_tables.append(pt)

        # Incorporate relevant tables referenced in long-term retrieved memory turns
        if memory_context is not None:
            for lt_turn in getattr(memory_context, "long_term_turns", []) or []:
                for lt_tbl in _extract_tables_from_sql(lt_turn.get("sql", ""), full_schema):
                    if lt_tbl not in matched_tables:
                        matched_tables.append(lt_tbl)

        # Expand 1-hop via foreign keys when tables are matched
        expanded_tables = list(matched_tables)
        relevant_fks = []
        for fk in fks:
            ft, tt = fk.get("from_table"), fk.get("to_table")
            if ft in matched_tables or tt in matched_tables:
                relevant_fks.append(fk)
                if ft in full_schema and ft not in expanded_tables:
                    expanded_tables.append(ft)
                if tt in full_schema and tt not in expanded_tables:
                    expanded_tables.append(tt)

        # For DDL (e.g. CREATE TABLE) or when no specific table matched, keep full schema context
        is_ddl = bool(re.search(r"\b(?:create|drop|alter|rename)\b.*\btable\b", lowered))
        if not expanded_tables or is_ddl:
            relevant_tables = list(full_schema.keys())
            relevant_schema = dict(full_schema)
        else:
            relevant_tables = expanded_tables
            relevant_schema = {t: full_schema[t] for t in relevant_tables if t in full_schema}

        filtered_rich_ddl = self._filter_rich_ddl(rich_ddl, relevant_tables) if rich_ddl else ""
        if not filtered_rich_ddl:
            filtered_rich_ddl = self._format_basic_ddl(relevant_schema, relevant_fks)

        return SchemaContext(
            full_schema=full_schema,
            relevant_schema=relevant_schema,
            relevant_tables=relevant_tables,
            foreign_keys=relevant_fks,
            rich_schema=filtered_rich_ddl,
            active_history_table=active_history_table,
        )

    def _format_basic_ddl(self, schema, foreign_keys):
        lines = []
        for table, cols in schema.items():
            col_lines = [f"  {quote_identifier(col)}" for col in cols]
            for fk in foreign_keys:
                if fk.get("from_table") == table:
                    col_lines.append(
                        f"  FOREIGN KEY ({quote_identifier(fk['from_column'])}) "
                        f"REFERENCES {quote_identifier(fk['to_table'])}({quote_identifier(fk['to_column'])})"
                    )
            lines.append(f"CREATE TABLE {quote_identifier(table)} (\n" + ",\n".join(col_lines) + "\n);")
        return "\n\n".join(lines)

    def _filter_rich_ddl(self, rich_ddl, relevant_tables):
        if not rich_ddl:
            return ""
        blocks = [b.strip() for b in rich_ddl.split("\n\n") if b.strip()]
        kept = []
        lower_targets = {t.lower() for t in relevant_tables}
        for block in blocks:
            m = re.match(r"CREATE\s+TABLE\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", block, re.IGNORECASE)
            if m and m.group(1).lower() in lower_targets:
                kept.append(block)
        return "\n\n".join(kept) if kept else rich_ddl
