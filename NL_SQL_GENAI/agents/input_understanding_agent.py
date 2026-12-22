from dataclasses import dataclass, field
import json
import re

from model.llm_engine import _call_chat_llm, detect_llm_config


@dataclass
class InputUnderstandingResult:
    """Structured representation of a user's natural-language database request."""

    original_question: str
    normalized_question: str
    intent: str = "text_to_sql"
    operation: str = "UNKNOWN"  # SELECT | INSERT | UPDATE | DELETE | CREATE_TABLE | ALTER_TABLE | DROP_TABLE | GENERAL | EXPLAIN | UNKNOWN
    tables: list = field(default_factory=list)
    columns: list = field(default_factory=list)
    assignments: dict = field(default_factory=dict)
    conditions: list = field(default_factory=list)
    joins: list = field(default_factory=list)
    group_by: list = field(default_factory=list)
    order_by: list = field(default_factory=list)
    aggregations: list = field(default_factory=list)
    limit: int | None = None
    is_ambiguous: bool = False
    ambiguities: list = field(default_factory=list)
    missing_information: list = field(default_factory=list)
    clarification_question: str = ""
    structured_instruction: str = ""
    used_llm: bool = False
    provider: str = ""
    error: str = ""
    # New fields for enhanced understanding
    confidence: float = 0.0
    schema_references: dict = field(default_factory=dict)
    conversation_context_used: bool = False
    value_types: dict = field(default_factory=dict)
    raw_llm_response: str = ""
    status: str = "bypassed"
    configured_provider: str = ""

    @property
    def table(self):
        return self.tables[0] if self.tables else None

    def to_dict(self):
        return {
            "original_question": self.original_question,
            "table": self.tables[0] if self.tables else None,
            "normalized_question": self.normalized_question,
            "intent": self.intent,
            "operation": self.operation,
            "tables": list(self.tables),
            "columns": list(self.columns),
            "assignments": dict(self.assignments),
            "conditions": list(self.conditions),
            "joins": list(self.joins),
            "group_by": list(self.group_by),
            "order_by": list(self.order_by),
            "aggregations": list(self.aggregations),
            "limit": self.limit,
            "is_ambiguous": self.is_ambiguous,
            "ambiguities": list(self.ambiguities),
            "missing_information": list(self.missing_information),
            "clarification_question": self.clarification_question,
            "structured_instruction": self.structured_instruction,
            "used_llm": self.used_llm,
            "provider": self.provider,
            "error": self.error,
            "confidence": self.confidence,
            "schema_references": dict(self.schema_references),
            "conversation_context_used": self.conversation_context_used,
            "value_types": dict(self.value_types),
            "raw_llm_response": self.raw_llm_response,
            "status": self.status,
            "configured_provider": self.configured_provider,
        }


def _extract_json_object(raw_text):
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Input understanding LLM did not return a valid JSON object.")


def _resolve_table_name(name, full_schema):
    if not name or not full_schema:
        return None
    low = str(name).strip().strip("`").lower()
    for tbl in full_schema:
        if tbl.lower() == low:
            return tbl
    return None


def _resolve_column_name(name, tables, full_schema):
    if not name or not full_schema:
        return None
    raw = str(name).strip().strip("`")
    if "." in raw:
        raw = raw.split(".")[-1]
    low = raw.lower()
    search_tables = tables if tables else list(full_schema.keys())
    for tbl in search_tables:
        for col in full_schema.get(tbl, []):
            if col.lower() == low:
                return col
    for tbl, cols in full_schema.items():
        for col in cols:
            if col.lower() == low:
                return col
    return None


def _build_structured_instruction(res):
    parts = [f"OPERATION={res.operation}"]
    if res.tables:
        parts.append(f"TABLES={', '.join(res.tables)}")
    if res.columns:
        parts.append(f"COLUMNS={', '.join(res.columns)}")
    if res.assignments:
        assign_str = ", ".join(f"{k}={repr(v)}" for k, v in res.assignments.items())
        parts.append(f"SET=({assign_str})")
    if res.conditions:
        cond_str = " AND ".join(
            f"{c.get('column')} {c.get('operator', '=')} {repr(c.get('value'))}"
            for c in res.conditions
            if isinstance(c, dict) and c.get("column")
        )
        if cond_str:
            parts.append(f"WHERE=({cond_str})")
    if res.joins:
        parts.append(f"JOINS=({'; '.join(str(j) for j in res.joins)})")
    if res.group_by:
        parts.append(f"GROUP_BY=({', '.join(res.group_by)})")
    if res.order_by:
        parts.append(f"ORDER_BY=({', '.join(res.order_by)})")
    if res.aggregations:
        parts.append(f"AGG=({', '.join(res.aggregations)})")
    if res.limit is not None:
        parts.append(f"LIMIT={res.limit}")
    return " | ".join(parts)


class AIInputUnderstandingAgent:
    """Lightweight LLM-powered preprocessor that normalizes user input into schema-verified structure."""

    name = "AIInputUnderstandingAgent"

    def run(
        self,
        question,
        schema_ctx,
        history=None,
        dialect="MySQL",
        llm_config=None,
        table_metadata=None,
        enable_llm=True,
    ):
        original = (question or "").strip()
        full_schema = dict(getattr(schema_ctx, "full_schema", None) or {})
        rich_schema = getattr(schema_ctx, "rich_schema", "") or ""
        history = history or []

        resolved_llm = llm_config if llm_config is not None else detect_llm_config()
        if not enable_llm:
            return self._deterministic_passthrough(
                original,
                full_schema,
                status="bypassed",
                table_metadata=table_metadata,
            )
        if not resolved_llm or not resolved_llm.get("provider"):
            return self._deterministic_passthrough(
                original,
                full_schema,
                status="unavailable",
                table_metadata=table_metadata,
                error=(
                    "No AI input understanding provider is configured. Configure Gemini "
                    "(GEMINI_API_KEY), OpenAI-compatible (OPENAI_API_KEY and "
                    "OPENAI_BASE_URL/OPENAI_MODEL), Groq (GROQ_API_KEY and "
                    "GROQ_MODEL), or Ollama (OLLAMA_MODEL or an installed local model)."
                ),
            )

        history_lines = []
        for turn in history[-4:]:
            q = turn.get("question", "")
            s = turn.get("sql", "")
            if q:
                history_lines.append(f"- User: {q}" + (f" | SQL: {s}" if s else ""))
        history_block = "\n".join(history_lines) if history_lines else "(none)"

        schema_desc = rich_schema or "\n".join(
            f"- {tbl}({', '.join(cols)})" for tbl, cols in full_schema.items()
        )

        system_prompt = (
            f"You are an AI Input Understanding preprocessor for a {dialect} Text-to-SQL system.\n"
            "Your job is to understand the user's request (fixing spelling, grammar, informal phrasing, "
            "and resolving follow-ups from conversation history) and convert it into a strict JSON object.\n"
            "RULES:\n"
            "1. Use ONLY table and column names present in the provided database schema. Never invent tables or columns.\n"
            "2. For UPDATE, INSERT, and DELETE, carefully separate assignment values (`assignments`) from filter criteria (`conditions`).\n"
            "   Example: 'change the department to aids whose id=6' -> assignments: {\"department\": \"aids\"}, conditions: [{\"column\": \"id\", \"operator\": \"=\", \"value\": 6}].\n"
            "   Never swap assignment values with WHERE condition values.\n"
            "3. If essential information (such as which table/column to update, or missing filter for DELETE/UPDATE) is ambiguous or missing, "
            "set `is_ambiguous` to true and provide a concise `clarification_question` instead of guessing.\n"
            "4. Produce `normalized_question` as a clear, grammatical, schema-accurate English instruction suitable for a SQL generator.\n"
            "5. Return ONLY valid JSON with keys:\n"
            "{\n"
            '  "normalized_question": string,\n'
            '  "intent": "text_to_sql" | "follow_up" | "sql_explanation" | "general_question" | "ambiguous" | "unsupported",\n'
            '  "operation": "SELECT" | "INSERT" | "UPDATE" | "DELETE" | "CREATE_TABLE" | "ALTER_TABLE" | "DROP_TABLE" | "GENERAL" | "EXPLAIN" | "UNKNOWN",\n'
            '  "tables": [string],\n'
            '  "columns": [string],\n'
            '  "assignments": {column: value},\n'
            '  "conditions": [{"column": string, "operator": string, "value": any}],\n'
            '  "joins": [string],\n'
            '  "group_by": [string],\n'
            '  "order_by": [string],\n'
            '  "aggregations": [string],\n'
            '  "limit": integer or null,\n'
            '  "is_ambiguous": boolean,\n'
            '  "ambiguities": [string],\n'
            '  "missing_information": [string],\n'
            '  "clarification_question": string,\n'
            '  "confidence": number (0.0 to 1.0),\n'
            '  "schema_references": { "tables": [{"raw": string, "verified": string|null, "matched": boolean}], '
                                    '"columns": [{"raw": string, "verified": string|null, "table": string|null, "matched": boolean}], '
                                    '"assignments": [{"raw": string, "verified": string|null, "matched": boolean}], '
                                    '"conditions": [{"raw": string, "verified": string|null, "matched": boolean}] },\n'
            '  "value_types": {column: "string"|"number"|"date"|"boolean"},\n'
            '  "conversation_context_used": boolean\n'
            "}"
        )

        user_prompt = (
            f"Database Schema ({dialect}):\n{schema_desc}\n\n"
            f"Recent Conversation History:\n{history_block}\n\n"
            f"User Input: {original}"
        )

        try:
            raw_reply = _call_chat_llm(system_prompt, user_prompt, resolved_llm)
            parsed = _extract_json_object(raw_reply)
        except Exception as exc:
            fallback = self._deterministic_passthrough(
                original,
                full_schema,
                status="unavailable",
                table_metadata=table_metadata,
                configured_provider=self._format_provider(resolved_llm),
            )
            fallback.error = str(exc)
            return fallback

        return self._verify_and_build_result(
            original=original,
            parsed=parsed,
            full_schema=full_schema,
            table_metadata=table_metadata,
            provider=f"{resolved_llm.get('provider')}:{resolved_llm.get('model', '')}".rstrip(":"),
            raw_llm_response=raw_reply,
            history=history,
        )

    @staticmethod
    def _format_provider(llm_config):
        provider = str(llm_config.get("provider") or "").strip()
        model = str(llm_config.get("model") or "").strip()
        return f"{provider}:{model}".rstrip(":")

    def _verify_and_build_result(self, original, parsed, full_schema, table_metadata=None, provider="", raw_llm_response="", history=None):
        # Track schema references for detailed grounding info
        schema_references = {
            "tables": [],
            "columns": [],
            "assignments": [],
            "conditions": [],
        }

        verified_tables = []
        for raw_t in parsed.get("tables") or []:
            matched_t = _resolve_table_name(raw_t, full_schema)
            schema_references["tables"].append({
                "raw": raw_t,
                "verified": matched_t,
                "matched": matched_t is not None,
            })
            if matched_t and matched_t not in verified_tables:
                verified_tables.append(matched_t)

        verified_cols = []
        for raw_c in parsed.get("columns") or []:
            matched_c = _resolve_column_name(raw_c, verified_tables, full_schema)
            schema_references["columns"].append({
                "raw": raw_c,
                "verified": matched_c,
                "table": next((t for t in verified_tables if matched_c in full_schema.get(t, [])), None),
                "matched": matched_c is not None,
            })
            if matched_c and matched_c not in verified_cols:
                verified_cols.append(matched_c)

        verified_assignments = {}
        raw_assign = parsed.get("assignments") or {}
        if isinstance(raw_assign, dict):
            for k, v in raw_assign.items():
                matched_c = _resolve_column_name(k, verified_tables, full_schema)
                schema_references["assignments"].append({
                    "raw": k,
                    "verified": matched_c,
                    "matched": matched_c is not None,
                })
                if matched_c:
                    verified_assignments[matched_c] = v

        verified_conditions = []
        for cond in parsed.get("conditions") or []:
            if not isinstance(cond, dict):
                continue
            raw_col = cond.get("column")
            matched_c = _resolve_column_name(raw_col, verified_tables, full_schema)
            schema_references["conditions"].append({
                "raw": raw_col,
                "verified": matched_c,
                "matched": matched_c is not None,
            })
            if matched_c:
                verified_conditions.append({
                    "column": matched_c,
                    "operator": str(cond.get("operator") or "=").strip().upper(),
                    "value": cond.get("value"),
                })

        verified_group_by = []
        for g in parsed.get("group_by") or []:
            matched_c = _resolve_column_name(g, verified_tables, full_schema)
            if matched_c and matched_c not in verified_group_by:
                verified_group_by.append(matched_c)

        verified_order_by = []
        for o in parsed.get("order_by") or []:
            o_str = str(o).strip()
            parts = o_str.split()
            if parts:
                matched_c = _resolve_column_name(parts[0], verified_tables, full_schema)
                if matched_c:
                    direction = f" {parts[1].upper()}" if len(parts) > 1 and parts[1].upper() in {"ASC", "DESC"} else ""
                    verified_order_by.append(f"{matched_c}{direction}")
                else:
                    verified_order_by.append(o_str)

        # Data-type sanity check when table_metadata is available
        ambiguities = [str(a) for a in (parsed.get("ambiguities") or []) if str(a).strip()]
        missing_info = [str(m) for m in (parsed.get("missing_information") or []) if str(m).strip()]
        if table_metadata and verified_tables and verified_assignments:
            primary_meta = {
                r["name"].lower(): str(r.get("data_type", "")).lower()
                for t in verified_tables
                for r in (table_metadata.get(t) or [])
            }
            for col, val in verified_assignments.items():
                dtype = primary_meta.get(col.lower(), "")
                if any(nt in dtype for nt in ("int", "real", "float", "double", "decimal", "numeric")):
                    if isinstance(val, str):
                        try:
                            float(val)
                        except ValueError:
                            ambiguities.append(
                                f"Value '{val}' for numeric column `{col}` ({dtype}) does not appear numeric."
                            )

        limit_val = parsed.get("limit")
        if limit_val is not None:
            try:
                limit_val = int(limit_val)
            except (TypeError, ValueError):
                limit_val = None

        normalized_q = (parsed.get("normalized_question") or original).strip()
        operation = str(parsed.get("operation") or "UNKNOWN").strip().upper()
        intent = str(parsed.get("intent") or "text_to_sql").strip().lower()
        is_ambiguous = bool(parsed.get("is_ambiguous"))
        clarification_q = (parsed.get("clarification_question") or "").strip()

        # UPDATE/DELETE require a verified, unique row selector. A name or
        # other non-key condition is not safe enough to target a single row.
        unique_columns = set()
        if table_metadata:
            for table in verified_tables:
                for column in table_metadata.get(table) or []:
                    if str(column.get("key") or "").upper() in {"PRI", "UNI"}:
                        unique_columns.add(str(column.get("name") or "").lower())
        elif verified_tables:
            # Preserve a conservative fallback when metadata is unavailable.
            for table in verified_tables:
                unique_columns.update(
                    col.lower()
                    for col in full_schema.get(table, [])
                    if col.lower() == "id" or col.lower().endswith("_id")
                )

        if operation in {"UPDATE", "DELETE"}:
            has_unique_condition = any(
                cond.get("operator") == "="
                and str(cond.get("column") or "").lower() in unique_columns
                and cond.get("value") is not None
                for cond in verified_conditions
            )
            if not has_unique_condition:
                is_ambiguous = True
                missing_info.append(
                    "A unique identifier condition is required for UPDATE/DELETE."
                )
                clarification_q = (
                    clarification_q
                    or "Please provide a unique identifier (such as the primary key) "
                    "to target the exact row."
                )
                ambiguities.append(
                    "UPDATE/DELETE target is not identified by a verified unique key."
                )

        # Calculate confidence score
        confidence = self._calculate_confidence(
            parsed=parsed,
            verified_tables=verified_tables,
            verified_cols=verified_cols,
            verified_assignments=verified_assignments,
            verified_conditions=verified_conditions,
            schema_references=schema_references,
            is_ambiguous=is_ambiguous,
            ambiguities=ambiguities,
        )

        # Determine if conversation context was used
        conversation_context_used = self._detect_context_usage(original, parsed, history or [])

        # Build value_types mapping
        value_types = self._infer_value_types(
            verified_assignments=verified_assignments,
            verified_conditions=verified_conditions,
            table_metadata=table_metadata,
            verified_tables=verified_tables,
        )

        res = InputUnderstandingResult(
            original_question=original,
            normalized_question=normalized_q,
            intent=intent,
            operation=operation,
            tables=verified_tables,
            columns=verified_cols,
            assignments=verified_assignments,
            conditions=verified_conditions,
            joins=[str(j) for j in (parsed.get("joins") or []) if str(j).strip()],
            group_by=verified_group_by,
            order_by=verified_order_by,
            aggregations=[str(a) for a in (parsed.get("aggregations") or []) if str(a).strip()],
            limit=limit_val,
            is_ambiguous=is_ambiguous,
            ambiguities=ambiguities,
            missing_information=missing_info,
            clarification_question=clarification_q,
            used_llm=True,
            provider=provider,
            confidence=confidence,
            schema_references=schema_references,
            conversation_context_used=conversation_context_used,
            value_types=value_types,
            raw_llm_response=raw_llm_response,
            status="success" if normalized_q != original else "unchanged",
            configured_provider=provider,
        )
        res.structured_instruction = _build_structured_instruction(res)
        return res

    def _calculate_confidence(self, parsed, verified_tables, verified_cols, verified_assignments, verified_conditions, schema_references, is_ambiguous, ambiguities):
        """Calculate confidence score based on various factors."""
        if is_ambiguous:
            return 0.3

        # Base confidence
        confidence = 0.7

        # Table verification rate
        table_refs = schema_references.get("tables", [])
        if table_refs:
            table_match_rate = sum(1 for t in table_refs if t.get("matched")) / len(table_refs)
            confidence += table_match_rate * 0.1

        # Column verification rate
        col_refs = schema_references.get("columns", [])
        if col_refs:
            col_match_rate = sum(1 for c in col_refs if c.get("matched")) / len(col_refs)
            confidence += col_match_rate * 0.1

        # Assignment verification rate
        assign_refs = schema_references.get("assignments", [])
        if assign_refs:
            assign_match_rate = sum(1 for a in assign_refs if a.get("matched")) / len(assign_refs)
            confidence += assign_match_rate * 0.05

        # Condition verification rate
        cond_refs = schema_references.get("conditions", [])
        if cond_refs:
            cond_match_rate = sum(1 for c in cond_refs if c.get("matched")) / len(cond_refs)
            confidence += cond_match_rate * 0.05

        # Penalize ambiguities
        confidence -= len(ambiguities) * 0.05

        # Use LLM-provided confidence if available
        llm_confidence = parsed.get("confidence")
        if isinstance(llm_confidence, (int, float)):
            confidence = (confidence + llm_confidence) / 2

        return max(0.0, min(1.0, confidence))

    def _detect_context_usage(self, original, parsed, history):
        """Detect if conversation history influenced the understanding."""
        if not history:
            return False

        if parsed.get("intent") == "follow_up":
            return True

        # Check if normalized question references previous context
        normalized = (parsed.get("normalized_question") or "").lower()
        original_lower = original.lower()

        # Check for pronouns or references that suggest context usage
        context_indicators = ["those", "them", "these", "it", "that table", "previous", "last", "above", "same"]
        if any(indicator in original_lower for indicator in context_indicators):
            return True

        # Check if the parsed result has tables/columns not explicitly in original question
        original_words = set(re.findall(r'\b\w+\b', original_lower))
        parsed_tables = [t.lower() for t in parsed.get("tables", [])]
        for table in parsed_tables:
            if table not in original_words and table.replace("_", " ") not in original_lower:
                return True

        return False

    def _infer_value_types(self, verified_assignments, verified_conditions, table_metadata, verified_tables):
        """Infer value types for assignments and conditions."""
        value_types = {}

        # Build metadata lookup
        meta_lookup = {}
        if table_metadata:
            for t in verified_tables:
                for r in (table_metadata.get(t) or []):
                    meta_lookup[r["name"].lower()] = str(r.get("data_type", "")).lower()

        # Check assignments
        for col, val in verified_assignments.items():
            dtype = meta_lookup.get(col.lower(), "")
            value_types[col] = self._classify_value_type(val, dtype)

        # Check conditions
        for cond in verified_conditions:
            col = cond.get("column")
            val = cond.get("value")
            if col and col not in value_types:
                dtype = meta_lookup.get(col.lower(), "")
                value_types[col] = self._classify_value_type(val, dtype)

        return value_types

    def _classify_value_type(self, value, dtype):
        """Classify a value into string, number, date, or boolean."""
        if value is None:
            return "null"

        # Check explicit dtype
        if dtype:
            if any(t in dtype for t in ("int", "real", "float", "double", "decimal", "numeric", "bit", "bool")):
                return "number"
            if any(t in dtype for t in ("date", "time", "timestamp")):
                return "date"

        # Infer from value
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, (int, float)):
            return "number"
        if isinstance(value, str):
            # Check for date-like strings
            if re.match(r'^\d{4}-\d{2}-\d{2}', value):
                return "date"
            if re.match(r'^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}', value):
                return "date"
            # Check for boolean-like strings
            if value.lower() in ("true", "false", "yes", "no", "y", "n"):
                return "boolean"
            # Check if numeric string
            try:
                float(value)
                return "number"
            except ValueError:
                return "string"
        return "string"

    def _deterministic_passthrough(
        self,
        original,
        full_schema,
        status="unavailable",
        error="",
        configured_provider="",
        table_metadata=None,
    ):
        lowered = original.lower()
        matched_tables = [
            tbl for tbl in full_schema
            if re.search(rf"(?<!\w){re.escape(tbl.lower())}(?!\w)", lowered)
        ]
        matched_cols = []
        search_tables = matched_tables or list(full_schema.keys())
        for tbl in search_tables:
            for col in full_schema.get(tbl, []):
                if re.search(rf"(?<!\w){re.escape(col.lower())}(?!\w)", lowered) and col not in matched_cols:
                    matched_cols.append(col)

        op = "SELECT"
        if re.match(r"^(?:update|change|set|modify|edit)\b", lowered):
            op = "UPDATE"
        elif re.match(r"^(?:insert|add)\b", lowered):
            op = "INSERT"
        elif re.match(r"^(?:delete|remove)\b", lowered):
            op = "DELETE"
        elif re.match(r"^(?:create|alter|drop)\b", lowered):
            op = "CREATE_TABLE" if re.match(r"^create\b", lowered) else (
                "ALTER_TABLE" if re.match(r"^alter\b", lowered) else "DROP_TABLE"
            )

        assignments = {}
        conditions = []
        if op == "UPDATE":
            parsed_update = self._parse_deterministic_update(
                original,
                full_schema,
            )
            matched_tables = parsed_update["tables"]
            assignments = parsed_update["assignments"]
            conditions = parsed_update["conditions"]
        elif op == "DELETE":
            matched_tables = [
                tbl for tbl in full_schema
                if re.search(rf"(?<!\w){re.escape(tbl.lower())}(?!\w)", lowered)
            ]

        # Build schema references for offline mode
        schema_references = {
            "tables": [{"raw": t, "verified": t, "matched": True} for t in matched_tables],
            "columns": [{"raw": c, "verified": c, "table": next((t for t in matched_tables if c in full_schema.get(t, [])), None), "matched": True} for c in matched_cols],
            "assignments": [],
            "conditions": [],
        }

        # Infer basic value types from original question (simple heuristic)
        value_types = {}
        for col in matched_cols:
            value_types[col] = "string"  # Default, would need more context to determine

        res = InputUnderstandingResult(
            original_question=original,
            normalized_question=original,
            intent="text_to_sql",
            operation=op,
            tables=matched_tables,
            columns=matched_cols,
            assignments=assignments,
            conditions=conditions,
            used_llm=False,
            provider="offline_passthrough",
            confidence=0.5,  # Medium confidence for offline mode
            schema_references=schema_references,
            conversation_context_used=False,
            value_types=value_types,
            raw_llm_response="",
            status=status,
            error=error,
            configured_provider=configured_provider,
        )
        res.structured_instruction = _build_structured_instruction(res)
        return res

    @staticmethod
    def _parse_deterministic_update(original, full_schema):
        """Parse common explicit update forms using schema-confirmed identifiers."""
        lowered = original.lower()
        tables = [
            table for table in full_schema
            if re.search(rf"(?<!\w){re.escape(table.lower())}(?!\w)", lowered)
        ]
        if not tables and len(full_schema) == 1:
            tables = list(full_schema)

        assignments = {}
        conditions = []

        set_where = re.search(
            r"\bset\s+(.+?)\s+where\s+(.+)$",
            original,
            re.IGNORECASE | re.DOTALL,
        )
        if set_where:
            assignments = AIInputUnderstandingAgent._parse_assignments(
                set_where.group(1),
                tables,
                full_schema,
            )
            conditions = AIInputUnderstandingAgent._parse_conditions(
                set_where.group(2),
                tables,
                full_schema,
            )

        old_to_new = re.search(
            r"\bchange\s+(?:the\s+)?(?:column\s+)?"
            r"([A-Za-z_][A-Za-z0-9_]*)\s+of\s+(\S+)\s+into\s+(\S+)",
            original,
            re.IGNORECASE,
        )
        if old_to_new:
            column, old_value, new_value = old_to_new.groups()
            resolved = AIInputUnderstandingAgent._resolve_schema_column(
                column,
                tables,
                full_schema,
            )
            if resolved:
                assignments[resolved] = AIInputUnderstandingAgent._parse_value(new_value)
                conditions.append({
                    "column": resolved,
                    "operator": "=",
                    "value": AIInputUnderstandingAgent._parse_value(old_value),
                })

        possessive = re.search(
            r"\b(?:change|update|modify|edit)\s+(?:the\s+)?"
            r"([A-Za-z_][A-Za-z0-9_\s-]*)'s\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)\s+(?:to|=)\s+(.+?)(?:\s+(?:where|whose|with)\b.*)?$",
            original,
            re.IGNORECASE,
        )
        if possessive:
            name_value, assignment_column, new_value = possessive.groups()
            candidates = [
                table for table in full_schema
                if "name" in full_schema[table]
                and assignment_column.lower() in {c.lower() for c in full_schema[table]}
            ]
            if len(candidates) == 1:
                tables = candidates
            assignment_resolved = AIInputUnderstandingAgent._resolve_schema_column(
                assignment_column,
                tables,
                full_schema,
            )
            name_resolved = AIInputUnderstandingAgent._resolve_schema_column(
                "name",
                tables,
                full_schema,
            )
            if assignment_resolved:
                assignments[assignment_resolved] = AIInputUnderstandingAgent._parse_value(
                    new_value.strip()
                )
            if name_resolved:
                conditions.append({
                    "column": name_resolved,
                    "operator": "=",
                    "value": name_value.strip(),
                })

        return {
            "tables": tables,
            "assignments": assignments,
            "conditions": conditions,
        }

    @staticmethod
    def _parse_assignments(text, tables, full_schema):
        parsed = {}
        for item in text.split(","):
            match = re.match(
                r"\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s*=\s*(.+?)\s*$",
                item,
            )
            if not match:
                continue
            column = AIInputUnderstandingAgent._resolve_schema_column(
                match.group(1),
                tables,
                full_schema,
            )
            if column:
                parsed[column] = AIInputUnderstandingAgent._parse_value(match.group(2))
        return parsed

    @staticmethod
    def _parse_conditions(text, tables, full_schema):
        parsed = []
        for item in re.split(r"\s+and\s+", text, flags=re.IGNORECASE):
            match = re.match(
                r"\s*`?([A-Za-z_][A-Za-z0-9_]*)`?\s*(=|<=|>=|<>|!=|<|>)\s*(.+?)\s*$",
                item,
            )
            if not match:
                continue
            column = AIInputUnderstandingAgent._resolve_schema_column(
                match.group(1),
                tables,
                full_schema,
            )
            if column:
                parsed.append({
                    "column": column,
                    "operator": match.group(2),
                    "value": AIInputUnderstandingAgent._parse_value(match.group(3)),
                })
        return parsed

    @staticmethod
    def _resolve_schema_column(name, tables, full_schema):
        low = str(name).strip().strip("`").lower()
        for table in tables:
            for column in full_schema.get(table, []):
                if column.lower() == low:
                    return column
        if low == "id":
            candidates = [
                column
                for table in tables
                for column in full_schema.get(table, [])
                if column.lower().endswith("_id")
            ]
            if len(candidates) == 1:
                return candidates[0]
        return None

    @staticmethod
    def _parse_value(raw):
        value = str(raw).strip().rstrip(".,;")
        if len(value) >= 2 and value[0] == value[-1] == "'":
            return value[1:-1].replace("''", "'")
        if len(value) >= 2 and value[0] == value[-1] == '"':
            return value[1:-1]
        if re.fullmatch(r"-?\d+", value):
            return int(value)
        if re.fullmatch(r"-?\d+\.\d+", value):
            return float(value)
        return value
