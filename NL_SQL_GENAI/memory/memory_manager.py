from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import re

from memory.conversation_store import ConversationStore


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "of",
    "to", "for", "from", "by", "with", "and", "or", "not", "all", "show",
    "list", "find", "get", "give", "me", "what", "which", "who", "how",
    "many", "much", "that", "those", "them", "these", "this", "it", "their",
    "please", "tell", "return", "display",
}


def resolve_user_id(explicit_user=None):
    """Resolve the active authenticated user identifier for memory isolation."""
    for candidate in (
        explicit_user,
        os.environ.get("APP_USER"),
        os.environ.get("MYSQL_USER"),
    ):
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    return "local_user"


def build_connection_key(adapter=None, backend=None, sqlite_path=None):
    """Build a stable, credential-free key isolating memory per database connection."""
    active_backend = backend or (adapter.backend if adapter is not None else "sqlite")
    if active_backend == "sqlite":
        target = sqlite_path or (adapter.sqlite_path if adapter is not None else None)
        if target:
            resolved = str(Path(target).resolve()).lower()
        else:
            resolved = "company.db"
        return f"sqlite:{resolved}"

    host = (os.environ.get("MYSQL_HOST") or "127.0.0.1").strip().lower()
    port = (os.environ.get("MYSQL_PORT") or "3306").strip()
    database = (os.environ.get("MYSQL_DATABASE") or "default").strip().lower()
    user = (os.environ.get("MYSQL_USER") or "unknown").strip().lower()
    return f"mysql:{host}:{port}/{database}:{user}"


def _tokenize_keywords(text):
    tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text or "")
        if len(tok) > 1 and tok.lower() not in _STOPWORDS
    }
    return tokens


def _extract_schema_refs(text, schema):
    if not text or not schema:
        return set()
    lowered = text.lower()
    refs = set()
    for table, cols in schema.items():
        if re.search(rf"(?<!\w){re.escape(table.lower())}(?!\w)", lowered):
            refs.add(f"tbl:{table.lower()}")
        for col in cols:
            if re.search(rf"(?<!\w){re.escape(col.lower())}(?!\w)", lowered):
                refs.add(f"col:{col.lower()}")
    return refs


@dataclass
class MemoryConfig:
    """Configurable retention and retrieval limits for conversation memory."""

    short_term_limit: int = 6
    long_term_limit: int = 3
    max_active_turns: int = 50
    min_relevance_score: float = 0.15
    max_age_days: int = 30


@dataclass
class MemoryContext:
    """Short-term, long-term, and result metadata context retrieved before SQL generation."""

    conversation_id: str
    user_id: str
    connection_key: str
    short_term_turns: list = field(default_factory=list)
    long_term_turns: list = field(default_factory=list)
    conversation_summary: str = ""
    last_result_meta: dict | None = None
    history_for_agents: list = field(default_factory=list)
    prompt_context_text: str = ""


class ConversationMemoryManager:
    """Manages short-term active memory, long-term retrieval, and lifecycle hygiene."""

    def __init__(self, store=None, config=None):
        self.store = store or ConversationStore()
        self.config = config or MemoryConfig()

    def start_conversation(self, user_id, connection_key, title=None, dialect="MySQL"):
        return self.store.create_conversation(
            user_id=user_id,
            connection_key=connection_key,
            title=title,
            dialect=dialect,
        )

    def list_conversations(self, user_id, connection_key, limit=50):
        return self.store.list_conversations(user_id, connection_key, limit=limit)

    def get_conversation(self, conversation_id, user_id, connection_key):
        return self.store.get_conversation(conversation_id, user_id, connection_key)

    def rename_conversation(self, conversation_id, new_title, user_id, connection_key):
        return self.store.rename_conversation(conversation_id, new_title, user_id, connection_key)

    def delete_conversation(self, conversation_id, user_id, connection_key):
        return self.store.delete_conversation(conversation_id, user_id, connection_key)

    def get_conversation_turns(self, conversation_id, user_id, connection_key, limit=None):
        return self.store.get_turns(conversation_id, user_id, connection_key, limit=limit)

    def record_turn(
        self,
        conversation_id,
        user_id,
        connection_key,
        question,
        intent="",
        answer_type="",
        assistant_response="",
        sql_query="",
        engine="",
        execution_status="not_executed",
        result_metadata=None,
        result_summary="",
        dialect="MySQL",
    ):
        conv = self.store.ensure_conversation(
            conversation_id, user_id, connection_key, dialect=dialect
        )
        turn_id = self.store.add_turn(
            conversation_id=conv["conversation_id"],
            user_id=user_id,
            connection_key=connection_key,
            question=question,
            intent=intent,
            answer_type=answer_type,
            assistant_response=assistant_response,
            sql_query=sql_query,
            engine=engine,
            execution_status=execution_status,
            result_metadata=result_metadata,
            result_summary=result_summary,
            max_active_turns=self.config.max_active_turns,
        )
        return conv["conversation_id"], turn_id

    def update_execution_outcome(
        self,
        turn_id,
        conversation_id,
        user_id,
        connection_key,
        execution_status,
        result_metadata=None,
        result_summary=None,
        sql_query=None,
    ):
        return self.store.update_turn_execution(
            turn_id=turn_id,
            conversation_id=conversation_id,
            user_id=user_id,
            connection_key=connection_key,
            execution_status=execution_status,
            result_metadata=result_metadata,
            result_summary=result_summary,
            sql_query=sql_query,
        )

    def prune_outdated_context(self, user_id, connection_key, max_age_days=None, keep_recent_turns=None):
        return self.store.prune_outdated_context(
            user_id=user_id,
            connection_key=connection_key,
            max_age_days=max_age_days if max_age_days is not None else self.config.max_age_days,
            keep_recent_turns=(
                keep_recent_turns if keep_recent_turns is not None else self.config.max_active_turns
            ),
        )

    def _score_relevance(self, query_tokens, query_schema_refs, candidate_turn, schema=None):
        if candidate_turn.get("execution_status") in {"failed", "rejected"}:
            return 0.0

        cand_text = " ".join([
            candidate_turn.get("question", ""),
            candidate_turn.get("result_summary", ""),
            candidate_turn.get("assistant_response", ""),
        ])
        cand_tokens = _tokenize_keywords(cand_text)
        cand_schema_refs = _extract_schema_refs(
            candidate_turn.get("question", "") + " " + candidate_turn.get("sql_query", ""),
            schema,
        )

        kw_score = 0.0
        if query_tokens and cand_tokens:
            overlap = len(query_tokens & cand_tokens)
            union = len(query_tokens | cand_tokens)
            kw_score = overlap / max(1, union)

        schema_score = 0.0
        if query_schema_refs and cand_schema_refs:
            s_overlap = len(query_schema_refs & cand_schema_refs)
            schema_score = s_overlap / max(1, len(query_schema_refs))

        exec_bonus = 0.12 if candidate_turn.get("execution_status") in {"executed", "applied"} else 0.0
        has_sql_bonus = 0.05 if candidate_turn.get("sql_query") else 0.0

        # Mild recency factor
        recency_bonus = 0.0
        created_at = candidate_turn.get("created_at")
        if created_at:
            try:
                age_hours = max(
                    0.0,
                    (datetime.now(timezone.utc) - datetime.fromisoformat(created_at)).total_seconds() / 3600.0,
                )
                recency_bonus = 0.08 / (1.0 + age_hours / 24.0)
            except Exception:
                pass

        return (0.55 * kw_score) + (0.35 * schema_score) + exec_bonus + has_sql_bonus + recency_bonus

    def build_memory_context(
        self,
        question,
        conversation_id,
        user_id,
        connection_key,
        schema=None,
        dialect="MySQL",
        short_term_limit=None,
        long_term_limit=None,
    ):
        st_limit = self.config.short_term_limit if short_term_limit is None else short_term_limit
        lt_limit = self.config.long_term_limit if long_term_limit is None else long_term_limit

        conv = (
            self.store.get_conversation(conversation_id, user_id, connection_key)
            if conversation_id
            else None
        )
        active_cid = conv["conversation_id"] if conv else (conversation_id or "")

        # 1. Short-term memory: recent turns in the active conversation
        active_turns = (
            self.store.get_turns(
                active_cid, user_id, connection_key, limit=max(1, st_limit)
            )
            if conv is not None
            else []
        )
        valid_active_turns = [
            t for t in active_turns if t.get("execution_status") not in {"failed", "rejected"}
        ]
        # Keep short-term history focused on active SQL/explanation context
        history_for_agents = []
        last_result_meta = None
        for turn in valid_active_turns:
            entry = {
                "turn_id": turn["turn_id"],
                "question": turn["question"],
                "sql": turn.get("sql_query", ""),
                "engine": turn.get("engine", ""),
                "execution_status": turn.get("execution_status", ""),
                "result_summary": turn.get("result_summary", ""),
                "result_metadata": turn.get("result_metadata", {}),
            }
            if entry["sql"] or turn.get("answer_type") == "sql":
                history_for_agents.append(entry)
            meta = turn.get("result_metadata") or {}
            if meta and turn.get("sql_query"):
                last_result_meta = {
                    **meta,
                    "sql": turn["sql_query"],
                    "result_summary": turn.get("result_summary", ""),
                }

        # 2. Long-term memory: retrieve relevant past-session turns from same user & DB connection
        long_term_turns = []
        if lt_limit > 0:
            query_tokens = _tokenize_keywords(question)
            query_schema_refs = _extract_schema_refs(question, schema)
            candidates = self.store.get_long_term_candidate_turns(
                user_id=user_id,
                connection_key=connection_key,
                exclude_conversation_id=active_cid,
                limit=100,
            )
            scored = []
            for cand in candidates:
                score = self._score_relevance(query_tokens, query_schema_refs, cand, schema=schema)
                if score >= self.config.min_relevance_score:
                    scored.append((score, cand))
            scored.sort(key=lambda item: item[0], reverse=True)
            for score, cand in scored[:lt_limit]:
                long_term_turns.append({
                    "turn_id": cand["turn_id"],
                    "conversation_id": cand["conversation_id"],
                    "conversation_title": cand.get("conversation_title", ""),
                    "question": cand["question"],
                    "sql": cand.get("sql_query", ""),
                    "execution_status": cand.get("execution_status", ""),
                    "result_summary": cand.get("result_summary", ""),
                    "result_metadata": cand.get("result_metadata", {}),
                    "relevance_score": round(score, 3),
                })

        # 3. Build compact text summary for prompt augmentation
        sections = []
        conv_summary = conv.get("summary", "") if conv else ""
        if conv_summary:
            sections.append(f"Earlier Conversation Summary:\n{conv_summary}")
        if long_term_turns:
            lt_lines = []
            for lt in long_term_turns:
                line = f"- Q: {lt['question']}"
                if lt["sql"]:
                    line += f" | SQL: {lt['sql']}"
                if lt["result_summary"]:
                    line += f" | Outcome: {lt['result_summary']}"
                lt_lines.append(line)
            sections.append("Relevant Past Session Memory:\n" + "\n".join(lt_lines))

        return MemoryContext(
            conversation_id=active_cid,
            user_id=user_id,
            connection_key=connection_key,
            short_term_turns=valid_active_turns,
            long_term_turns=long_term_turns,
            conversation_summary=conv_summary,
            last_result_meta=last_result_meta,
            history_for_agents=history_for_agents,
            prompt_context_text="\n\n".join(sections),
        )
