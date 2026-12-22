from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import uuid


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEMORY_DB_PATH = ROOT / "data" / "processed" / "conversation_memory.db"


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _auto_title(question, max_len=56):
    text = " ".join((question or "").strip().split())
    if not text:
        return "New Conversation"
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def _compact_metadata(metadata):
    """Store only bounded summary metadata (columns, counts, flags) rather than raw row dumps."""
    if not metadata or not isinstance(metadata, dict):
        return {}
    allowed = {}
    if "row_count" in metadata and metadata["row_count"] is not None:
        allowed["row_count"] = int(metadata["row_count"])
    if "columns" in metadata and isinstance(metadata["columns"], (list, tuple)):
        allowed["columns"] = [str(c) for c in metadata["columns"][:50]]
    if "truncated" in metadata:
        allowed["truncated"] = bool(metadata["truncated"])
    if "row_limit" in metadata and metadata["row_limit"] is not None:
        allowed["row_limit"] = int(metadata["row_limit"])
    if "affected_rows" in metadata and metadata["affected_rows"] is not None:
        allowed["affected_rows"] = int(metadata["affected_rows"])
    if "tables_used" in metadata and isinstance(metadata["tables_used"], (list, tuple)):
        allowed["tables_used"] = [str(t) for t in metadata["tables_used"][:20]]
    if "sql" in metadata and metadata["sql"]:
        allowed["sql"] = str(metadata["sql"])[:1000]
    if "insights_narrative" in metadata and metadata["insights_narrative"]:
        allowed["insights_narrative"] = str(metadata["insights_narrative"])[:800]
    if "insights_items" in metadata and isinstance(metadata["insights_items"], (list, tuple)):
        compact_items = []
        for item in metadata["insights_items"][:4]:
            if isinstance(item, dict):
                compact_items.append({
                    "title": str(item.get("title", ""))[:100],
                    "observation": str(item.get("observation", ""))[:300],
                    "possible_explanation": str(item.get("possible_explanation", ""))[:200],
                })
        if compact_items:
            allowed["insights_items"] = compact_items
    if "anomalies_summary" in metadata and metadata["anomalies_summary"]:
        allowed["anomalies_summary"] = str(metadata["anomalies_summary"])[:800]
    if "anomalies_items" in metadata and isinstance(metadata["anomalies_items"], (list, tuple)):
        compact_anoms = []
        for anom in metadata["anomalies_items"][:4]:
            if isinstance(anom, dict):
                compact_anoms.append({
                    "column": str(anom.get("column", ""))[:60],
                    "entity_label": str(anom.get("entity_label", ""))[:80],
                    "reason": str(anom.get("reason", ""))[:300],
                    "disclaimer": str(anom.get("disclaimer", ""))[:200],
                })
        if compact_anoms:
            allowed["anomalies_items"] = compact_anoms
    if "forecast_summary" in metadata and metadata["forecast_summary"]:
        allowed["forecast_summary"] = str(metadata["forecast_summary"])[:900]
    if "forecast_method" in metadata and metadata["forecast_method"]:
        allowed["forecast_method"] = str(metadata["forecast_method"])[:80]
    if "forecast_selection_reason" in metadata and metadata["forecast_selection_reason"]:
        allowed["forecast_selection_reason"] = str(metadata["forecast_selection_reason"])[:400]
    if "forecast_assumptions" in metadata and isinstance(metadata["forecast_assumptions"], list):
        allowed["forecast_assumptions"] = [str(a)[:250] for a in metadata["forecast_assumptions"][:5]]
    if "forecast_limitations" in metadata and isinstance(metadata["forecast_limitations"], list):
        allowed["forecast_limitations"] = [str(l)[:250] for l in metadata["forecast_limitations"][:5]]
    if "top_row" in metadata and isinstance(metadata["top_row"], dict):
        allowed["top_row"] = {
            str(k)[:60]: (v if isinstance(v, (int, float)) else str(v)[:120])
            for k, v in list(metadata["top_row"].items())[:8]
        }
    return allowed


class ConversationStore:
    """SQLite-backed persistent store for isolated per-user, per-connection conversations."""

    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else DEFAULT_MEMORY_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self):
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    connection_key TEXT NOT NULL,
                    dialect TEXT NOT NULL DEFAULT 'MySQL',
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_scope
                    ON conversations (user_id, connection_key, updated_at DESC);

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL,
                    connection_key TEXT NOT NULL,
                    question TEXT NOT NULL,
                    intent TEXT NOT NULL DEFAULT '',
                    answer_type TEXT NOT NULL DEFAULT '',
                    assistant_response TEXT NOT NULL DEFAULT '',
                    sql_query TEXT NOT NULL DEFAULT '',
                    engine TEXT NOT NULL DEFAULT '',
                    execution_status TEXT NOT NULL DEFAULT 'not_executed',
                    result_metadata_json TEXT NOT NULL DEFAULT '{}',
                    result_summary TEXT NOT NULL DEFAULT '',
                    is_archived INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_turns_conversation
                    ON conversation_turns (conversation_id, turn_id ASC);

                CREATE INDEX IF NOT EXISTS idx_turns_scope
                    ON conversation_turns (user_id, connection_key, is_archived, turn_id DESC);
                """
            )
            conn.commit()
        finally:
            conn.close()

    def create_conversation(self, user_id, connection_key, title=None, dialect="MySQL", conversation_id=None):
        conv_id = conversation_id or uuid.uuid4().hex
        now = _utc_now()
        clean_title = (title or "New Conversation").strip() or "New Conversation"
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, title, user_id, connection_key,
                    dialect, summary, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, '', ?, ?)
                """,
                (conv_id, clean_title, user_id, connection_key, dialect, now, now),
            )
            conn.commit()
        finally:
            conn.close()
        return self.get_conversation(conv_id, user_id, connection_key)

    def get_conversation(self, conversation_id, user_id, connection_key):
        if not conversation_id:
            return None
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT c.*, COUNT(t.turn_id) AS turn_count
                FROM conversations c
                LEFT JOIN conversation_turns t
                    ON t.conversation_id = c.conversation_id AND t.is_archived = 0
                WHERE c.conversation_id = ? AND c.user_id = ? AND c.connection_key = ?
                GROUP BY c.conversation_id
                """,
                (conversation_id, user_id, connection_key),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def ensure_conversation(self, conversation_id, user_id, connection_key, dialect="MySQL"):
        if conversation_id:
            existing = self.get_conversation(conversation_id, user_id, connection_key)
            if existing is not None:
                return existing
        return self.create_conversation(
            user_id=user_id,
            connection_key=connection_key,
            dialect=dialect,
            conversation_id=conversation_id if not conversation_id else None,
        )

    def list_conversations(self, user_id, connection_key, limit=50):
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT
                    c.*,
                    COUNT(CASE WHEN t.is_archived = 0 THEN 1 END) AS turn_count,
                    (
                        SELECT t2.question
                        FROM conversation_turns t2
                        WHERE t2.conversation_id = c.conversation_id AND t2.is_archived = 0
                        ORDER BY t2.turn_id DESC
                        LIMIT 1
                    ) AS last_question
                FROM conversations c
                LEFT JOIN conversation_turns t ON t.conversation_id = c.conversation_id
                WHERE c.user_id = ? AND c.connection_key = ?
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (user_id, connection_key, int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def rename_conversation(self, conversation_id, new_title, user_id, connection_key):
        clean_title = (new_title or "").strip()
        if not clean_title:
            raise ValueError("Conversation title cannot be empty.")
        now = _utc_now()
        conn = self._connect()
        try:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                (clean_title, now, conversation_id, user_id, connection_key),
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def delete_conversation(self, conversation_id, user_id, connection_key):
        conn = self._connect()
        try:
            cursor = conn.execute(
                """
                DELETE FROM conversations
                WHERE conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                (conversation_id, user_id, connection_key),
            )
            conn.commit()
            return cursor.rowcount > 0
        finally:
            conn.close()

    def add_turn(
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
        max_active_turns=50,
    ):
        conv = self.get_conversation(conversation_id, user_id, connection_key)
        if conv is None:
            raise ValueError("Conversation does not exist for this user and database connection.")

        now = _utc_now()
        compact_meta = _compact_metadata(result_metadata)
        conn = self._connect()
        try:
            cursor = conn.execute(
                """
                INSERT INTO conversation_turns (
                    conversation_id, user_id, connection_key, question, intent,
                    answer_type, assistant_response, sql_query, engine,
                    execution_status, result_metadata_json, result_summary,
                    is_archived, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    conversation_id,
                    user_id,
                    connection_key,
                    question,
                    intent or "",
                    answer_type or "",
                    (assistant_response or "")[:2000],
                    sql_query or "",
                    engine or "",
                    execution_status or "not_executed",
                    json.dumps(compact_meta),
                    (result_summary or "")[:1000],
                    now,
                ),
            )
            turn_id = cursor.lastrowid

            new_title = conv["title"]
            if conv["title"] == "New Conversation":
                new_title = _auto_title(question)

            conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                (new_title, now, conversation_id, user_id, connection_key),
            )
            conn.commit()
        finally:
            conn.close()

        if max_active_turns and max_active_turns > 0:
            self.compact_conversation(
                conversation_id,
                user_id,
                connection_key,
                keep_recent=max_active_turns,
            )

        return turn_id

    def update_turn_execution(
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
        now = _utc_now()
        compact_meta = _compact_metadata(result_metadata) if result_metadata is not None else None
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT result_metadata_json, result_summary, sql_query
                FROM conversation_turns
                WHERE turn_id = ? AND conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                (turn_id, conversation_id, user_id, connection_key),
            ).fetchone()
            if row is None:
                return False

            merged_meta = json.loads(row["result_metadata_json"] or "{}")
            if compact_meta:
                merged_meta.update(compact_meta)

            final_summary = result_summary if result_summary is not None else row["result_summary"]
            final_sql = sql_query if sql_query is not None else row["sql_query"]

            conn.execute(
                """
                UPDATE conversation_turns
                SET execution_status = ?,
                    result_metadata_json = ?,
                    result_summary = ?,
                    sql_query = ?
                WHERE turn_id = ? AND conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                (
                    execution_status,
                    json.dumps(merged_meta),
                    (final_summary or "")[:1000],
                    final_sql,
                    turn_id,
                    conversation_id,
                    user_id,
                    connection_key,
                ),
            )
            conn.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                (now, conversation_id, user_id, connection_key),
            )
            conn.commit()
            return True
        finally:
            conn.close()

    def _hydrate_turn(self, row):
        data = dict(row)
        try:
            data["result_metadata"] = json.loads(data.pop("result_metadata_json", "{}") or "{}")
        except json.JSONDecodeError:
            data["result_metadata"] = {}
        return data

    def get_turns(self, conversation_id, user_id, connection_key, limit=None, include_archived=False):
        conn = self._connect()
        try:
            archive_clause = "" if include_archived else "AND is_archived = 0"
            if limit is not None:
                rows = conn.execute(
                    f"""
                    SELECT * FROM (
                        SELECT * FROM conversation_turns
                        WHERE conversation_id = ? AND user_id = ? AND connection_key = ?
                        {archive_clause}
                        ORDER BY turn_id DESC
                        LIMIT ?
                    ) sub
                    ORDER BY turn_id ASC
                    """,
                    (conversation_id, user_id, connection_key, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT * FROM conversation_turns
                    WHERE conversation_id = ? AND user_id = ? AND connection_key = ?
                    {archive_clause}
                    ORDER BY turn_id ASC
                    """,
                    (conversation_id, user_id, connection_key),
                ).fetchall()
            return [self._hydrate_turn(r) for r in rows]
        finally:
            conn.close()

    def get_long_term_candidate_turns(
        self,
        user_id,
        connection_key,
        exclude_conversation_id=None,
        limit=100,
    ):
        """Return recent non-archived turns from other conversations in the same user/connection scope."""
        conn = self._connect()
        try:
            if exclude_conversation_id:
                rows = conn.execute(
                    """
                    SELECT t.*, c.title AS conversation_title
                    FROM conversation_turns t
                    JOIN conversations c ON c.conversation_id = t.conversation_id
                    WHERE t.user_id = ? AND t.connection_key = ?
                      AND t.is_archived = 0
                      AND t.conversation_id != ?
                    ORDER BY t.turn_id DESC
                    LIMIT ?
                    """,
                    (user_id, connection_key, exclude_conversation_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT t.*, c.title AS conversation_title
                    FROM conversation_turns t
                    JOIN conversations c ON c.conversation_id = t.conversation_id
                    WHERE t.user_id = ? AND t.connection_key = ?
                      AND t.is_archived = 0
                    ORDER BY t.turn_id DESC
                    LIMIT ?
                    """,
                    (user_id, connection_key, int(limit)),
                ).fetchall()
            return [self._hydrate_turn(r) for r in rows]
        finally:
            conn.close()

    def compact_conversation(self, conversation_id, user_id, connection_key, keep_recent=20):
        """Archive overflow turns beyond keep_recent while preserving a compact rolling summary."""
        turns = self.get_turns(conversation_id, user_id, connection_key, include_archived=False)
        if len(turns) <= keep_recent:
            return 0

        overflow = turns[: len(turns) - keep_recent]
        summary_snippets = []
        for turn in overflow:
            if turn["execution_status"] in {"failed", "rejected"}:
                continue
            snippet = f"Q: {turn['question']}"
            if turn["sql_query"]:
                snippet += f" -> {turn['sql_query']}"
            if turn["result_summary"]:
                snippet += f" ({turn['result_summary']})"
            summary_snippets.append(snippet)

        overflow_ids = [t["turn_id"] for t in overflow]
        conn = self._connect()
        try:
            conv = self.get_conversation(conversation_id, user_id, connection_key)
            existing_summary = (conv or {}).get("summary", "")
            combined = "\n".join(
                part for part in ([existing_summary] + summary_snippets) if part
            )
            # Bound rolling summary length so context never grows unbounded
            if len(combined) > 3000:
                combined = combined[-3000:]

            placeholders = ", ".join("?" for _ in overflow_ids)
            conn.execute(
                f"""
                UPDATE conversation_turns
                SET is_archived = 1
                WHERE turn_id IN ({placeholders})
                  AND conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                tuple(overflow_ids) + (conversation_id, user_id, connection_key),
            )
            conn.execute(
                """
                UPDATE conversations
                SET summary = ?
                WHERE conversation_id = ? AND user_id = ? AND connection_key = ?
                """,
                (combined, conversation_id, user_id, connection_key),
            )
            conn.commit()
            return len(overflow_ids)
        finally:
            conn.close()

    def prune_outdated_context(
        self,
        user_id,
        connection_key,
        max_age_days=30,
        keep_recent_turns=20,
        drop_failed_older_than_turns=5,
    ):
        """Remove outdated, failed/rejected, or overflow turns strictly within user/connection scope."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(0, int(max_age_days)))).isoformat()
        removed = 0
        conn = self._connect()
        try:
            # 1. Remove old failed/rejected turns beyond recent window per conversation
            convs = self.list_conversations(user_id, connection_key, limit=200)
            for conv in convs:
                cid = conv["conversation_id"]
                turns = self.get_turns(cid, user_id, connection_key, include_archived=True)
                if len(turns) > drop_failed_older_than_turns:
                    older_turns = turns[: len(turns) - drop_failed_older_than_turns]
                    stale_failed_ids = [
                        t["turn_id"]
                        for t in older_turns
                        if t["execution_status"] in {"failed", "rejected"}
                    ]
                    if stale_failed_ids:
                        placeholders = ", ".join("?" for _ in stale_failed_ids)
                        cur = conn.execute(
                            f"""
                            DELETE FROM conversation_turns
                            WHERE turn_id IN ({placeholders})
                              AND user_id = ? AND connection_key = ?
                            """,
                            tuple(stale_failed_ids) + (user_id, connection_key),
                        )
                        removed += cur.rowcount

            # 2. Delete archived or expired turns older than cutoff
            cur_old = conn.execute(
                """
                DELETE FROM conversation_turns
                WHERE user_id = ? AND connection_key = ?
                  AND (created_at < ? OR is_archived = 1)
                """,
                (user_id, connection_key, cutoff),
            )
            removed += cur_old.rowcount

            # 3. Delete empty conversations older than cutoff
            conn.execute(
                """
                DELETE FROM conversations
                WHERE user_id = ? AND connection_key = ?
                  AND updated_at < ?
                  AND conversation_id NOT IN (
                      SELECT DISTINCT conversation_id FROM conversation_turns
                      WHERE user_id = ? AND connection_key = ?
                  )
                """,
                (user_id, connection_key, cutoff, user_id, connection_key),
            )
            conn.commit()
        finally:
            conn.close()

        # 4. Compact any remaining oversized active conversations
        for conv in self.list_conversations(user_id, connection_key, limit=200):
            self.compact_conversation(
                conv["conversation_id"],
                user_id,
                connection_key,
                keep_recent=keep_recent_turns,
            )

        return removed
