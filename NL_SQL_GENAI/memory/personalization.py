from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


EXPLANATION_STYLES = ("simple", "balanced", "technical")
KNOWLEDGE_LEVELS = ("beginner", "intermediate", "expert")
PRESENTATION_FORMATS = ("auto", "chart_first", "table_first", "summary_first")
PREFERRED_CHART_TYPES = ("auto", "bar", "line", "pie", "scatter", "histogram")

DEFAULT_PERSONALIZATION_DB_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "processed" / "user_personalization.db"
)


def _utc_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class UserPreferences:
    """User-scoped preferences and observed interaction patterns (never overrides RBAC)."""

    username: str
    explanation_style: str = "balanced"
    knowledge_level: str = "intermediate"
    preferred_presentation: str = "auto"
    preferred_chart_type: str = "auto"
    preferred_categories: list = field(default_factory=list)
    learn_from_interactions: bool = True
    table_frequencies: dict = field(default_factory=dict)
    category_frequencies: dict = field(default_factory=dict)
    format_frequencies: dict = field(default_factory=dict)
    updated_at: str = ""
    is_default: bool = True

    def top_tables(self, limit=3):
        ranked = sorted(
            self.table_frequencies.items(),
            key=lambda kv: (-int(kv[1]), kv[0]),
        )
        return [tbl for tbl, _ in ranked[:limit]]

    def top_categories(self, limit=3):
        ranked = sorted(
            self.category_frequencies.items(),
            key=lambda kv: (-int(kv[1]), kv[0]),
        )
        return [cat for cat, _ in ranked[:limit]]

    def to_dict(self):
        return {
            "username": self.username,
            "explanation_style": self.explanation_style,
            "knowledge_level": self.knowledge_level,
            "preferred_presentation": self.preferred_presentation,
            "preferred_chart_type": self.preferred_chart_type,
            "preferred_categories": list(self.preferred_categories),
            "learn_from_interactions": self.learn_from_interactions,
            "table_frequencies": dict(self.table_frequencies),
            "category_frequencies": dict(self.category_frequencies),
            "format_frequencies": dict(self.format_frequencies),
            "updated_at": self.updated_at,
            "is_default": self.is_default,
        }


class PersonalizationManager:
    """Persists per-user preferences and privacy-respecting interaction patterns."""

    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path else DEFAULT_PERSONALIZATION_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self):
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_personalization (
                    username TEXT PRIMARY KEY,
                    explanation_style TEXT NOT NULL DEFAULT 'balanced',
                    knowledge_level TEXT NOT NULL DEFAULT 'intermediate',
                    preferred_presentation TEXT NOT NULL DEFAULT 'auto',
                    preferred_chart_type TEXT NOT NULL DEFAULT 'auto',
                    preferred_categories_json TEXT NOT NULL DEFAULT '[]',
                    learn_from_interactions INTEGER NOT NULL DEFAULT 1,
                    table_frequencies_json TEXT NOT NULL DEFAULT '{}',
                    category_frequencies_json TEXT NOT NULL DEFAULT '{}',
                    format_frequencies_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _clean_user(username):
        clean = (username or "").strip().lower()
        if not clean:
            raise ValueError("A valid username is required for personalization.")
        return clean

    def get_preferences(self, username):
        """Return stored preferences for `username`, or default preferences without making assumptions."""
        clean = self._clean_user(username)
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM user_personalization WHERE username = ?",
                (clean,),
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            return UserPreferences(username=clean, is_default=True)

        return UserPreferences(
            username=row["username"],
            explanation_style=row["explanation_style"],
            knowledge_level=row["knowledge_level"],
            preferred_presentation=row["preferred_presentation"],
            preferred_chart_type=row["preferred_chart_type"],
            preferred_categories=json.loads(row["preferred_categories_json"] or "[]"),
            learn_from_interactions=bool(row["learn_from_interactions"]),
            table_frequencies=json.loads(row["table_frequencies_json"] or "{}"),
            category_frequencies=json.loads(row["category_frequencies_json"] or "{}"),
            format_frequencies=json.loads(row["format_frequencies_json"] or "{}"),
            updated_at=row["updated_at"],
            is_default=False,
        )

    def update_preferences(
        self,
        username,
        explanation_style=None,
        knowledge_level=None,
        preferred_presentation=None,
        preferred_chart_type=None,
        preferred_categories=None,
        learn_from_interactions=None,
    ):
        """Explicitly save user-customized assistance preferences."""
        current = self.get_preferences(username)

        if explanation_style is not None:
            if explanation_style not in EXPLANATION_STYLES:
                raise ValueError(f"Unsupported explanation_style '{explanation_style}'.")
            current.explanation_style = explanation_style
        if knowledge_level is not None:
            if knowledge_level not in KNOWLEDGE_LEVELS:
                raise ValueError(f"Unsupported knowledge_level '{knowledge_level}'.")
            current.knowledge_level = knowledge_level
        if preferred_presentation is not None:
            if preferred_presentation not in PRESENTATION_FORMATS:
                raise ValueError(f"Unsupported preferred_presentation '{preferred_presentation}'.")
            current.preferred_presentation = preferred_presentation
        if preferred_chart_type is not None:
            if preferred_chart_type not in PREFERRED_CHART_TYPES:
                raise ValueError(f"Unsupported preferred_chart_type '{preferred_chart_type}'.")
            current.preferred_chart_type = preferred_chart_type
        if preferred_categories is not None:
            current.preferred_categories = [
                str(c).strip().lower() for c in preferred_categories if str(c).strip()
            ][:10]
        if learn_from_interactions is not None:
            current.learn_from_interactions = bool(learn_from_interactions)

        return self._save(current)

    def _save(self, prefs):
        now = _utc_iso()
        prefs.updated_at = now
        prefs.is_default = False
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO user_personalization (
                    username, explanation_style, knowledge_level, preferred_presentation,
                    preferred_chart_type, preferred_categories_json, learn_from_interactions,
                    table_frequencies_json, category_frequencies_json, format_frequencies_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username) DO UPDATE SET
                    explanation_style = excluded.explanation_style,
                    knowledge_level = excluded.knowledge_level,
                    preferred_presentation = excluded.preferred_presentation,
                    preferred_chart_type = excluded.preferred_chart_type,
                    preferred_categories_json = excluded.preferred_categories_json,
                    learn_from_interactions = excluded.learn_from_interactions,
                    table_frequencies_json = excluded.table_frequencies_json,
                    category_frequencies_json = excluded.category_frequencies_json,
                    format_frequencies_json = excluded.format_frequencies_json,
                    updated_at = excluded.updated_at
                """,
                (
                    prefs.username,
                    prefs.explanation_style,
                    prefs.knowledge_level,
                    prefs.preferred_presentation,
                    prefs.preferred_chart_type,
                    json.dumps(prefs.preferred_categories),
                    int(prefs.learn_from_interactions),
                    json.dumps(prefs.table_frequencies),
                    json.dumps(prefs.category_frequencies),
                    json.dumps(prefs.format_frequencies),
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        return prefs

    def record_interaction(self, username, tables=None, category=None, presentation=None):
        """Update interaction frequency counters when the user allows learning from interactions."""
        prefs = self.get_preferences(username)
        if not prefs.learn_from_interactions:
            return prefs

        for tbl in tables or []:
            t = str(tbl).strip()
            if t:
                prefs.table_frequencies[t] = int(prefs.table_frequencies.get(t, 0)) + 1
        if category:
            cat = str(category).strip().lower()
            prefs.category_frequencies[cat] = int(prefs.category_frequencies.get(cat, 0)) + 1
        if presentation:
            fmt = str(presentation).strip().lower()
            prefs.format_frequencies[fmt] = int(prefs.format_frequencies.get(fmt, 0)) + 1

        return self._save(prefs)

    def reset_preferences(self, username, clear_patterns=True):
        """Reset user preferences to defaults; optionally clear learned interaction history."""
        clean = self._clean_user(username)
        if clear_patterns:
            return self.delete_user_data(clean)
        current = self.get_preferences(clean)
        defaults = UserPreferences(
            username=clean,
            table_frequencies=current.table_frequencies,
            category_frequencies=current.category_frequencies,
            format_frequencies=current.format_frequencies,
        )
        return self._save(defaults)

    def delete_user_data(self, username):
        """Erase all stored personalization settings and patterns for `username`."""
        clean = self._clean_user(username)
        conn = self._connect()
        try:
            conn.execute("DELETE FROM user_personalization WHERE username = ?", (clean,))
            conn.commit()
        finally:
            conn.close()
        return UserPreferences(username=clean, is_default=True)
