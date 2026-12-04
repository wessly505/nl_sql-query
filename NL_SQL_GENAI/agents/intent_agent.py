from dataclasses import dataclass
import re


INTENT_TEXT_TO_SQL = "text_to_sql"
INTENT_FOLLOW_UP = "follow_up"
INTENT_SQL_EXPLANATION = "sql_explanation"
INTENT_GENERAL_QUESTION = "general_question"
INTENT_AMBIGUOUS = "ambiguous"
INTENT_UNSUPPORTED = "unsupported"


@dataclass
class IntentResult:
    """Structured classification produced by IntentDetectionAgent."""

    intent: str
    confidence: float
    reason: str
    needs_clarification: bool = False
    clarification_message: str = ""
    route: str = "sql_pipeline"  # sql_pipeline | llm_general | explanation | clarify | reject


_EXPLAIN_PATTERNS = re.compile(
    r"\b(?:explain|describe|break\s+down|what\s+does|how\s+does|walk\s+through|interpret|"
    r"summarize|meaning\s+of)\b.*\b(?:sql|query|statement|above|previous|last|result|results|output|rows?)\b|"
    r"^(?:explain|summarize)\s+(?:this|that|it|the\s+query|the\s+sql|the\s+results?)\b",
    re.IGNORECASE,
)

_UNSUPPORTED_DB_PATTERNS = re.compile(
    r"\b(?:grant|revoke|backup|restore|truncate|create\s+procedure|create\s+function|"
    r"create\s+trigger|create\s+view|create\s+index|drop\s+database|create\s+database|"
    r"show\s+grants|flush\s+privileges|attach\s+database|pragma)\b",
    re.IGNORECASE,
)

_FOLLOW_UP_CUES = re.compile(
    r"^(?:and\b|also\b|now\b|then\b|instead\b|only\b|just\b|sort\b|order\b|filter\b|"
    r"group\b|limit\b|top\s+\d+\b|bottom\s+\d+\b|what\s+about\b|how\s+about\b|same\s+for\b|"
    r"from\s+those\b|among\s+them\b|for\s+those\b|narrow\b|with\s+only\b)|"
    r"\b(?:those|them|these|that\s+query|previous\s+(?:query|result|table)|their)\b",
    re.IGNORECASE,
)

_GENERAL_QUESTION_CUES = re.compile(
    r"^(?:hi|hello|hey|thanks|thank\s+you|who\s+are\s+you|how\s+are\s+you|help)\b|"
    r"\b(?:what\s+is\s+(?:a|an|the\s+difference\s+between)?\s*(?:sql\s+injection|normalization|"
    r"primary\s+key|foreign\s+key|index|acid|rdbms|nosql|join|orm|api|python|transformer|llm|ai)|"
    r"difference\s+between|write\s+(?:a\s+)?(?:python|java|javascript|c\+\+)\b|"
    r"capital\s+of|weather|joke|poem|translate)\b",
    re.IGNORECASE,
)

_DB_ACTION_CUES = re.compile(
    r"\b(?:show|list|find|get|select|display|fetch|retrieve|give|return|report|"
    r"sort|order|rank|arrange|count|how\s+many|average|avg|mean|sum|total|maximum|max|"
    r"minimum|min|top|bottom|highest|lowest|insert|add|update|change|modify|edit|set|"
    r"delete|remove|erase|create|drop|alter|rename|distinct|unique|compare|break\s+down)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_ONLY_WORDS = {
    "it", "this", "that", "something", "anything", "data", "details", "info",
    "information", "records", "rows", "table", "show", "get", "find", "update",
    "delete", "check", "do something", "show it", "show data", "get details",
    "update it", "delete it", "show me", "find it",
}


def _schema_terms(schema):
    terms = set()
    for table, cols in (schema or {}).items():
        tl = table.lower()
        terms.add(tl)
        terms.add(tl.replace("_", " "))
        if tl.endswith("ies"):
            terms.add(tl[:-3] + "y")
        elif tl.endswith("s"):
            terms.add(tl[:-1])
        for col in cols:
            cl = col.lower()
            terms.add(cl)
            terms.add(cl.replace("_", " "))
    return terms


class IntentDetectionAgent:
    """Classifies prompts into Text-to-SQL, follow-up, explanation, general, ambiguous, or unsupported."""

    name = "IntentDetectionAgent"

    def run(self, question, schema=None, history=None):
        text = (question or "").strip()
        if not text:
            return IntentResult(
                intent=INTENT_AMBIGUOUS,
                confidence=1.0,
                reason="Empty prompt provided.",
                needs_clarification=True,
                clarification_message="Please enter a database question or request.",
                route="clarify",
            )

        lowered = text.lower().strip(" ?!.")
        schema = schema or {}
        history = history or []
        terms = _schema_terms(schema)
        mentions_schema = any(
            re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered)
            for term in terms
            if len(term) >= 2
        )

        # 1. Explicit SQL/Result Explanation request
        if _EXPLAIN_PATTERNS.search(text):
            return IntentResult(
                intent=INTENT_SQL_EXPLANATION,
                confidence=0.95,
                reason="Prompt asks to explain a SQL query or query results.",
                route="explanation",
            )

        # 2. Unsupported DB admin / out-of-scope operations
        if _UNSUPPORTED_DB_PATTERNS.search(text):
            return IntentResult(
                intent=INTENT_UNSUPPORTED,
                confidence=0.95,
                reason="Administrative or unsupported database operation requested.",
                needs_clarification=True,
                clarification_message=(
                    "This application only supports read-only SELECT queries and validated "
                    "INSERT, UPDATE, DELETE, CREATE TABLE, ALTER TABLE, and DROP TABLE operations."
                ),
                route="reject",
            )

        # 3. Direct raw SQL starts with SQL keyword -> SQL pipeline
        first_word = lowered.split(maxsplit=1)[0] if lowered.split() else ""
        if first_word in {"select", "with", "insert", "update", "delete", "create", "alter", "drop"}:
            return IntentResult(
                intent=INTENT_TEXT_TO_SQL,
                confidence=0.98,
                reason="Direct SQL or DDL command detected.",
                route="sql_pipeline",
            )

        # 4. General non-SQL questions (never generate/execute SQL!)
        if _GENERAL_QUESTION_CUES.search(text) and not (mentions_schema and _DB_ACTION_CUES.search(text)):
            return IntentResult(
                intent=INTENT_GENERAL_QUESTION,
                confidence=0.92,
                reason="General knowledge or conversational prompt unrelated to querying the database.",
                route="llm_general",
            )

        # 5. Ambiguous / underspecified prompts
        if lowered in _AMBIGUOUS_ONLY_WORDS or (len(lowered.split()) <= 2 and not mentions_schema and not history):
            return IntentResult(
                intent=INTENT_AMBIGUOUS,
                confidence=0.88,
                reason="Request is too vague to determine the target table or operation.",
                needs_clarification=True,
                clarification_message=(
                    "Could you clarify which table, columns, or condition you want? "
                    + (f"Available tables: {', '.join(schema.keys())}." if schema else "")
                ).strip(),
                route="clarify",
            )

        # 6. Conversational follow-up referencing prior query
        if history and _FOLLOW_UP_CUES.search(text) and (
            not mentions_schema or re.search(r"\b(?:those|them|these|previous|instead|also|now)\b", lowered)
        ):
            return IntentResult(
                intent=INTENT_FOLLOW_UP,
                confidence=0.9,
                reason="Conversational follow-up referencing prior database query context.",
                route="sql_pipeline",
            )

        # 7. Database-related NL-to-SQL request
        if mentions_schema or _DB_ACTION_CUES.search(text):
            return IntentResult(
                intent=INTENT_TEXT_TO_SQL,
                confidence=0.9,
                reason="Database query or modification intent matched.",
                route="sql_pipeline",
            )

        # 8. Unrecognized / general question fallback
        return IntentResult(
            intent=INTENT_GENERAL_QUESTION,
            confidence=0.75,
            reason="Prompt does not reference database tables, columns, or SQL operations.",
            route="llm_general",
        )
