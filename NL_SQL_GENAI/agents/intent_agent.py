from dataclasses import dataclass
import re


INTENT_TEXT_TO_SQL = "text_to_sql"
INTENT_FOLLOW_UP = "follow_up"
INTENT_SQL_EXPLANATION = "sql_explanation"
INTENT_FORECAST = "forecast"
INTENT_REPORT = "report"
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
    r"summarize|meaning\s+of)\b.*\b(?:sql|query|statement|above|previous|last|result|results|output|rows?|forecast|prediction|uncertainty|confidence|anomal(?:y|ies)|insights?)\b|"
    r"^(?:explain|summarize)\s+(?:this|that|it|the\s+query|the\s+sql|the\s+results?|the\s+forecast)\b",
    re.IGNORECASE,
)

_FORECAST_FOLLOWUP_PATTERNS = re.compile(
    r"\b(?:assumptions?|limitations?|uncertainty|confidence\s+interval|prediction\s+interval|"
    r"how\s+(?:reliable|accurate|uncertain|confident)|"
    r"why\s+(?:did\s+you\s+)?(?:choose|select|pick|use)\b.*\b(?:method|model|smoothing|moving\s+average|arima)|"
    r"guaranteed|could\s+(?:actual|it|sales|revenue|demand|inventory)\s+be\s+(?:lower|higher|different))\b",
    re.IGNORECASE,
)

_FORECAST_PATTERNS = re.compile(
    r"\b(?:predict|forecast|project|estimate\s+future|future\s+trend|"
    r"next\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve)\s+"
    r"(?:days?|weeks?|months?|quarters?|years?))\b",
    re.IGNORECASE,
)

_REPORT_PATTERNS = re.compile(
    r"\b(?:generate|create|build|export|download|prepare|make)\s+(?:a|an|the)?\s*"
    r"(?:[a-z0-9_-]+\s+){0,4}?(?:report|pdf\s+report|excel\s+report|xlsx\s+report)\b",
    re.IGNORECASE,
)

_UNSUPPORTED_DB_PATTERNS = re.compile(
    r"\b(?:grant|revoke|backup|restore|truncate|create\s+procedure|create\s+function|"
    r"create\s+trigger|create\s+view|create\s+index|drop\s+database|create\s+database|"
    r"show\s+grants|flush\s+privileges|attach\s+database|pragma)\b",
    re.IGNORECASE,
)

_ANAPHORIC_CUES = re.compile(
    r"\b(?:those|them|these|their|they|its|that\s+query|that\s+table|previous\s+(?:query|result|table|step|stage)|"
    r"the\s+same|same\s+for|same\s+in|same\s+with|instead|also|"
    r"go\s+back|return\s+to\s+(?:the\s+)?previous|undo\s+(?:last\s+)?(?:step|filter|drill))\b|"
    r"^(?:what\s+about|how\s+about|and\s+what\s+about|and\s+for|now\b|then\b)\b",
    re.IGNORECASE,
)

# Match pronoun "it"/"It" case-sensitively so uppercase acronyms like "IT department" are not treated as anaphora.
_PRONOUN_IT_CUE = re.compile(
    r"\b(?:it|It)\b(?!\s+(?:department|dept|team|staff|support|sector|systems?)\b)"
)


def _has_anaphora_cue(text):
    return bool(_ANAPHORIC_CUES.search(text) or _PRONOUN_IT_CUE.search(text))

_REFINEMENT_CUES = re.compile(
    r"^(?:and\b|also\b|now\b|then\b|instead\b|only\b|just\b|sort\b|order\b|filter\b|"
    r"group\b|limit\b|exclude\b|without\b|narrow\b|make\s+it\b|change\b|switch\b|compare\b|break\b|drill\b)|"
    r"^(?:show|list|get|give|return|display|keep)\s+(?:only|just|detailed|individual|underlying)\b|"
    r"\b(?:only\s+(?:the\s+)?(?:top|bottom|first|last)\s+\d+|"
    r"(?:top|bottom|first|last)\s+\d+|"
    r"break\s+(?:it|this|that)?\s*down|drill\s+down|detailed\s+records?|individual\s+records?|"
    r"(?:highest|lowest|top|best|worst|bottom)[- ]performing|"
    r"(?:daily|weekly|monthly|quarterly|yearly)\s+performance|"
    r"last\s+month|this\s+month|past\s+month|last\s+year|this\s+year|today|yesterday)\b",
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

_INDEPENDENT_WRITE_CUES = re.compile(
    r"^(?:update|change|modify|edit|set|insert|add|delete|remove|erase)\b",
    re.IGNORECASE,
)

_DEPENDENT_OLD_TO_NEW_WRITE = re.compile(
    r"\bchange\s+(?:the\s+)?(?:column\s+)?[A-Za-z_][A-Za-z0-9_]*\s+"
    r"of\s+\S+\s+into\s+\S+",
    re.IGNORECASE,
)

_AMBIGUOUS_ONLY_WORDS = {
    "it", "this", "that", "something", "anything", "data", "details", "info",
    "information", "records", "rows", "table", "show", "get", "find", "update",
    "delete", "check", "do something", "show it", "show data", "get details",
    "update it", "delete it", "show me", "find it",
}


def _matched_tables(text, schema):
    lowered = text.lower()
    matched = []
    for table in (schema or {}):
        tl = table.lower()
        aliases = {tl, tl.replace("_", " ")}
        if tl.endswith("ies"):
            aliases.add(tl[:-3] + "y")
        elif tl.endswith("s"):
            aliases.add(tl[:-1])
        if any(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", lowered) for a in aliases):
            matched.append(table)
    return matched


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


def _previous_tables(history, schema):
    if not history:
        return set()
    prev_sql = (history[-1].get("sql") or "").lower()
    return {
        table
        for table in (schema or {})
        if re.search(rf"(?<!\w)`?{re.escape(table.lower())}`?(?!\w)", prev_sql)
    }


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
        explicit_tables = _matched_tables(text, schema)

        # 1. Explicit SQL/Result/Forecast Explanation request
        if _EXPLAIN_PATTERNS.search(text) or _FORECAST_FOLLOWUP_PATTERNS.search(text):
            return IntentResult(
                intent=INTENT_SQL_EXPLANATION,
                confidence=0.95,
                reason="Prompt asks to explain a SQL query, query results, or a generated forecast.",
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

        # 2.5 Automated Report Generation intent (before raw SQL keyword check so "Create a report..." is caught)
        if _REPORT_PATTERNS.search(text):
            return IntentResult(
                intent=INTENT_REPORT,
                confidence=0.94,
                reason="Analytical report generation requested.",
                route="report_pipeline",
            )

        # 3. Direct raw SQL starts with SQL keyword -> SQL pipeline
        first_word = lowered.split(maxsplit=1)[0] if lowered.split() else ""
        if first_word in {"select", "with", "insert", "update", "delete", "alter", "drop"} or (
            first_word == "create" and re.match(r"^create\s+(?:temporary\s+)?(?:table|view|index|database)\b", lowered)
        ):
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

        # 4.5 Predictive / Forecasting intent
        if _FORECAST_PATTERNS.search(text):
            return IntentResult(
                intent=INTENT_FORECAST,
                confidence=0.93,
                reason="Forecasting or future trend prediction requested.",
                route="forecast_pipeline",
            )

        # 4.6 Automated Report Generation intent
        if _REPORT_PATTERNS.search(text):
            return IntentResult(
                intent=INTENT_REPORT,
                confidence=0.94,
                reason="Analytical report generation requested.",
                route="report_pipeline",
            )

        # 5. Ambiguous / underspecified prompts or contextless follow-ups
        if lowered in _AMBIGUOUS_ONLY_WORDS:
            return IntentResult(
                intent=INTENT_AMBIGUOUS,
                confidence=0.9,
                reason="Request is too vague to determine the target table or operation.",
                needs_clarification=True,
                clarification_message=(
                    "Could you clarify which table, columns, or condition you want? "
                    + (f"Available tables: {', '.join(schema.keys())}." if schema else "")
                ).strip(),
                route="clarify",
            )

        if not history and (_has_anaphora_cue(text) or _REFINEMENT_CUES.search(text)) and not explicit_tables:
            return IntentResult(
                intent=INTENT_AMBIGUOUS,
                confidence=0.9,
                reason="Follow-up reference provided without prior conversation context.",
                needs_clarification=True,
                clarification_message=(
                    "There is no previous query to refine yet. Please specify the table and "
                    "what you want to see"
                    + (f" (available tables: {', '.join(schema.keys())})." if schema else ".")
                ),
                route="clarify",
            )

        if len(lowered.split()) <= 2 and not mentions_schema and not history:
            return IntentResult(
                intent=INTENT_AMBIGUOUS,
                confidence=0.88,
                reason="Request is too short and lacks schema or conversation context.",
                needs_clarification=True,
                clarification_message=(
                    "Could you clarify which table, columns, or condition you want? "
                    + (f"Available tables: {', '.join(schema.keys())}." if schema else "")
                ).strip(),
                route="clarify",
            )

        # 6. Conversational follow-up vs independent new query
        if history:
            prev_tables = _previous_tables(history, schema)
            has_anaphora = _has_anaphora_cue(text)
            has_refinement = bool(_REFINEMENT_CUES.search(text))

            # A complete write request starts a new operation unless it explicitly
            # references prior context through an anaphoric cue.
            if (
                _INDEPENDENT_WRITE_CUES.search(text)
                and not has_anaphora
                and not _DEPENDENT_OLD_TO_NEW_WRITE.search(text)
            ):
                return IntentResult(
                    intent=INTENT_TEXT_TO_SQL,
                    confidence=0.94,
                    reason="Independent write request does not depend on prior SQL context.",
                    route="sql_pipeline",
                )

            # If user names a completely different table with a full query and no anaphoric tie -> independent query
            if explicit_tables and prev_tables and not (set(explicit_tables) & prev_tables) and not has_anaphora:
                return IntentResult(
                    intent=INTENT_TEXT_TO_SQL,
                    confidence=0.92,
                    reason="Independent query targeting a different table from the previous turn.",
                    route="sql_pipeline",
                )

            # Explicit anaphora ("those customers", "their total orders", "what about...", "same for...")
            if has_anaphora:
                return IntentResult(
                    intent=INTENT_FOLLOW_UP,
                    confidence=0.95,
                    reason="Anaphoric or comparative follow-up referencing prior conversation context.",
                    route="sql_pipeline",
                )

            # Elliptical refinement without naming a full table ("Show only the top 5", "Sort by salary desc")
            if has_refinement and not explicit_tables:
                return IntentResult(
                    intent=INTENT_FOLLOW_UP,
                    confidence=0.92,
                    reason="Incomplete refinement modifying the previous query.",
                    route="sql_pipeline",
                )

            # Short fragment mentioning only a column/filter value without a table ("in Chennai", "salary > 50000")
            if not explicit_tables and (mentions_schema or len(lowered.split()) <= 5) and not re.search(
                r"\b(?:create|drop|alter|insert|delete)\b", lowered
            ):
                return IntentResult(
                    intent=INTENT_FOLLOW_UP,
                    confidence=0.85,
                    reason="Context-dependent fragment relying on the previous query's table/entities.",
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
