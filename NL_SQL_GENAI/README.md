# NL-to-SQL GenAI Studio

A schema-grounded Natural Language to SQL system supporting both **SQLite** (ready out-of-the-box) and **MySQL**, powered by a three-tier GenAI architecture:

1. **External LLM Engine with Self-Correction** (`Gemini`, `OpenAI / Groq / OpenRouter / LM Studio`, or local `Ollama`): Generates SQL from full DDL, foreign keys, sample values, and conversation history, then validates via `EXPLAIN` / schema checks and automatically repairs errors.
2. **Schema-Grounded Local PyTorch Transformer**: Pre-LayerNorm encoder-decoder Transformer with GELU, weight tying, AdamW + cosine warmup, beam search decoding, and entity/schema placeholder grounding (`<tbl_i>`, `<col_j>`, `<str_k>`, `<num_m>`) so it generalizes to unseen tables, columns, and values offline.
3. **Deterministic Schema Rules & Safety Validator**: Instant fallback for common `SELECT`, `JOIN`, `OR`/`AND` filters, aggregates, `INSERT`, `UPDATE`, `DELETE`, and validated DDL (`CREATE`/`ALTER`/`DROP TABLE`).

## Quick Start

From PowerShell in `C:\nl_sql query\NL_SQL_GENAI`:

```powershell
# 1. First time only: create the sibling virtual environment and install dependencies
py -m venv ..\venv
& "..\venv\Scripts\python.exe" -m pip install -r requirements.txt

# 2. Initialize the built-in SQLite demo database (employees, customers, products, orders)
& "..\venv\Scripts\python.exe" main.py setup

# 3. Optional: train or retrain the schema-grounded PyTorch Transformer
#    (generates train/val splits and updates saved_model.pt)
& "..\venv\Scripts\python.exe" main.py train

# 4. Optional: evaluate on the held-out validation set
& "..\venv\Scripts\python.exe" main.py evaluate

# 5. Optional: run unit tests
& "..\venv\Scripts\python.exe" -m unittest discover -s tests -v

# 6. Launch the Streamlit Studio
& "..\venv\Scripts\python.exe" main.py app
```

The app opens automatically at <http://127.0.0.1:8501>. If Chrome is not found,
the system's default browser is used.

The bundled training set includes `give the employees whose salary exceeds 750`
with the target SQL `SELECT * FROM \`employees\` WHERE \`salary\` > 750`.
The generator also creates varied phrasings for selection, filters, aggregates,
grouping, sorting, joins, data changes, and schema changes. It also creates
separate paraphrased database-concept question/answer examples and held-out
validation prompts. Rerun the training command above to regenerate the splits
and train the model.

## Choose a SQL Generation Engine

In the app sidebar, choose **SQL Generation Mode**:

- **Auto (Transformer -> Ollama/LLM -> Rules)** runs the **Intent Detection Agent** first:
  - For database questions and follow-ups, it uses the **Local PyTorch Transformer** as the primary engine, falling back to the configured **Ollama / External LLM** (and schema rules) when needed.
  - General questions and SQL/result explanations are routed without generating or executing SQL.
- **Local PyTorch Transformer (Offline)** uses only `saved_model.pt`, answers trained SQL/database concept questions, and explains prior SQL/results without an external LLM. Unrelated general-knowledge questions receive a scope message rather than an invented answer.
- **External LLM (Gemini / OpenAI / Ollama)** deliberately uses only the selected external LLM or Ollama provider (plus validation and controlled correction retries).
- **Deterministic Schema Rules** uses rule-based generation without either neural model.

## Agent-Based Orchestration Architecture

The **Ask AI** workflow is coordinated by [AgentOrchestrator](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/orchestrator.py):

1. **Intent Detection Agent** ([intent_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/intent_agent.py)): Classifies prompts into `text_to_sql`, `follow_up`, `sql_explanation`, `forecast`, `general_question`, `ambiguous`, or `unsupported`.
2. **Database Schema Agent** ([schema_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/schema_agent.py)): Dynamically inspects live SQLite/MySQL tables, primary keys, foreign keys, and follow-up table context without inventing identifiers.
3. **Predictive Analytics Agent** ([predictive_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/predictive_agent.py)): Retrieves historical time-series data via validated SQL, selects among Moving Average, Holt's Linear Exponential Smoothing, and Differenced AR(1) / ARIMA(1,1,0) based on data characteristics, produces 95% prediction intervals, explains assumptions and uncertainty, and flags insufficient data safely.
3. **Conversation Context Manager** ([context_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/context_agent.py)): Resolves context-dependent follow-ups (`top 5`, `What about Chennai?`, `their total orders`, time filters) by parsing the prior SQL state and selectively updating only the changed clause while preserving unrelated filters, joins, grouping, sorting, and limits—or requesting clarification when context is ambiguous.
4. **Ambiguity Detection Agent** ([ambiguity_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/ambiguity_agent.py)): Identifies missing entities, multi-table/multi-column ambiguity, metric-granularity ambiguity (such as highest individual sale vs. customer with highest total sales), vague filters, undefined time periods, and incomplete conditions before SQL generation; presents selectable clarification options, preserves conversation context, avoids repeating clarifications, and resumes SQL generation once clarified.
5. **SQL Generation Agent** ([generation_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/generation_agent.py)): Generates SQL according to the active mode, or answers general questions without SQL.
6. **SQL Validation Agent** ([validation_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/validation_agent.py)): Enforces dialect, schema, and read/write safety checks (never bypassed).
7. **SQL Correction Agent** ([correction_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/correction_agent.py)): Performs bounded, revalidated repairs when SQL fails validation.
8. **SQL Explanation, Insight, Anomaly & Visualization Agents** ([explanation_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/explanation_agent.py), [insight_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/insight_agent.py), [anomaly_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/anomaly_agent.py), [visualization_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/visualization_agent.py)): Explains generated SQL clauses, discovers statistical insights with `pandas`, flags statistical outliers (`IQR`, `Z-score`, `Modified Z-score`) with non-error/non-fraud disclaimers, and automatically renders interactive Altair charts (grouped line, bar, pie, scatter, histogram) alongside query tables with chart-type switching, legends, tooltips, and category filtering.
9. **SQL Execution Agent** ([execution_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/execution_agent.py)): Revalidates the exact SQL shown to the user, requires explicit approval, and returns at most 500 rows with a truncation flag.
10. **Response Agent** ([response_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/response_agent.py)): Returns SQL, plain-English clarifications with selectable options, explanation, status, execution results, recommendations, and sanitized traces; execution permission is recorded only after the user-approved execution succeeds.
11. **Proactive Query Recommendation Engine** ([recommendation_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/recommendation_agent.py)): Inspects live tables, columns, data types, and foreign keys to generate categorized analytical suggestions (`sales`, `customers`, `finance`, `inventory`, `employee_information`, `other`), updates suggestions after query results or schema changes, avoids duplicates, and enforces a configurable recommendation limit.
12. **Intelligent Conversation Memory** ([conversation_store.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/memory/conversation_store.py), [memory_manager.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/memory/memory_manager.py)):
    - Assigns a unique `conversation_id` to every conversation and persists questions, assistant responses, generated SQL, execution statuses, timestamps, and compact result metadata/summaries in SQLite (`data/processed/conversation_memory.db`).
    - Isolates memory strictly per `(user_id, connection_key)` so users and database connections never mix.
    - Combines short-term active turns with long-term cross-session retrieval and rolling compaction/pruning, supporting **New**, **Resume**, **Rename**, **Delete**, and **Prune Outdated Context** in the Streamlit sidebar.

### Supported Prompt Categories (Transformer vs LLM / Ollama)

| Prompt Category | Custom PyTorch Transformer (Independent) | External LLM / Ollama |
|---|---|---|
| Single-table `SELECT`, `DISTINCT`, column projections | Supported | Supported |
| Filters (`=`, `<>`, `>`, `<`, `>=`, `<=`, `BETWEEN`, `IN`, `LIKE`, `IS NULL`, `AND`/`OR`) | Supported | Supported |
| Aggregates (`COUNT`, `AVG`, `SUM`, `MAX`, `MIN`), `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT` | Supported | Supported |
| 2-table `INNER JOIN` & scalar / `IN` subqueries | Supported | Supported |
| `INSERT`, conditional `UPDATE`, conditional `DELETE`, simple DDL | Supported | Supported |
| Conversational follow-ups (table/filter carryover) | Supported via Schema/Context | Supported |
| Complex multi-CTE, window functions, 3+ table joins | Requires LLM / Ollama | Supported |
| Trained database concepts & SQL/result explanations | Supported (no SQL executed) | Supported |

For positional inserts, provide comma-separated values in the table's column order, for example `insert values into students (Charlie, 30, male)`. The app uses live column types to check the values and may omit auto-generated or defaulted columns when the mapping is unambiguous. If the values cannot be mapped safely, name the columns explicitly.

Independent Transformer evaluation (`python main.py evaluate`) tests **only** the local PyTorch Transformer on unseen validation SQL schemas and held-out database-concept prompts ([val.jsonl](file:///c:/nl_sql%20query/NL_SQL_GENAI/data/raw/val.jsonl)), with no LLM, Ollama, or rules fallback. SQL and database-Q&A metrics are reported separately.

The app validates generated SQL against the active database schema and shows it for review before execution. Read-only queries require a separate approval click and return at most 500 rows; the UI reports when additional rows were omitted. Writes are disabled by default and must first be enabled in the sidebar; generated changes then require preview and confirmation, with an additional confirmation for destructive schema changes. Conditional deletes support simple comparisons joined with `AND`; the app only enables applying a delete when exactly one row matches.

## Optional Ollama Setup (Local)

Ollama is optional. The trained PyTorch model continues to work without it. To add local Ollama generation on Windows:

1. Install Ollama for Windows and make sure its service is running. In PowerShell, download the model used by the project (this may take a while and requires sufficient disk space):

   ```powershell
   ollama pull llama3.1:latest
   ollama list
   ```

   Ollama normally starts its local service with the desktop app. If it is not running, start it with `ollama serve`.

2. Verify the local API responds:

   ```powershell
   Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags"
   ```

3. From `C:\nl_sql query\NL_SQL_GENAI`, optionally set the model and host in the same PowerShell window you will use to launch the app:

   ```powershell
   $env:OLLAMA_HOST = "http://127.0.0.1:11434"
   $env:OLLAMA_MODEL = "llama3.1:latest"
   & "..\venv\Scripts\python.exe" main.py app
   ```

   Alternatively, launch the app without environment variables. When `llama3.1:latest` is installed and the Ollama API is reachable, the app auto-detects it; otherwise, enter/select the Ollama host and model in the sidebar.

4. In the sidebar, select **External LLM (Gemini / OpenAI / Ollama)** and **Ollama (Local)** to require Ollama for generation. Or keep **Auto (Transformer -> Ollama/LLM -> Rules)** to allow automatic fallback. To explicitly use only the trained model, select **Local PyTorch Transformer (Offline)**.

5. In **Ask AI (NL -> SQL)**, enter a natural-language request and click **Generate SQL**. Review the validated statement, then click **Approve & run displayed SQL**. Write statements require an additional preview and confirmation before changes are applied.

## Optional External LLM Configuration

You can configure a provider in the Streamlit sidebar (session-only) or via environment variables before launching:

- **Google Gemini**: `$env:GEMINI_API_KEY = "..."` (optional `$env:GEMINI_MODEL = "gemini-2.5-flash"`)
- **OpenAI / OpenRouter / Local vLLM**: `$env:OPENAI_API_KEY = "..."`, `$env:OPENAI_BASE_URL = "..."`, `$env:OPENAI_MODEL = "..."`
- **Groq**: `$env:GROQ_API_KEY = "..."`, optional `$env:GROQ_BASE_URL = "https://api.groq.com/openai/v1"`, and `$env:GROQ_MODEL = "..."` (for example `llama-3.3-70b-versatile`)
- **Local Ollama**: follow the steps above, or set `$env:OLLAMA_MODEL = "llama3.1:latest"` and optionally `$env:OLLAMA_HOST = "http://127.0.0.1:11434"`

## Optional MySQL Setup

Configure environment variables in the same PowerShell session before launching:

- `MYSQL_HOST` (defaults to `127.0.0.1`)
- `MYSQL_PORT` (defaults to `3306`)
- `MYSQL_DATABASE`
- `MYSQL_USER`
- `MYSQL_PASSWORD`

Then run `& "..\venv\Scripts\python.exe" main.py setup-mysql` to seed the demo `products` table.

---

## AI Input Understanding Agent

The **AI Input Understanding Agent** (`agents/input_understanding_agent.py`) is a dedicated preprocessing layer that normalizes user natural-language input into a structured, schema-verified representation before sending it to the SQL generation pipeline. This agent:

- **Understands informal, ungrammatical, and typo-ridden input** (e.g., "chagne the deparment to sales for empoyee 6")
- **Handles diverse phrasings** of the same request (e.g., "change department to aids whose id=6", "set employee number 6 department as sales", "make the department of employee 6 sales")
- **Separates assignments from conditions** for UPDATE/INSERT/DELETE operations (never confuses the value being set with the WHERE filter value)
- **Grounds all table/column references against the live database schema** — never invents identifiers
- **Detects ambiguities** (missing WHERE clause, vague filters, undefined time periods, multi-table/column ambiguity) and requests clarification instead of guessing
- **Leverages conversation history** to resolve follow-up questions ("what about last month?", "show the same for Chennai")
- **Provides configurable LLM provider** (Gemini, OpenAI/Groq/Ollama, or local Ollama) independent of the SQL generation engine
- **Falls back gracefully** to deterministic schema matching if the LLM is unavailable or fails

### Structured Output Format

The agent produces an `InputUnderstandingResult` dataclass with these fields:

| Field | Description |
|---|---|
| `original_question` | User's raw input |
| `normalized_question` | Clear, grammatical, schema-accurate instruction for the SQL generator |
| `intent` | `text_to_sql`, `follow_up`, `sql_explanation`, `general_question`, `ambiguous`, `unsupported` |
| `operation` | `SELECT`, `INSERT`, `UPDATE`, `DELETE`, `CREATE_TABLE`, `ALTER_TABLE`, `DROP_TABLE`, `GENERAL`, `EXPLAIN`, `UNKNOWN` |
| `tables` | Verified target table names |
| `columns` | Verified column names |
| `assignments` | `{column: value}` map for UPDATE/INSERT SET clauses |
| `conditions` | `[{column, operator, value}]` list for WHERE clauses |
| `joins` | Join relationships |
| `group_by`, `order_by`, `aggregations`, `limit` | Query structure |
| `is_ambiguous` | `true` if essential information is missing |
| `ambiguities` | List of detected ambiguity descriptions |
| `missing_information` | List of missing required information |
| `clarification_question` | Specific question to ask the user |
| `confidence` | Float 0.0–1.0 indicating understanding confidence |
| `schema_references` | Detailed grounding status for every table/column/assignment/condition |
| `conversation_context_used` | Whether conversation history influenced the result |
| `value_types` | Inferred type for each value (`string`, `number`, `date`, `boolean`) |
| `structured_instruction` | Compact pipe-delimited string passed to the Transformer |

### Configuration

In the Streamlit sidebar under **AI Input Understanding Settings**:

- **Enable AI Input Understanding**: Toggle the agent on/off
- **Preprocessing Provider**: Choose `Use main External LLM / Auto-detect`, `Gemini`, `OpenAI / Compatible`, or `Ollama (Local)`
- Provider-specific API keys/models can be entered (session-only, never persisted)

The preprocessing LLM is configured independently from the SQL generation engine, allowing different models/providers for understanding vs. generation.

### Streamlit UI Integration

In the **Ask AI** tab, after generating SQL, expand the **AI Input Understanding** section to see:

- Original vs. normalized question
- Detected intent and SQL operation
- Verified tables, columns, assignments, and conditions
- Confidence score with visual indicator (🟢 ≥ 0.8, 🟡 ≥ 0.5, 🔴 < 0.5)
- **View Understanding Details** expander with:
  - Schema grounding status (✅ verified, ⚠️ partial, ❌ unmatched)
  - Value types for all assignments/conditions
  - Conversation context usage
  - Full structured instruction and JSON representation

### Testing

Run the dedicated test suite:

```powershell
& "..\venv\Scripts\python.exe" -m pytest tests/test_input_understanding_agent.py -v
```

Tests cover all 10 example cases from the requirements plus variations with typos, informal language, and different word orders.
