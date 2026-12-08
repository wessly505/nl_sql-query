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

1. **Intent Detection Agent** ([intent_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/intent_agent.py)): Classifies prompts into `text_to_sql`, `follow_up`, `sql_explanation`, `general_question`, `ambiguous`, or `unsupported`.
2. **Database Schema Agent** ([schema_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/schema_agent.py)): Dynamically inspects live SQLite/MySQL tables, primary keys, foreign keys, and follow-up table context without inventing identifiers.
3. **Conversation Context Manager** ([context_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/context_agent.py)): Resolves follow-ups using the last executed SQL, its filters, and result metadata.
4. **SQL Generation Agent** ([generation_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/generation_agent.py)): Generates SQL according to the active mode, or answers general questions without SQL.
5. **SQL Validation Agent** ([validation_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/validation_agent.py)): Enforces dialect, schema, and read/write safety checks (never bypassed).
6. **SQL Correction Agent** ([correction_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/correction_agent.py)): Performs bounded, revalidated repairs when SQL fails validation.
7. **SQL Explanation Agent** ([explanation_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/explanation_agent.py)): Explains generated SQL clauses and returned result metadata.
8. **SQL Execution Agent** ([execution_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/execution_agent.py)): Revalidates the exact SQL shown to the user, requires explicit approval, and returns at most 500 rows with a truncation flag.
9. **Response Agent** ([response_agent.py](file:///c:/nl_sql%20query/NL_SQL_GENAI/agents/response_agent.py)): Returns SQL, explanation, status, execution results, and sanitized traces; execution permission is recorded only after the user-approved execution succeeds.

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

1. Install Ollama for Windows and make sure its service is running. In PowerShell, download a code-capable model (this may take a while and requires sufficient disk space):

   ```powershell
   ollama pull qwen2.5-coder:7b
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
   $env:OLLAMA_MODEL = "qwen2.5-coder:7b"
   & "..\venv\Scripts\python.exe" main.py app
   ```

   Alternatively, launch the app without environment variables and enter/select the Ollama host and installed model in the sidebar. The app can discover installed models when the Ollama API is reachable.

4. In the sidebar, select **External LLM (Gemini / OpenAI / Ollama)** and **Ollama (Local)** to require Ollama for generation. Or keep **Auto (Transformer -> Ollama/LLM -> Rules)** to allow automatic fallback. To explicitly use only the trained model, select **Local PyTorch Transformer (Offline)**.

5. In **Ask AI (NL -> SQL)**, enter a natural-language request and click **Generate SQL**. Review the validated statement, then click **Approve & run displayed SQL**. Write statements require an additional preview and confirmation before changes are applied.

## Optional External LLM Configuration

You can configure a provider in the Streamlit sidebar (session-only) or via environment variables before launching:

- **Google Gemini**: `$env:GEMINI_API_KEY = "..."` (optional `$env:GEMINI_MODEL = "gemini-2.5-flash"`)
- **OpenAI / Groq / OpenRouter / Local vLLM**: `$env:OPENAI_API_KEY = "..."`, `$env:OPENAI_BASE_URL = "..."`, `$env:OPENAI_MODEL = "..."`
- **Local Ollama**: follow the steps above, or set `$env:OLLAMA_MODEL = "qwen2.5-coder:7b"` and optionally `$env:OLLAMA_HOST = "http://127.0.0.1:11434"`

## Optional MySQL Setup

Configure environment variables in the same PowerShell session before launching:

- `MYSQL_HOST` (defaults to `127.0.0.1`)
- `MYSQL_PORT` (defaults to `3306`)
- `MYSQL_DATABASE`
- `MYSQL_USER`
- `MYSQL_PASSWORD`

Then run `& "..\venv\Scripts\python.exe" main.py setup-mysql` to seed the demo `products` table.
