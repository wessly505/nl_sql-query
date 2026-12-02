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

## Choose a SQL Generation Engine

In the app sidebar, choose **SQL Generation Mode**:

- **Local PyTorch Transformer (Offline)** uses `saved_model.pt`; no external LLM or network connection is needed. Run `main.py train` first only if the model files are missing or you want to retrain.
- **External LLM** uses only the selected provider. Choose Ollama in **External LLM Provider** to generate through Ollama.
- **Auto (LLM -> Rules -> Local Neural)** tries a configured external LLM first, then deterministic schema rules, then the local Transformer. If you configure Ollama, it is the external LLM used by Auto mode.
- **Deterministic Schema Rules** uses rule-based generation without either model.

The app validates generated SQL against the active database schema. Read-only queries can be run for results; data or schema changes are shown for review and require confirmation before they are applied.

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

4. In the sidebar, select **External LLM (Gemini / OpenAI / Ollama)** and **Ollama (Local)** to require Ollama for generation. Or keep **Auto (LLM -> Rules -> Local Neural)** to allow automatic fallback if Ollama is unavailable. To explicitly use only the trained model, select **Local PyTorch Transformer (Offline)**.

5. In **Ask AI (NL -> SQL)**, enter a natural-language request and click **Generate & Execute SQL**. The result shows which engine generated the SQL. Review generated write statements before confirming any change.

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
