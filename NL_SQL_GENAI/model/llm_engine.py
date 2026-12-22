import json
import os
import re
import urllib.error
import urllib.request


DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1:latest",
}
OLLAMA_REQUEST_TIMEOUT_SECONDS = 60


def detect_llm_config():
    """Auto-detect an available LLM provider from environment or local Ollama."""
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gemini_key:
        return {
            "provider": "gemini",
            "api_key": gemini_key,
            "model": os.environ.get("GEMINI_MODEL", DEFAULT_MODELS["gemini"]),
        }

    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        return {
            "provider": "groq",
            "api_key": groq_key,
            "base_url": os.environ.get(
                "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
            ),
            "model": os.environ.get("GROQ_MODEL", DEFAULT_MODELS["groq"]),
        }

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        return {
            "provider": "openai",
            "api_key": openai_key,
            "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            "model": os.environ.get("OPENAI_MODEL", DEFAULT_MODELS["openai"]),
        }

    ollama_model = os.environ.get("OLLAMA_MODEL")
    ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    if ollama_model:
        return {
            "provider": "ollama",
            "base_url": ollama_host,
            "model": ollama_model,
        }

    if DEFAULT_MODELS["ollama"] in list_ollama_models(ollama_host):
        return {
            "provider": "ollama",
            "base_url": ollama_host,
            "model": DEFAULT_MODELS["ollama"],
        }

    return None


def list_ollama_models(base_url="http://127.0.0.1:11434", timeout=1.5):
    """Return locally available Ollama model names, or an empty list if unreachable."""
    url = base_url.rstrip("/") + "/api/tags"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
            return [m.get("name") for m in payload.get("models", []) if m.get("name")]
    except Exception:
        return []


def _http_post_json(url, body, headers=None, timeout=45):
    data = json.dumps(body).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    request = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API HTTP {exc.code}: {detail[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM connection failed: {exc.reason}") from exc


def _call_chat_llm(system_prompt, user_prompt, llm_config):
    if not llm_config or not llm_config.get("provider"):
        raise ValueError("No LLM provider configuration supplied.")

    provider = llm_config["provider"].lower()
    model = llm_config.get("model") or DEFAULT_MODELS.get(provider, "")

    if provider == "gemini":
        api_key = llm_config.get("api_key", "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for Gemini.")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        data = _http_post_json(url, payload)
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts)

    if provider in {"openai", "groq"}:
        api_key = llm_config.get("api_key", "").strip()
        base_url = (llm_config.get("base_url") or "https://api.openai.com/v1").rstrip("/")
        if not api_key and "127.0.0.1" not in base_url and "localhost" not in base_url:
            key_name = "GROQ_API_KEY" if provider == "groq" else "OPENAI_API_KEY"
            raise ValueError(f"{key_name} is required for {provider.title()}.")
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_post_json(f"{base_url}/chat/completions", payload, headers=headers)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("OpenAI-compatible API returned no choices.")
        return choices[0].get("message", {}).get("content", "")

    if provider == "ollama":
        base_url = (llm_config.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
        payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = _http_post_json(
            f"{base_url}/api/chat",
            payload,
            timeout=OLLAMA_REQUEST_TIMEOUT_SECONDS,
        )
        return data.get("message", {}).get("content", "")

    raise ValueError(f"Unsupported LLM provider: {provider}")


def _extract_sql_and_explanation(raw_text):
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM returned an empty response.")

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and parsed.get("sql"):
            sql = str(parsed["sql"]).strip()
            sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
            return sql.rstrip(";").strip(), str(parsed.get("explanation", "")).strip()
    except json.JSONDecodeError:
        pass

    sql_fence = re.search(r"```(?:sql)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if sql_fence:
        sql = sql_fence.group(1).strip().rstrip(";").strip()
        return sql, ""

    sql_line = re.search(
        r"((?:WITH|SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\b[\s\S]+)",
        text,
        re.IGNORECASE,
    )
    if sql_line:
        sql = sql_line.group(1).strip().rstrip(";").strip()
        return sql, ""

    raise ValueError("Could not extract a valid SQL statement from LLM output.")


def _format_basic_schema(schema):
    return "\n".join(
        f"CREATE TABLE `{table}` ({', '.join(f'`{col}`' for col in cols)});"
        for table, cols in schema.items()
    )


def generate_sql_with_llm(
    question,
    schema,
    llm_config,
    dialect="MySQL",
    rich_schema=None,
    history=None,
    validator=None,
    max_repairs=2,
    memory_context_text=None,
):
    """Generate schema-grounded SQL using an LLM with automatic error self-correction."""
    schema_block = rich_schema or _format_basic_schema(schema)
    system_prompt = (
        f"You are an expert {dialect} NL-to-SQL generator.\n"
        "Convert the user's request into ONE exact, valid SQL statement using ONLY "
        "tables and columns present in the provided schema.\n"
        "Rules:\n"
        "- Return ONLY JSON with keys: \"sql\" (string) and \"explanation\" (concise 1-sentence summary).\n"
        "- Produce exactly ONE SQL statement (no semicolons separating multiple statements).\n"
        "- Use backticks `` around table and column names when helpful.\n"
        "- For read requests, prefer explicit column names, JOINs on foreign/matching keys, "
        "and sensible aliases.\n"
        "- For UPDATE or DELETE, always include an explicit WHERE clause.\n"
        "- Never invent columns or tables not in the schema (unless executing a CREATE TABLE).\n"
    )

    history_lines = []
    if history:
        for turn in history[-6:]:
            q_prev = turn.get("question", "").strip()
            s_prev = turn.get("sql", "").strip()
            if q_prev and s_prev:
                entry_line = f"Previous Q: {q_prev}\nPrevious SQL: {s_prev}"
                if turn.get("result_summary"):
                    entry_line += f"\nResult Summary: {turn['result_summary']}"
                history_lines.append(entry_line)
    history_block = "\n\n".join(history_lines)

    memory_block = (memory_context_text or "").strip()

    base_user_prompt = (
        f"Target SQL Dialect: {dialect}\n\n"
        f"Database Schema:\n{schema_block}\n\n"
        + (f"{memory_block}\n\n" if memory_block else "")
        + (f"Recent Conversation:\n{history_block}\n\n" if history_block else "")
        + f"User Request: {question}"
    )

    last_error = None
    last_sql = None
    current_prompt = base_user_prompt

    for attempt in range(1, max_repairs + 2):
        raw_reply = _call_chat_llm(system_prompt, current_prompt, llm_config)
        sql, explanation = _extract_sql_and_explanation(raw_reply)
        last_sql = sql

        if validator is None:
            return {
                "sql": sql,
                "explanation": explanation,
                "attempts": attempt,
                "provider": llm_config.get("provider"),
                "model": llm_config.get("model") or DEFAULT_MODELS.get(llm_config.get("provider")),
            }

        try:
            validator(sql)
            return {
                "sql": sql,
                "explanation": explanation,
                "attempts": attempt,
                "provider": llm_config.get("provider"),
                "model": llm_config.get("model") or DEFAULT_MODELS.get(llm_config.get("provider")),
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt > max_repairs:
                break
            current_prompt = (
                f"{base_user_prompt}\n\n"
                f"Your previous SQL failed validation:\n{last_sql}\n"
                f"Error: {last_error}\n"
                "Fix the SQL so it adheres strictly to the schema and dialect, and return JSON again."
            )

    raise ValueError(f"LLM failed SQL validation after repair attempts: {last_error}")


def summarize_results_with_llm(question, sql, columns, rows, llm_config, max_rows=15):
    """Generate a concise natural-language summary of SQL query results."""
    preview_rows = rows[:max_rows]
    system_prompt = (
        "You summarize SQL query results clearly and concisely in 1-3 sentences. "
        "Only state numbers and facts present in the provided rows."
    )
    user_prompt = (
        f"Question: {question}\n"
        f"SQL: {sql}\n"
        f"Total Rows Returned: {len(rows)}\n"
        f"Columns: {columns}\n"
        f"Sample Rows: {preview_rows}\n\n"
        "Return JSON: {\"summary\": \"...\"}"
    )
    raw = _call_chat_llm(system_prompt, user_prompt, llm_config)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    parsed = json.loads(cleaned)
    summary = parsed.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("The LLM returned no result summary.")
    return summary.strip()
