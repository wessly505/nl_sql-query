import json
import os
import sys
import uuid
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import AgentConfig, AgentOrchestrator
from database.adapter import DatabaseAdapter
from database.sql_safety import is_read_only_select, parse_generated_write
from model.llm_engine import DEFAULT_MODELS, list_ollama_models
from model.query_generator import generate_sql_detailed
from model.transformer import Transformer
from tokenizer.custom_tokenizer import CustomTokenizer


MODEL_PATH = ROOT / "saved_model.pt"
TOKENIZER_PATH = ROOT / "data" / "processed" / "vocab.json"
TRAINING_METRICS_PATH = ROOT / "data" / "processed" / "training_metrics.json"
EVAL_REPORT_PATH = ROOT / "data" / "processed" / "eval_report.json"
OMIT_VALUE = object()


def parse_editor_value(raw_value, column, use_default=False):
    if raw_value == "":
        if use_default and column["default"] is not None:
            return OMIT_VALUE
        if column["nullable"]:
            return None
        raise ValueError(f"{column['name']} is required.")

    data_type = column["data_type"]
    if data_type in {"tinyint", "smallint", "mediumint", "int", "integer", "bigint"}:
        return int(raw_value)
    if data_type in {"decimal", "numeric"}:
        return Decimal(raw_value)
    if data_type in {"float", "double", "real"}:
        return float(raw_value)
    if data_type == "date":
        return date.fromisoformat(raw_value)
    if data_type in {"datetime", "timestamp"}:
        return datetime.fromisoformat(raw_value)
    return raw_value


def _starts_with_sql_keyword(statement):
    words = statement.lstrip().split(maxsplit=1)
    return bool(
        words
        and words[0].upper()
        in {"SELECT", "WITH", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP"}
    )


def _clear_pending_edited_write():
    st.session_state.pop("pending_edited_write_sql", None)
    st.session_state.pop("pending_edited_write_id", None)
    st.session_state.pop("last_query_execution", None)


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CustomTokenizer()
    tokenizer.load(TOKENIZER_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model = Transformer(vocab_size=checkpoint["vocab_size"], **checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer, device, checkpoint


def _build_llm_config_from_sidebar():
    st.sidebar.subheader("GenAI Engine")
    engine_label = st.sidebar.selectbox(
        "SQL Generation Mode",
        options=[
            "Auto (Transformer -> Ollama/LLM -> Rules)",
            "Local PyTorch Transformer (Offline)",
            "External LLM (Gemini / OpenAI / Ollama)",
            "Deterministic Schema Rules",
        ],
        index=0,
    )
    mode_map = {
        "Auto (Transformer -> Ollama/LLM -> Rules)": "auto",
        "Local PyTorch Transformer (Offline)": "neural",
        "External LLM (Gemini / OpenAI / Ollama)": "llm",
        "Deterministic Schema Rules": "rules",
    }
    mode = mode_map[engine_label]

    provider_choice = st.sidebar.selectbox(
        "External LLM Provider",
        options=["Auto-detect from environment", "Gemini", "OpenAI / Compatible", "Ollama (Local)"],
        index=0,
    )

    llm_config = None
    if provider_choice == "Gemini":
        api_key = st.sidebar.text_input(
            "Gemini API Key",
            value=os.environ.get("GEMINI_API_KEY", ""),
            type="password",
            help="Stored in session only, never written to files.",
        )
        model_name = st.sidebar.text_input("Gemini Model", value=DEFAULT_MODELS["gemini"])
        if api_key.strip():
            llm_config = {"provider": "gemini", "api_key": api_key.strip(), "model": model_name.strip()}

    elif provider_choice == "OpenAI / Compatible":
        base_url = st.sidebar.text_input(
            "API Base URL",
            value=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            help="Supports OpenAI, Groq, OpenRouter, LM Studio, or vLLM.",
        )
        api_key = st.sidebar.text_input(
            "API Key",
            value=os.environ.get("OPENAI_API_KEY", ""),
            type="password",
        )
        model_name = st.sidebar.text_input(
            "Model Name",
            value=os.environ.get("OPENAI_MODEL", DEFAULT_MODELS["openai"]),
        )
        if model_name.strip() and (api_key.strip() or "127.0.0.1" in base_url or "localhost" in base_url):
            llm_config = {
                "provider": "openai",
                "base_url": base_url.strip(),
                "api_key": api_key.strip(),
                "model": model_name.strip(),
            }

    elif provider_choice == "Ollama (Local)":
        ollama_host = st.sidebar.text_input(
            "Ollama URL",
            value=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        )
        detected_models = list_ollama_models(ollama_host)
        if detected_models:
            model_name = st.sidebar.selectbox("Ollama Model", options=detected_models)
        else:
            model_name = st.sidebar.text_input(
                "Ollama Model",
                value=os.environ.get("OLLAMA_MODEL", DEFAULT_MODELS["ollama"]),
                help="Start Ollama locally to auto-discover installed models.",
            )
        if model_name.strip():
            llm_config = {
                "provider": "ollama",
                "base_url": ollama_host.strip(),
                "model": model_name.strip(),
            }

    return mode, llm_config


def _select_database_adapter():
    st.sidebar.subheader("Database Connection")
    mysql_configured = bool(
        os.environ.get("MYSQL_DATABASE")
        and os.environ.get("MYSQL_USER")
        and os.environ.get("MYSQL_PASSWORD") is not None
    )
    default_idx = 1 if mysql_configured else 0
    backend_label = st.sidebar.radio(
        "Active Database",
        options=["SQLite (Built-in Demo)", "MySQL (Live Server)"],
        index=default_idx,
    )
    backend = "sqlite" if backend_label.startswith("SQLite") else "mysql"

    if backend == "mysql":
        with st.sidebar.expander("MySQL Workbench Connection", expanded=not mysql_configured):
            host = st.text_input("Host", value=os.environ.get("MYSQL_HOST", "127.0.0.1"), key="mysql_ui_host")
            port = st.text_input("Port", value=os.environ.get("MYSQL_PORT", "3306"), key="mysql_ui_port")
            database = st.text_input("Database / Schema", value=os.environ.get("MYSQL_DATABASE", ""), key="mysql_ui_db", placeholder="e.g. nl_sql_genai")
            user = st.text_input("User", value=os.environ.get("MYSQL_USER", "root"), key="mysql_ui_user")
            password = st.text_input("Password", value=os.environ.get("MYSQL_PASSWORD", ""), type="password", key="mysql_ui_pass")
            if st.button("Apply MySQL Settings", key="apply_mysql_settings", width="stretch"):
                if not database.strip() or not user.strip():
                    st.error("Enter both Database / Schema and User.")
                else:
                    os.environ["MYSQL_HOST"] = host.strip() or "127.0.0.1"
                    os.environ["MYSQL_PORT"] = port.strip() or "3306"
                    os.environ["MYSQL_DATABASE"] = database.strip()
                    os.environ["MYSQL_USER"] = user.strip()
                    os.environ["MYSQL_PASSWORD"] = password
                    st.rerun()

        if not (os.environ.get("MYSQL_DATABASE") and os.environ.get("MYSQL_USER")):
            st.sidebar.warning(
                "Enter your MySQL Workbench schema, user, and password above and click Apply."
            )
    return DatabaseAdapter(backend=backend)


def _render_schema_explorer(adapter):
    st.sidebar.divider()
    st.sidebar.subheader("Schema Explorer")
    try:
        metadata = adapter.get_table_metadata()
        fks = adapter.get_foreign_keys()
        if not metadata:
            st.sidebar.info("No tables found in this database.")
            return metadata
        for table, cols in metadata.items():
            with st.sidebar.expander(f"{table} ({len(cols)} cols)", expanded=False):
                for col in cols:
                    badge = " [PK]" if col["key"] == "PRI" else ""
                    st.caption(f"`{col['name']}`: {col['data_type']}{badge}")
        if fks:
            with st.sidebar.expander("Relationships (FKs)", expanded=False):
                for fk in fks:
                    st.caption(
                        f"`{fk['from_table']}.{fk['from_column']}` -> "
                        f"`{fk['to_table']}.{fk['to_column']}`"
                    )
        return metadata
    except Exception as exc:
        st.sidebar.error(f"Schema unavailable: {exc}")
        return {}


def _render_query_results(sql_query, execution_result, summary=None):
    columns = execution_result.columns
    results = execution_result.rows
    st.subheader("Query Results")

    if not columns:
        st.info("Query executed with no columns returned.")
        return

    if execution_result.summary_error:
        st.warning(
            f"Result interpretation unavailable: {execution_result.summary_error}"
        )

    dataframe = pd.DataFrame(results, columns=columns)
    for column in dataframe.columns:
        if dataframe[column].dtype == "object":
            numeric_values = pd.to_numeric(dataframe[column], errors="coerce")
            if numeric_values.notna().all():
                dataframe[column] = numeric_values

    if len(dataframe) == 1 and len(dataframe.columns) == 1:
        col_name = dataframe.columns[0]
        st.metric(label=col_name.replace("_", " ").title(), value=str(dataframe.iloc[0, 0]))
    else:
        st.dataframe(dataframe, width="stretch")

    categorical_columns = dataframe.select_dtypes(exclude="number").columns
    numeric_columns = dataframe.select_dtypes(include="number").columns
    if not dataframe.empty and len(categorical_columns) == 1 and len(numeric_columns) == 1 and len(dataframe) > 1:
        st.subheader("Visualization")
        st.bar_chart(dataframe, x=categorical_columns[0], y=numeric_columns[0])

    result_summary = summary or execution_result.summary
    if result_summary:
        st.info(f"**Result interpretation:** {result_summary}")

    if execution_result.truncated:
        st.warning(
            f"Showing the first {execution_result.row_limit} rows. Additional rows were omitted."
        )

    col_dl, col_count = st.columns([1, 3])
    with col_dl:
        st.download_button(
            "Download CSV",
            data=dataframe.to_csv(index=False).encode("utf-8"),
            file_name="query_results.csv",
            mime="text/csv",
        )
    with col_count:
        st.success(f"{len(results)} row(s) retrieved.")
    st.session_state["last_result_meta"] = {
        "row_count": len(results),
        "columns": list(columns),
        "sql": sql_query,
        "truncated": execution_result.truncated,
        "row_limit": execution_result.row_limit,
    }


def _render_agent_trace(agent_trace):
    if not agent_trace:
        return
    with st.expander(f"Agent Pipeline Trace ({len(agent_trace)} steps)", expanded=False):
        rows = [
            {
                "Agent": entry.agent,
                "Status": entry.status,
                "Time (ms)": entry.duration_ms,
                "Detail": entry.detail,
            }
            for entry in agent_trace
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch")


def _render_write_preview_and_apply(
    adapter,
    write_sql,
    key_prefix,
    write_enabled=False,
    state_sql_key=None,
    state_id_key=None,
    response=None,
):
    """Preview affected rows/DDL impact for a validated write statement and allow confirmation."""
    try:
        current_schema = adapter.get_schema()
        write_operation, matched_rows = adapter.preview_generated_write(write_sql, current_schema)
    except Exception as error:
        st.error(f"This draft cannot be applied safely: {error}")
        if state_sql_key and st.button("Discard draft", key=f"discard_{key_prefix}"):
            st.session_state.pop(state_sql_key, None)
            if state_id_key:
                st.session_state.pop(state_id_key, None)
        return

    operation = write_operation["operation"]
    draft_id = (
        st.session_state.setdefault(state_id_key, uuid.uuid4().hex)
        if state_id_key
        else key_prefix
    )
    schema_operations = {"CREATE_TABLE", "DROP_TABLE", "ADD_COLUMN", "DROP_COLUMN", "RENAME_COLUMN"}
    is_schema_operation = operation in schema_operations
    destructive_confirmed = True

    if operation in {"UPDATE", "DELETE"}:
        st.warning(f"This {operation.lower()} matches {matched_rows} row(s).")
    elif is_schema_operation:
        st.warning(
            f"This will apply {operation.lower().replace('_', ' ')} on `{write_operation['table']}`."
        )
        if operation in {"DROP_TABLE", "DROP_COLUMN"}:
            destructive_confirmed = st.checkbox(
                "I understand this permanently deletes a table or column.",
                key=f"confirm_schema_delete_{key_prefix}_{draft_id}",
            )
    else:
        st.warning("This will insert one new row.")

    if not write_enabled:
        st.info("Write operations are disabled. Enable them in the sidebar to apply this draft.")

    if st.button(
        "Confirm and apply change",
        type="primary",
        key=f"confirm_write_{key_prefix}",
        disabled=(
            not write_enabled
            or (operation == "UPDATE" and matched_rows == 0)
            or (operation == "DELETE" and matched_rows != 1)
            or (is_schema_operation and not destructive_confirmed)
        ),
    ):
        try:
            affected = AgentOrchestrator().execute_write(
                write_sql,
                adapter,
                approved=True,
                write_enabled=write_enabled,
                destructive_confirmed=destructive_confirmed,
                response=response,
                config=AgentConfig(timeout_seconds=45.0),
            )
            if state_sql_key:
                st.session_state.pop(state_sql_key, None)
            if state_id_key:
                st.session_state.pop(state_id_key, None)
            last_generated = st.session_state.get("last_generated_result", {})
            matches_ask_response = (
                key_prefix == "ask_ai_write"
                and write_sql == last_generated.get("sql")
            )
            st.session_state["query_history"].append({
                "question": (
                    last_generated.get("question", "Confirmed database change")
                    if matches_ask_response
                    else "Confirmed database change"
                ),
                "sql": write_sql,
                "engine": (
                    last_generated.get("engine", "SQLExecutionAgent")
                    if matches_ask_response
                    else st.session_state.get("pending_write_engine", "SQLExecutionAgent")
                ),
                "affected_rows": affected,
            })
            st.session_state["last_result_meta"] = None
            if is_schema_operation:
                st.success("Applied the schema operation.")
            else:
                st.success(f"Applied change to {affected} row(s).")
        except Exception as error:
            st.error(f"Unable to apply the change: {error}")


st.set_page_config(
    page_title="NL-to-SQL GenAI Studio",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 NL-to-SQL GenAI Studio")
st.caption(
    "Schema-grounded Natural Language to SQL across SQLite & MySQL, combining "
    "LLM self-correction, a schema-conditioned PyTorch Transformer, and safe execution."
)

adapter = _select_database_adapter()
write_enabled = st.sidebar.checkbox(
    "Enable write operations",
    value=False,
    key="write_operations_enabled",
    help="Disabled by default. Enabling still requires per-operation confirmation.",
)
mode, llm_config = _build_llm_config_from_sidebar()
table_metadata = _render_schema_explorer(adapter)

model = tokenizer = device = checkpoint_meta = None
if MODEL_PATH.exists() and TOKENIZER_PATH.exists():
    try:
        model, tokenizer, device, checkpoint_meta = load_model()
        st.sidebar.success("Local Transformer loaded")
    except Exception as error:
        st.sidebar.warning(f"Local Transformer failed to load: {error}")
else:
    st.sidebar.info("Run `python main.py train` to enable the local Transformer.")

if "query_history" not in st.session_state:
    st.session_state["query_history"] = []
if "nl_question_input" not in st.session_state:
    st.session_state["nl_question_input"] = ""

tab_ask, tab_studio, tab_lab = st.tabs([
    "Ask AI (NL -> SQL)",
    "Data & Schema Studio",
    "Model & Evaluation Lab",
])

with tab_ask:
    st.markdown("**Quick Prompts**")
    sample_prompts = [
        "Show all employees",
        "Find employees whose salary > 50000 or age < 26",
        "Find the number of employees in each department",
        "Show top 5 products with the highest sales",
        "Show customers name and orders amount",
    ]
    btn_cols = st.columns(len(sample_prompts))
    for idx, prompt_text in enumerate(sample_prompts):
        if btn_cols[idx].button(prompt_text, key=f"sample_{idx}", width="stretch"):
            st.session_state["nl_question_input"] = prompt_text

    question = st.text_area(
        "Ask a question in plain English",
        key="nl_question_input",
        placeholder="Example: Show total sales per category in products ordered by total_value desc",
        height=90,
    )

    col_run, col_clear = st.columns([2, 1])
    run_clicked = col_run.button("Generate SQL", type="primary", width="stretch")
    if col_clear.button("Clear Conversation History", width="stretch"):
        _clear_pending_edited_write()
        st.session_state["query_history"] = []
        st.session_state.pop("last_generated_result", None)
        st.session_state.pop("last_orchestrator_response", None)
        st.session_state.pop("last_result_meta", None)
        st.session_state.pop("last_query_execution", None)
        st.rerun()

    if run_clicked:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            _clear_pending_edited_write()
            with st.spinner("Running agent pipeline..."):
                try:
                    schema = adapter.get_schema()
                    rich_schema = adapter.format_rich_schema()
                    fks = adapter.get_foreign_keys()
                    orchestrator = AgentOrchestrator()
                    orch_response = orchestrator.run(
                        question=question,
                        schema=schema,
                        adapter=adapter,
                        rich_schema=rich_schema,
                        foreign_keys=fks,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        mode=mode,
                        llm_config=llm_config,
                        dialect=adapter.dialect,
                        history=st.session_state["query_history"],
                        last_result_meta=st.session_state.get("last_result_meta"),
                        config=AgentConfig(timeout_seconds=45.0, max_correction_attempts=2),
                    )
                    st.session_state["last_orchestrator_response"] = {
                        "question": question,
                        "response": orch_response,
                    }
                    if orch_response.answer_type == "sql" and orch_response.validation_passed:
                        st.session_state["editable_sql_box"] = orch_response.sql
                        st.session_state["last_generated_result"] = {
                            "question": question,
                            "sql": orch_response.sql,
                            "engine": orch_response.engine,
                            "explanation": orch_response.explanation,
                            "attempts": orch_response.attempts,
                            "intent": orch_response.intent,
                            "agent_trace": orch_response.agent_trace,
                        }
                    else:
                        st.session_state.pop("last_generated_result", None)
                except Exception as error:
                    st.session_state.pop("last_generated_result", None)
                    st.session_state.pop("last_orchestrator_response", None)
                    st.error(f"Unable to process prompt: {error}")

    last_orch = st.session_state.get("last_orchestrator_response")
    if last_orch:
        orch_res = last_orch["response"]
        if orch_res.answer_type == "text":
            st.caption(f"**Intent:** `{orch_res.intent}` | **Engine:** {orch_res.engine}")
            st.info(orch_res.text_response)
            _render_agent_trace(orch_res.agent_trace)
        elif orch_res.answer_type == "clarification":
            st.caption(f"**Intent:** `{orch_res.intent}`")
            st.warning(orch_res.text_response)
            _render_agent_trace(orch_res.agent_trace)
        elif orch_res.answer_type == "error":
            st.caption(f"**Intent:** `{orch_res.intent}` | **Engine:** {orch_res.engine}")
            st.error(orch_res.text_response)
            _render_agent_trace(orch_res.agent_trace)

    last_res = st.session_state.get("last_generated_result")
    if last_res:
        meta_cols = st.columns([2, 2, 1])
        meta_cols[0].caption(f"**Engine:** {last_res['engine']}")
        meta_cols[1].caption(
            f"**Intent:** `{last_res.get('intent', 'text_to_sql')}` | "
            "**Validated:** Yes | **Execution gate:** Separate approval"
        )
        meta_cols[2].caption(f"**Attempts:** {last_res['attempts']}")
        if last_res.get("explanation"):
            st.caption(f"**Explanation:** {last_res['explanation']}")

        if "editable_sql_box" not in st.session_state:
            st.session_state["editable_sql_box"] = last_res["sql"]
        edited_sql = st.text_area(
            "Generated SQL (editable)",
            key="editable_sql_box",
            height=95,
            help="Enter SQL directly, or describe a change in plain language to generate a safe draft.",
            on_change=_clear_pending_edited_write,
        )
        run_edited = st.button("Approve & run displayed SQL")
        active_sql = None
        if run_edited:
            _clear_pending_edited_write()
            if not edited_sql.strip():
                st.warning("Enter SQL or describe the change you want to make.")
            elif _starts_with_sql_keyword(edited_sql):
                active_sql = edited_sql.strip()
            else:
                try:
                    schema = adapter.get_schema()

                    def _edited_validator(sql_candidate):
                        if is_read_only_select(sql_candidate):
                            adapter.validate_select_sql(sql_candidate)
                        else:
                            parse_generated_write(sql_candidate, schema)

                    edited_result = generate_sql_detailed(
                        question=edited_sql,
                        schema=schema,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        mode=mode,
                        llm_config=llm_config,
                        dialect=adapter.dialect,
                        rich_schema=adapter.format_rich_schema(),
                        validator=_edited_validator,
                    )
                    active_sql = edited_result["sql"]
                    st.caption(f"Interpreted as SQL by {edited_result['engine']}:")
                    st.code(active_sql, language="sql")
                except Exception as error:
                    st.error(f"Unable to interpret the edited text: {error}")

            if active_sql and not is_read_only_select(active_sql):
                st.session_state["pending_edited_write_sql"] = active_sql
        else:
            active_sql = st.session_state.get("pending_edited_write_sql")

        if active_sql:
            if is_read_only_select(active_sql):
                if run_edited:
                    try:
                        execution_result = AgentOrchestrator().execute_read(
                            active_sql,
                            adapter,
                            approved=True,
                            response=last_orch["response"] if last_orch else None,
                            config=AgentConfig(timeout_seconds=45.0),
                            question=last_res["question"],
                            llm_config=llm_config,
                        )
                        st.session_state["last_query_execution"] = {
                            "sql": active_sql,
                            "editor_value": edited_sql,
                            "question": last_res["question"],
                            "engine": last_res["engine"],
                            "backend": adapter.backend,
                            "result": execution_result,
                            "summary": execution_result.summary,
                        }
                        st.session_state["query_history"].append({
                            "question": last_res["question"],
                            "sql": active_sql,
                            "engine": last_res["engine"],
                            "row_count": len(execution_result.rows),
                            "columns": list(execution_result.columns),
                            "truncated": execution_result.truncated,
                        })
                    except Exception as error:
                        st.error(f"SQL execution error: {error}")
            else:
                st.info("This statement modifies data or schema. Review and confirm below:")
                st.code(active_sql, language="sql")
                _render_write_preview_and_apply(
                    adapter,
                    active_sql,
                    key_prefix="ask_ai_write",
                    write_enabled=write_enabled,
                    state_sql_key="pending_edited_write_sql",
                    state_id_key="pending_edited_write_id",
                    response=last_orch["response"] if last_orch else None,
                )

        last_execution = st.session_state.get("last_query_execution")
        if (
            last_execution
            and last_execution["editor_value"] == edited_sql
            and last_execution["backend"] == adapter.backend
        ):
            _render_query_results(
                last_execution["sql"],
                last_execution["result"],
                last_execution["summary"],
            )

        _render_agent_trace(last_res.get("agent_trace"))

    if st.session_state["query_history"]:
        with st.expander(f"Conversation History ({len(st.session_state['query_history'])} turns)", expanded=False):
            for turn in reversed(st.session_state["query_history"][-8:]):
                st.markdown(f"**Q:** {turn['question']}  \n*Engine:* `{turn['engine']}`")
                st.code(turn["sql"], language="sql")


with tab_studio:
    st.header(f"Data & Schema Studio ({adapter.dialect})")
    st.caption(
        "Browse tables, update/insert/delete rows safely, or draft validated "
        "natural-language INSERT, UPDATE, DELETE, and DDL changes."
    )

    if not table_metadata:
        st.info("No tables available in the active database.")
    else:
        selected_table = st.selectbox(
            "Choose a table",
            options=list(table_metadata),
            key="edit_table",
        )
        columns_metadata = table_metadata[selected_table]
        try:
            row_columns, table_rows = adapter.fetch_table_rows(selected_table)
        except Exception as error:
            st.error(f"Unable to load rows from {selected_table}: {error}")
            table_rows, row_columns = [], []

        if row_columns:
            st.dataframe(pd.DataFrame(table_rows, columns=row_columns), width="stretch")
            st.caption("Showing up to 100 rows.")

        primary_columns = [c["name"] for c in columns_metadata if c["key"] == "PRI"]
        generated_columns = {
            c["name"]
            for c in columns_metadata
            if "auto_increment" in c["extra"] or "generated" in c["extra"]
        }
        editable_columns = [
            c for c in columns_metadata
            if c["name"] not in primary_columns and c["name"] not in generated_columns
        ]

        op_col1, op_col2 = st.columns(2)
        with op_col1:
            st.subheader("Update an existing row")
            if not primary_columns or not table_rows or not editable_columns:
                st.info("Select a table with a primary key, editable columns, and existing rows.")
            else:
                selected_index = st.selectbox(
                    "Select a row",
                    options=range(len(table_rows)),
                    format_func=lambda idx: ", ".join(
                        f"{col}={table_rows[idx][row_columns.index(col)]}"
                        for col in primary_columns
                    ),
                    key=f"edit_row_{selected_table}",
                )
                selected_row = table_rows[selected_index]
                with st.form(key=f"update_form_{selected_table}"):
                    edited_values = {
                        col["name"]: st.text_input(
                            col["name"],
                            value="" if selected_row[row_columns.index(col["name"])] is None else str(selected_row[row_columns.index(col["name"])]),
                            key=f"update_{selected_table}_{col['name']}",
                        )
                        for col in editable_columns
                    }
                    update_submitted = st.form_submit_button(
                        "Save row changes",
                        disabled=not write_enabled,
                    )
                if update_submitted:
                    try:
                        changes = {}
                        for col in editable_columns:
                            val = parse_editor_value(edited_values[col["name"]], col)
                            if val is not OMIT_VALUE and val != selected_row[row_columns.index(col["name"])]:
                                changes[col["name"]] = val
                        if not changes:
                            st.info("No changes to save.")
                        else:
                            key_values = {name: selected_row[row_columns.index(name)] for name in primary_columns}
                            affected = adapter.update_table_row(selected_table, key_values, changes)
                            st.success(f"Saved changes to {affected} row(s).")
                    except Exception as error:
                        st.error(f"Unable to save row changes: {error}")

        with op_col2:
            st.subheader("Insert a new row")
            insert_columns = [c for c in columns_metadata if c["name"] not in generated_columns]
            with st.form(key=f"insert_form_{selected_table}"):
                new_values = {}
                for col in insert_columns:
                    help_text = (
                        "Leave blank for default/NULL."
                        if col["default"] is not None or col["nullable"]
                        else "Required"
                    )
                    new_values[col["name"]] = st.text_input(
                        col["name"],
                        help=help_text,
                        key=f"insert_{selected_table}_{col['name']}",
                    )
                insert_submitted = st.form_submit_button(
                    "Insert row",
                    disabled=not write_enabled,
                )
            if insert_submitted:
                try:
                    values = {}
                    for col in insert_columns:
                        val = parse_editor_value(new_values[col["name"]], col, use_default=True)
                        if val is not OMIT_VALUE:
                            values[col["name"]] = val
                    affected = adapter.insert_table_row(selected_table, values)
                    st.success(f"Inserted {affected} row(s).")
                except Exception as error:
                    st.error(f"Unable to insert row: {error}")

        st.subheader("Delete a row")
        if not primary_columns or not table_rows:
            st.info("A primary key and at least one row are required to delete.")
        else:
            delete_index = st.selectbox(
                "Select row to delete",
                options=range(len(table_rows)),
                format_func=lambda idx: ", ".join(
                    f"{col}={table_rows[idx][row_columns.index(col)]}"
                    for col in primary_columns
                ),
                key=f"delete_row_{selected_table}",
            )
            delete_row = table_rows[delete_index]
            confirm_delete = st.checkbox(
                "I understand this permanently deletes the selected row.",
                key=f"confirm_delete_{selected_table}",
            )
            if st.button(
                "Delete selected row",
                disabled=not confirm_delete or not write_enabled,
                key=f"delete_btn_{selected_table}",
            ):
                try:
                    key_values = {name: delete_row[row_columns.index(name)] for name in primary_columns}
                    affected = adapter.delete_table_row(selected_table, key_values)
                    st.success(f"Deleted {affected} row(s).")
                except Exception as error:
                    st.error(f"Unable to delete row: {error}")

        st.divider()
        st.subheader("Describe a data or schema change in plain language")
        natural_language_change = st.text_area(
            "Describe the change",
            placeholder=(
                "Examples:\n"
                "- Update employees set city = 'Chennai' where employee_id = 101\n"
                "- Edit id to 108 in employees where id = 101\n"
                "- Insert a row into employees with employee_id = 108, name = 'Sam', age = 25, salary = 50000\n"
                "- Add column phone VARCHAR(20) to customers"
            ),
            key="natural_language_change",
        )
        if st.button("Generate change draft", key="generate_write_draft"):
            if not natural_language_change.strip():
                st.warning("Describe the change first.")
            else:
                try:
                    current_schema = adapter.get_schema()
                    rich_schema = adapter.format_rich_schema()

                    def _write_validator(sql_candidate):
                        parse_generated_write(sql_candidate, current_schema)

                    draft_info = generate_sql_detailed(
                        question=natural_language_change,
                        schema=current_schema,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        mode=mode,
                        llm_config=llm_config,
                        dialect=adapter.dialect,
                        rich_schema=rich_schema,
                        validator=_write_validator,
                    )
                    st.session_state["pending_write_sql"] = draft_info["sql"]
                    st.session_state["pending_write_engine"] = draft_info["engine"]
                    st.session_state["pending_write_id"] = uuid.uuid4().hex
                except Exception as error:
                    st.error(f"Unable to generate a change draft: {error}")

        pending_write_sql = st.session_state.get("pending_write_sql")
        if pending_write_sql:
            st.caption(f"Drafted by: {st.session_state.get('pending_write_engine', 'GenAI')}")
            st.code(pending_write_sql, language="sql")
            _render_write_preview_and_apply(
                adapter,
                pending_write_sql,
                key_prefix="studio_write",
                write_enabled=write_enabled,
                state_sql_key="pending_write_sql",
                state_id_key="pending_write_id",
            )


with tab_lab:
    st.header("GenAI Model & Evaluation Lab")
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.subheader("Local Transformer Training Metrics")
        if TRAINING_METRICS_PATH.exists():
            metrics = json.loads(TRAINING_METRICS_PATH.read_text(encoding="utf-8"))
            c1, c2, c3 = st.columns(3)
            c1.metric("Train Examples", metrics.get("train_examples", 0))
            c2.metric("Val Examples", metrics.get("val_examples", 0))
            c3.metric("Vocab Size", metrics.get("vocab_size", 0))

            history_df = pd.DataFrame(metrics.get("history", []))
            if not history_df.empty:
                st.line_chart(history_df.set_index("epoch")[["train_loss", "val_loss"]])
                st.line_chart(history_df.set_index("epoch")[["val_token_acc"]])
        else:
            st.info("Run `python main.py train` to generate training metrics.")

    with col_m2:
        st.subheader("Held-Out Validation Report")
        if EVAL_REPORT_PATH.exists():
            report = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
            e1, e2, e3 = st.columns(3)
            e1.metric("Canonical Match", f"{report.get('canonical_exact_match_pct', 0):.1f}%")
            e2.metric("Valid SQL Rate", f"{report.get('valid_sql_rate_pct', 0):.1f}%")
            e3.metric("Execution Accuracy", f"{report.get('execution_accuracy_pct', 0):.1f}%")

            cat_rows = [
                {
                    "Category": cat,
                    "Examples": vals["total"],
                    "Exact Match %": vals["exact_match_pct"],
                    "Exec Accuracy %": vals["exec_accuracy_pct"],
                }
                for cat, vals in report.get("categories", {}).items()
            ]
            if cat_rows:
                st.dataframe(pd.DataFrame(cat_rows), width="stretch")
        else:
            st.info("Run `python main.py evaluate` to generate validation accuracy metrics.")

    st.divider()
    st.subheader("Supported Capabilities: Local Transformer vs External LLM / Ollama")
    cap_rows = [
        {"Category": "Single-table SELECT / DISTINCT / column projections", "Custom Transformer": "Supported", "LLM / Ollama": "Supported"},
        {"Category": "Filters (=, !=, >, <, >=, <=, BETWEEN, IN, LIKE, NULL, AND/OR)", "Custom Transformer": "Supported", "LLM / Ollama": "Supported"},
        {"Category": "Aggregations, GROUP BY, HAVING, ORDER BY, LIMIT", "Custom Transformer": "Supported", "LLM / Ollama": "Supported"},
        {"Category": "2-table INNER JOINs & scalar/IN subqueries", "Custom Transformer": "Supported", "LLM / Ollama": "Supported"},
        {"Category": "Single-row INSERT / conditional UPDATE / DELETE / simple DDL", "Custom Transformer": "Supported", "LLM / Ollama": "Supported"},
        {"Category": "Follow-up refinements (with active table/filter context)", "Custom Transformer": "Supported via Schema/Context", "LLM / Ollama": "Supported"},
        {"Category": "Multi-CTE / window functions / complex multi-hop joins", "Custom Transformer": "Requires LLM / Ollama", "LLM / Ollama": "Supported"},
        {"Category": "Trained database concepts & SQL/result explanations", "Custom Transformer": "Supported (No SQL executed)", "LLM / Ollama": "Supported"},
    ]
    st.dataframe(pd.DataFrame(cap_rows), width="stretch")

    st.divider()
    st.subheader("Compare Engines Side-by-Side")
    compare_q = st.text_input(
        "Test prompt across available engines",
        value="Find employees whose salary > 50000 or age < 26",
        key="compare_prompt",
    )
    if st.button("Compare Outputs"):
        schema = adapter.get_schema()
        rich_schema = adapter.format_rich_schema()
        cols = st.columns(3)
        engines = [
            ("Deterministic Rules", "rules"),
            ("Local Transformer", "neural"),
            ("External LLM", "llm"),
        ]
        for idx, (label, eng_mode) in enumerate(engines):
            with cols[idx]:
                st.markdown(f"**{label}**")
                try:
                    out = generate_sql_detailed(
                        question=compare_q,
                        schema=schema,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        mode=eng_mode,
                        llm_config=llm_config,
                        dialect=adapter.dialect,
                        rich_schema=rich_schema,
                    )
                    st.code(out["sql"], language="sql")
                except Exception as exc:
                    st.caption(f"Unavailable / Error: {exc}")
