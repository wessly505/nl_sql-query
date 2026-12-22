import json
import os
import sys
import uuid
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import (
    AgentConfig,
    AgentOrchestrator,
    AnomalyConfig,
    CHART_LABELS,
    DataVisualizationAgent,
    VisualizationPlan,
    VoiceInteractionAgent,
    build_browser_tts_html,
)
from agents.visualization_agent import prepare_dataframe
from database import (
    DatabaseHealthMonitor,
    HealthConfig,
    RBACManager,
    ROLE_ADMIN,
    ROLE_ANALYST,
    ROLE_DBA,
    ROLE_READ_ONLY,
    VALID_ROLES,
)
from database.adapter import DatabaseAdapter
from database.sql_safety import is_read_only_select, parse_generated_write
from memory import (
    ConversationMemoryManager,
    ConversationStore,
    EXPLANATION_STYLES,
    KNOWLEDGE_LEVELS,
    MemoryConfig,
    PRESENTATION_FORMATS,
    PREFERRED_CHART_TYPES,
    PersonalizationManager,
    build_connection_key,
    resolve_user_id,
)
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


@st.cache_resource
def get_memory_store():
    return ConversationStore()


@st.cache_resource
def get_health_monitors():
    return {}


@st.cache_resource
def get_rbac_manager():
    mgr = RBACManager()
    mgr.ensure_demo_accounts()
    return mgr


@st.cache_resource
def get_personalization_manager():
    return PersonalizationManager()


def get_health_monitor(connection_key):
    monitors = get_health_monitors()
    if connection_key not in monitors:
        monitors[connection_key] = DatabaseHealthMonitor()
    return monitors[connection_key]


def _hydrate_session_from_conversation(memory_manager, conversation_id, user_id, connection_key):
    turns = memory_manager.get_conversation_turns(conversation_id, user_id, connection_key)
    history = []
    latest_meta = None
    for turn in turns:
        meta = turn.get("result_metadata") or {}
        if turn.get("execution_status") not in {"failed", "rejected"}:
            history.append({
                "turn_id": turn["turn_id"],
                "question": turn["question"],
                "sql": turn.get("sql_query", ""),
                "engine": turn.get("engine", ""),
                "execution_status": turn.get("execution_status", ""),
                "result_summary": turn.get("result_summary", ""),
                "result_metadata": meta,
                "created_at": turn.get("created_at", ""),
            })
        if meta and turn.get("sql_query"):
            latest_meta = {**meta, "sql": turn["sql_query"], "result_summary": turn.get("result_summary", "")}
    st.session_state["query_history"] = history
    st.session_state["last_result_meta"] = latest_meta
    st.session_state.pop("last_generated_result", None)
    st.session_state.pop("last_orchestrator_response", None)
    st.session_state.pop("last_query_execution", None)
    st.session_state.pop("pending_clarification", None)
    _clear_pending_edited_write()


def _submit_ask_prompt(
    prompt_text,
    adapter,
    model,
    tokenizer,
    device,
    mode,
    llm_config,
    memory_manager,
    active_cid,
    active_user_id,
    active_conn_key,
):
    """Run the orchestrator pipeline for a user question or clarification selection."""
    _clear_pending_edited_write()
    schema = adapter.get_schema()
    rich_schema = adapter.format_rich_schema()
    fks = adapter.get_foreign_keys()
    pending = st.session_state.get("pending_clarification")
    if pending and pending.get("conversation_id") not in {"", active_cid}:
        pending = None

    rec_limit = int(st.session_state.get("recommendation_limit", 4))
    shown_recs = list(st.session_state.get("shown_recommendations", []))

    auth_ctx = st.session_state.get("_active_auth_ctx")
    rbac_mgr = get_rbac_manager()
    pers_mgr = get_personalization_manager()

    orch_response = AgentOrchestrator(
        health_monitor=get_health_monitor(active_conn_key),
        personalization_manager=pers_mgr,
    ).run(
        question=prompt_text,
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
        config=AgentConfig(timeout_seconds=75.0, max_correction_attempts=2),
        memory_manager=memory_manager,
        conversation_id=active_cid,
        user_id=active_user_id,
        connection_key=active_conn_key,
        pending_clarification=pending,
        recommendation_limit=rec_limit,
        exclude_recommendations=shown_recs,
        auth_ctx=auth_ctx,
        rbac_manager=rbac_mgr,
        preprocess_llm_config=st.session_state.get("preprocess_llm_config"),
        enable_input_understanding=st.session_state.get("enable_input_understanding", True),
    )
    if prompt_text.strip() and prompt_text not in shown_recs:
        shown_recs.append(prompt_text.strip())
        st.session_state["shown_recommendations"] = shown_recs[-25:]
    st.session_state["last_orchestrator_response"] = {
        "question": prompt_text,
        "response": orch_response,
    }
    if orch_response.answer_type == "clarification":
        if orch_response.pending_clarification:
            st.session_state["pending_clarification"] = orch_response.pending_clarification
        st.session_state.pop("last_generated_result", None)
    elif orch_response.answer_type == "sql" and orch_response.validation_passed:
        st.session_state.pop("pending_clarification", None)
        st.session_state["editable_sql_box"] = orch_response.sql
        st.session_state["last_generated_result"] = {
            "question": prompt_text,
            "sql": orch_response.sql,
            "engine": orch_response.engine,
            "explanation": orch_response.explanation,
            "attempts": orch_response.attempts,
            "intent": orch_response.intent,
            "agent_trace": orch_response.agent_trace,
            "memory_hits": orch_response.memory_hits,
        }
        turns_now = memory_manager.get_conversation_turns(
            active_cid, active_user_id, active_conn_key
        )
        st.session_state["query_history"] = [
            {
                "turn_id": t["turn_id"],
                "question": t["question"],
                "sql": t.get("sql_query", ""),
                "engine": t.get("engine", ""),
                "execution_status": t.get("execution_status", ""),
                "result_summary": t.get("result_summary", ""),
                "result_metadata": t.get("result_metadata", {}),
                "created_at": t.get("created_at", ""),
            }
            for t in turns_now
            if t.get("execution_status") not in {"failed", "rejected"}
        ]
    elif orch_response.answer_type == "forecast":
        st.session_state.pop("pending_clarification", None)
        st.session_state.pop("last_generated_result", None)
        fc = orch_response.forecast or {}
        if fc.get("status") == "ok":
            st.session_state["last_result_meta"] = {
                "sql": fc.get("sql_used", ""),
                "row_count": len(fc.get("historical", [])),
                "columns": ["period", "metric_value"],
                "forecast_summary": fc.get("narrative", ""),
                "forecast_method": fc.get("method", ""),
                "forecast_selection_reason": fc.get("selection_reason", ""),
                "forecast_assumptions": fc.get("assumptions", []),
                "forecast_limitations": fc.get("limitations", []),
                "forecast_points": fc.get("forecasts", []),
                "forecast_disclaimer": fc.get("disclaimer", ""),
            }
            turns_now = memory_manager.get_conversation_turns(
                active_cid, active_user_id, active_conn_key
            )
            st.session_state["query_history"] = [
                {
                    "turn_id": t["turn_id"],
                    "question": t["question"],
                    "sql": t.get("sql_query", ""),
                    "engine": t.get("engine", ""),
                    "execution_status": t.get("execution_status", ""),
                    "result_summary": t.get("result_summary", ""),
                    "result_metadata": t.get("result_metadata", {}),
                    "created_at": t.get("created_at", ""),
                }
                for t in turns_now
                if t.get("execution_status") not in {"failed", "rejected"}
            ]
    else:
        if orch_response.answer_type == "text":
            st.session_state.pop("pending_clarification", None)
        st.session_state.pop("last_generated_result", None)
    return orch_response


def _render_memory_sidebar(memory_store, adapter, auth_ctx):
    st.sidebar.divider()
    st.sidebar.subheader("Conversation Memory")

    user_id = auth_ctx.username
    st.sidebar.caption(f"Private history locked to user: `{user_id}`")
    st.session_state["memory_user_id"] = user_id

    connection_key = build_connection_key(adapter)
    scope_key = (user_id, connection_key)

    with st.sidebar.expander("Memory Limits & Cleanup", expanded=False):
        short_term_limit = st.slider("Short-term turns", min_value=2, max_value=20, value=6, key="mem_st_limit")
        long_term_limit = st.slider("Long-term retrieved turns", min_value=0, max_value=10, value=3, key="mem_lt_limit")
        max_active_turns = st.slider("Max turns before compaction", min_value=10, max_value=100, value=50, key="mem_max_turns")
        max_age_days = st.number_input("Prune older than (days)", min_value=1, max_value=365, value=30, key="mem_prune_days")
        if st.button("Prune Outdated Context", key="prune_memory_btn", width="stretch"):
            temp_mgr = ConversationMemoryManager(
                store=memory_store,
                config=MemoryConfig(
                    short_term_limit=short_term_limit,
                    long_term_limit=long_term_limit,
                    max_active_turns=max_active_turns,
                    max_age_days=int(max_age_days),
                ),
            )
            removed = temp_mgr.prune_outdated_context(user_id, connection_key)
            st.success(f"Pruned {removed} outdated/failed turn(s).")

    memory_manager = ConversationMemoryManager(
        store=memory_store,
        config=MemoryConfig(
            short_term_limit=short_term_limit,
            long_term_limit=long_term_limit,
            max_active_turns=max_active_turns,
            max_age_days=int(max_age_days),
        ),
    )

    conversations = memory_manager.list_conversations(user_id, connection_key, limit=50)
    if st.session_state.get("memory_scope_key") != scope_key:
        st.session_state["memory_scope_key"] = scope_key
        if conversations:
            st.session_state["active_conversation_id"] = conversations[0]["conversation_id"]
            _hydrate_session_from_conversation(
                memory_manager,
                conversations[0]["conversation_id"],
                user_id,
                connection_key,
            )
        else:
            created = memory_manager.start_conversation(user_id, connection_key, dialect=adapter.dialect)
            st.session_state["active_conversation_id"] = created["conversation_id"]
            _hydrate_session_from_conversation(
                memory_manager,
                created["conversation_id"],
                user_id,
                connection_key,
            )
        conversations = memory_manager.list_conversations(user_id, connection_key, limit=50)

    if st.sidebar.button("New Conversation", key="new_conv_btn", width="stretch"):
        created = memory_manager.start_conversation(user_id, connection_key, dialect=adapter.dialect)
        st.session_state["active_conversation_id"] = created["conversation_id"]
        _hydrate_session_from_conversation(
            memory_manager,
            created["conversation_id"],
            user_id,
            connection_key,
        )
        st.rerun()

    if not conversations:
        created = memory_manager.start_conversation(user_id, connection_key, dialect=adapter.dialect)
        st.session_state["active_conversation_id"] = created["conversation_id"]
        conversations = [created]

    conv_ids = [c["conversation_id"] for c in conversations]
    active_cid = st.session_state.get("active_conversation_id")
    if active_cid not in conv_ids:
        active_cid = conv_ids[0]
        st.session_state["active_conversation_id"] = active_cid
        _hydrate_session_from_conversation(memory_manager, active_cid, user_id, connection_key)

    conv_lookup = {c["conversation_id"]: c for c in conversations}
    selected_cid = st.sidebar.selectbox(
        "Resume Conversation",
        options=conv_ids,
        index=conv_ids.index(active_cid),
        format_func=lambda cid: (
            f"{conv_lookup[cid]['title']} ({conv_lookup[cid].get('turn_count', 0)} turns)"
        ),
        key="conversation_selector",
    )
    if selected_cid != active_cid:
        st.session_state["active_conversation_id"] = selected_cid
        _hydrate_session_from_conversation(memory_manager, selected_cid, user_id, connection_key)
        st.rerun()

    active_conv = conv_lookup[selected_cid]
    with st.sidebar.expander("Manage Active Conversation", expanded=False):
        rename_val = st.text_input(
            "Title",
            value=active_conv["title"],
            key=f"rename_conv_input_{selected_cid}",
        )
        col_ren, col_del = st.columns(2)
        if col_ren.button("Rename", key=f"rename_conv_btn_{selected_cid}", width="stretch"):
            try:
                memory_manager.rename_conversation(selected_cid, rename_val, user_id, connection_key)
                st.rerun()
            except ValueError as err:
                st.error(str(err))
        if col_del.button("Delete", key=f"delete_conv_btn_{selected_cid}", width="stretch"):
            memory_manager.delete_conversation(selected_cid, user_id, connection_key)
            remaining = memory_manager.list_conversations(user_id, connection_key, limit=50)
            if remaining:
                next_cid = remaining[0]["conversation_id"]
            else:
                next_cid = memory_manager.start_conversation(
                    user_id, connection_key, dialect=adapter.dialect
                )["conversation_id"]
            st.session_state["active_conversation_id"] = next_cid
            _hydrate_session_from_conversation(memory_manager, next_cid, user_id, connection_key)
            st.rerun()

    return memory_manager, selected_cid, user_id, connection_key, active_conv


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
            value=os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("GROQ_BASE_URL", "https://api.openai.com/v1"),
            help="Supports OpenAI, Groq, OpenRouter, LM Studio, or vLLM.",
        )
        api_key = st.sidebar.text_input(
            "API Key",
            value=os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GROQ_API_KEY", ""),
            type="password",
        )
        model_name = st.sidebar.text_input(
            "Model Name",
            value=os.environ.get("OPENAI_MODEL")
            or os.environ.get("GROQ_MODEL", DEFAULT_MODELS["openai"]),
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
            preferred_model = DEFAULT_MODELS["ollama"]
            preferred_index = (
                detected_models.index(preferred_model)
                if preferred_model in detected_models
                else 0
            )
            model_name = st.sidebar.selectbox(
                "Ollama Model",
                options=detected_models,
                index=preferred_index,
            )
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

    with st.sidebar.expander("AI Input Understanding Settings", expanded=False):
        iu_enabled = st.checkbox(
            "Enable AI Input Understanding",
            value=True,
            key="enable_input_understanding",
            help="Normalizes spelling, grammar, and structured intent before the Transformer.",
        )
        iu_provider = st.selectbox(
            "Preprocessing Provider",
            options=["Use main External LLM / Auto-detect", "Gemini", "OpenAI / Compatible (Groq/etc.)", "Ollama (Local)"],
            index=0,
            key="iu_provider_choice",
            disabled=not iu_enabled,
        )
        pre_cfg = llm_config if iu_provider == "Use main External LLM / Auto-detect" else None
        if iu_enabled and iu_provider == "Gemini":
            pre_key = st.text_input("IU Gemini API Key", value=os.environ.get("GEMINI_API_KEY", ""), type="password", key="iu_gemini_key")
            pre_mod = st.text_input("IU Gemini Model", value=DEFAULT_MODELS["gemini"], key="iu_gemini_model")
            if pre_key.strip():
                pre_cfg = {"provider": "gemini", "api_key": pre_key.strip(), "model": pre_mod.strip()}
        elif iu_enabled and iu_provider == "OpenAI / Compatible (Groq/etc.)":
            pre_url = st.text_input(
                "IU Base URL",
                value=os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("GROQ_BASE_URL", "https://api.openai.com/v1"),
                key="iu_openai_url",
            )
            pre_key = st.text_input(
                "IU API Key",
                value=os.environ.get("OPENAI_API_KEY")
                or os.environ.get("GROQ_API_KEY", ""),
                type="password",
                key="iu_openai_key",
            )
            pre_mod = st.text_input(
                "IU Model",
                value=os.environ.get("OPENAI_MODEL")
                or os.environ.get("GROQ_MODEL", DEFAULT_MODELS["openai"]),
                key="iu_openai_model",
            )
            if pre_mod.strip() and (pre_key.strip() or "127.0.0.1" in pre_url or "localhost" in pre_url):
                pre_cfg = {"provider": "openai", "base_url": pre_url.strip(), "api_key": pre_key.strip(), "model": pre_mod.strip()}
        elif iu_enabled and iu_provider == "Ollama (Local)":
            pre_host = st.text_input("IU Ollama URL", value=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), key="iu_ollama_host")
            pre_mod = st.text_input("IU Ollama Model", value=os.environ.get("OLLAMA_MODEL", DEFAULT_MODELS["ollama"]), key="iu_ollama_model")
            if pre_mod.strip():
                pre_cfg = {"provider": "ollama", "base_url": pre_host.strip(), "model": pre_mod.strip()}
        st.session_state["preprocess_llm_config"] = pre_cfg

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


def _render_schema_explorer(adapter, auth_ctx=None):
    st.sidebar.divider()
    st.sidebar.subheader("Schema Explorer")
    try:
        metadata = adapter.get_table_metadata()
        fks = adapter.get_foreign_keys()
        if auth_ctx is not None:
            metadata = {t: cols for t, cols in metadata.items() if auth_ctx.is_table_allowed(t)}
            fks = [
                fk for fk in fks
                if auth_ctx.is_table_allowed(fk.get("from_table"))
                and auth_ctx.is_table_allowed(fk.get("to_table"))
            ]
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

    dataframe = prepare_dataframe(columns, results)
    active_auth = st.session_state.get("_active_auth_ctx")
    user_prefs = (
        get_personalization_manager().get_preferences(active_auth.username)
        if active_auth is not None
        else None
    )
    pref_pres = getattr(user_prefs, "preferred_presentation", "auto") if user_prefs else "auto"
    pref_chart = getattr(user_prefs, "preferred_chart_type", "auto") if user_prefs else "auto"

    result_summary = summary or execution_result.summary
    if pref_pres == "summary_first" and result_summary:
        st.info(f"**Result interpretation:** {result_summary}")

    viz_agent = DataVisualizationAgent()
    viz_dict = getattr(execution_result, "visualization", None)
    if viz_dict is None:
        viz_dict = viz_agent.plan("", sql_query, execution_result).to_dict()

    if len(dataframe) == 1 and len(dataframe.columns) == 1:
        col_name = dataframe.columns[0]
        st.metric(label=col_name.replace("_", " ").title(), value=str(dataframe.iloc[0, 0]))
    elif viz_dict.get("suitable") and not dataframe.empty and pref_pres != "table_first":
        plan_obj = VisualizationPlan(**viz_dict)
        ctrl_cols = st.columns([1, 2])
        avail_types = plan_obj.available_types or [plan_obj.chart_type]
        preferred_default = pref_chart if pref_chart in avail_types else plan_obj.chart_type
        default_idx = avail_types.index(preferred_default) if preferred_default in avail_types else 0
        chosen_type = ctrl_cols[0].selectbox(
            "Chart type",
            options=avail_types,
            index=default_idx,
            format_func=lambda t: CHART_LABELS.get(t, t.title()),
            key=f"viz_type_{abs(hash(sql_query)) % 100000}",
        )
        selected_filters = None
        display_df = dataframe
        if plan_obj.filter_column and plan_obj.filter_values and plan_obj.filter_column in dataframe.columns:
            selected_filters = ctrl_cols[1].multiselect(
                f"Filter by {plan_obj.filter_column.replace('_', ' ')}",
                options=plan_obj.filter_values,
                default=plan_obj.filter_values,
                key=f"viz_filter_{abs(hash(sql_query)) % 100000}",
            )
            if selected_filters is not None:
                display_df = dataframe[dataframe[plan_obj.filter_column].astype(str).isin(selected_filters)]

        chart = viz_agent.build_chart(
            dataframe,
            plan_obj,
            chart_type=chosen_type,
            selected_filters=selected_filters,
        )
        col_chart, col_tbl = st.columns([1.2, 1])
        with col_chart:
            if chart is not None:
                st.altair_chart(chart, width="stretch")
                st.caption(plan_obj.reason)
                for note in plan_obj.notes:
                    st.caption(f"Note: {note}")
            else:
                st.info("Adjust the active filter selection to display the chart.")
        with col_tbl:
            st.dataframe(display_df, width="stretch")
    else:
        st.dataframe(dataframe, width="stretch")

    if pref_pres != "summary_first" and result_summary:
        st.info(f"**Result interpretation:** {result_summary}")

    insights_data = getattr(execution_result, "insights", None) or {}
    insight_items = insights_data.get("insights") or []
    if insight_items:
        with st.expander(f"Automated Data Insights ({len(insight_items)})", expanded=True):
            for item in insight_items:
                st.markdown(f"- **{item['title']}:** {item['observation']}")
                if item.get("possible_explanation"):
                    st.caption(f"Possible context / caveat: {item['possible_explanation']}")

    anomalies_data = getattr(execution_result, "anomalies", None) or {}
    anomaly_items = anomalies_data.get("anomalies") or []
    if anomaly_items:
        with st.expander(f"Potential Anomalies Detected ({len(anomaly_items)})", expanded=True):
            st.warning(anomalies_data.get("disclaimer", "Statistical anomaly only — verify against domain context."))
            for anom in anomaly_items:
                st.markdown(
                    f"- **[{anom['method'].upper()}] `{anom['column']}` = {anom['value']}** "
                    f"({anom.get('entity_label', 'record')}) — {anom['reason']}"
                )
                st.caption(f"Expected range: {anom.get('expected_range', 'N/A')} | Severity score: {anom.get('score', 0)}")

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
    top_row = {}
    if results and columns:
        top_row = {
            str(col): (val if isinstance(val, (int, float)) else str(val))
            for col, val in zip(columns, results[0])
            if val is not None
        }
    st.session_state["last_result_meta"] = {
        "row_count": len(results),
        "columns": list(columns),
        "sql": sql_query,
        "truncated": execution_result.truncated,
        "row_limit": execution_result.row_limit,
        "insights_narrative": insights_data.get("narrative", ""),
        "insights_items": insight_items[:4],
        "anomalies_summary": anomalies_data.get("summary", ""),
        "anomalies_items": anomaly_items[:4],
        "top_row": top_row,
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
        errors = [
            f"{entry.agent}: {entry.detail}"
            for entry in agent_trace
            if entry.status in {"error", "invalid", "timeout", "rejected"}
            and entry.detail
        ]
        if errors:
            st.error("Pipeline error details:\n" + "\n".join(errors))


def _render_write_preview_and_apply(
    adapter,
    write_sql,
    key_prefix,
    write_enabled=False,
    state_sql_key=None,
    state_id_key=None,
    response=None,
    memory_manager=None,
    user_id=None,
    connection_key=None,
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
            auth_ctx = st.session_state.get("_active_auth_ctx")
            rbac_mgr = get_rbac_manager()
            affected = AgentOrchestrator().execute_write(
                write_sql,
                adapter,
                approved=True,
                write_enabled=write_enabled,
                destructive_confirmed=destructive_confirmed,
                response=response,
                config=AgentConfig(timeout_seconds=45.0),
                memory_manager=memory_manager,
                user_id=user_id,
                connection_key=connection_key,
                auth_ctx=auth_ctx,
                rbac_manager=rbac_mgr,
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

rbac_mgr = get_rbac_manager()
auth_ctx = rbac_mgr.validate_session(st.session_state.get("rbac_session_token"))
if auth_ctx is None:
    st.session_state.pop("_active_auth_ctx", None)
    st.subheader("Sign In (Role-Based Access Control)")
    st.info(
        "Authenticate to access the database workspace. Default demo accounts: "
        "`admin` (`Admin@1234`, administrator), `dba_user` (`Dba@1234`, database_administrator), "
        "`analyst_user` (`Analyst@1234`, analyst — `employees` restricted), "
        "`viewer_user` (`Viewer@1234`, read_only — `products`, `orders` only)."
    )
    with st.form("rbac_login_form"):
        login_user = st.text_input("Username")
        login_pass = st.text_input("Password", type="password")
        login_submitted = st.form_submit_button("Sign In", type="primary")
    if login_submitted:
        authed = rbac_mgr.authenticate(login_user, login_pass)
        if authed is None:
            st.error("Invalid username or password, or account is inactive.")
        else:
            st.session_state["rbac_session_token"] = authed.session_token
            st.session_state["_active_auth_ctx"] = authed
            st.rerun()
    st.stop()

st.session_state["_active_auth_ctx"] = auth_ctx
with st.sidebar:
    st.markdown(f"**Signed in:** `{auth_ctx.username}` ({auth_ctx.role})")
    allowed_lbl = ", ".join(auth_ctx.allowed_tables or ["*"])
    denied_lbl = f" | Denied: {', '.join(auth_ctx.denied_tables)}" if auth_ctx.denied_tables else ""
    st.caption(f"Tables: `{allowed_lbl}`{denied_lbl}")
    if st.button("Sign Out", key="rbac_sign_out_btn", width="stretch"):
        rbac_mgr.logout(st.session_state.get("rbac_session_token"))
        st.session_state.pop("rbac_session_token", None)
        st.session_state.pop("_active_auth_ctx", None)
        st.rerun()

adapter = _select_database_adapter()
can_write_role = any(auth_ctx.has_operation(op) for op in ("insert", "update", "delete", "ddl"))
write_enabled = st.sidebar.checkbox(
    "Enable write operations",
    value=False,
    key="write_operations_enabled",
    disabled=not can_write_role,
    help="Disabled by default and restricted to roles with write/DDL permissions.",
) and can_write_role
mode, llm_config = _build_llm_config_from_sidebar()
memory_store = get_memory_store()
memory_manager, active_cid, active_user_id, active_conn_key, active_conv = _render_memory_sidebar(
    memory_store, adapter, auth_ctx
)
table_metadata = _render_schema_explorer(adapter, auth_ctx=auth_ctx)
st.sidebar.number_input(
    "Recommendation limit",
    min_value=1,
    max_value=12,
    value=4,
    step=1,
    key="recommendation_limit",
    help="Maximum number of proactive query suggestions displayed at once.",
)
with st.sidebar.expander("Anomaly Detection Settings", expanded=False):
    st.selectbox(
        "Detection method",
        options=["auto", "iqr", "zscore", "modified_zscore"],
        index=0,
        key="anomaly_method",
    )
    st.number_input(
        "IQR multiplier",
        min_value=0.5,
        max_value=5.0,
        value=1.5,
        step=0.25,
        key="anomaly_iqr_mult",
    )
    st.number_input(
        "Z-score threshold",
        min_value=1.0,
        max_value=6.0,
        value=2.5,
        step=0.25,
        key="anomaly_z_thresh",
    )

health_monitor = get_health_monitor(active_conn_key)
with st.sidebar.expander("Database Health Monitor", expanded=True):
    slow_thresh = st.number_input(
        "Slow query threshold (ms)",
        min_value=50.0,
        max_value=10000.0,
        value=500.0,
        step=50.0,
        key="health_slow_ms",
    )
    health_monitor.config.slow_query_threshold_ms = float(slow_thresh)
    interval_sec = st.number_input(
        "Monitoring interval (sec)",
        min_value=5,
        max_value=300,
        value=30,
        step=5,
        key="health_interval_sec",
    )
    health_monitor.config.check_interval_seconds = int(interval_sec)
    periodic_enabled = st.checkbox(
        "Enable periodic health check",
        value=False,
        key="health_periodic_enabled",
    )
    run_health_now = st.button("Run Health Check", key="run_health_check_btn", width="stretch")

    def _render_health_panel(run_probe=False):
        if run_probe or health_monitor.get_health_summary()["last_check"] is None:
            health_monitor.check_health(adapter)
        hsum = health_monitor.get_health_summary()
        lc = hsum.get("last_check") or {}
        st_val = hsum.get("status", "unknown")
        if st_val == "healthy":
            st.success(f"Status: Healthy ({adapter.dialect})")
        elif st_val == "degraded":
            st.warning(f"Status: Degraded / Slow ({adapter.dialect})")
        else:
            st.error(f"Status: Unhealthy ({adapter.dialect})")

        if hsum.get("repeated_failure_alert"):
            st.error(hsum.get("alert_message", "Repeated database connection failures detected."))

        if lc:
            st.caption(
                f"Connect: {lc.get('connect_ms', 0):.1f} ms | "
                f"Probe: {lc.get('query_ms', 0):.1f} ms | "
                f"Avg query: {hsum.get('avg_query_ms', 0):.1f} ms"
            )
            if lc.get("error_message"):
                st.caption(f"Last error ({lc.get('error_category', 'db')}): {lc['error_message']}")
            indicators = lc.get("indicators") or {}
            if indicators:
                ind_parts = [f"{k}={v}" for k, v in list(indicators.items())[:5] if k != "permissions_note"]
                if ind_parts:
                    st.caption("Indicators: " + ", ".join(ind_parts))
        if hsum.get("slow_queries_count", 0) > 0:
            st.warning(f"Slow queries detected: {hsum['slow_queries_count']}")
        logs = hsum.get("recent_logs") or []
        if logs:
            with st.expander(f"Recent Health Logs ({len(logs)})", expanded=False):
                for entry in reversed(logs[-6:]):
                    st.caption(f"[{entry['level']}] {entry['category']}: {entry['message']}")

    if periodic_enabled and hasattr(st, "fragment"):
        @st.fragment(run_every=int(interval_sec))
        def _periodic_health_fragment():
            _render_health_panel(run_probe=True)

        _periodic_health_fragment()
    else:
        _render_health_panel(run_probe=run_health_now)

pers_mgr = get_personalization_manager()
user_prefs = pers_mgr.get_preferences(auth_ctx.username)
with st.sidebar.expander("Personalization & Preferences", expanded=False):
    sel_exp_style = st.selectbox(
        "Explanation style",
        options=list(EXPLANATION_STYLES),
        index=EXPLANATION_STYLES.index(user_prefs.explanation_style),
        key=f"pers_style_{auth_ctx.username}",
    )
    sel_level = st.selectbox(
        "SQL technical level",
        options=list(KNOWLEDGE_LEVELS),
        index=KNOWLEDGE_LEVELS.index(user_prefs.knowledge_level),
        key=f"pers_level_{auth_ctx.username}",
    )
    sel_pres = st.selectbox(
        "Preferred presentation",
        options=list(PRESENTATION_FORMATS),
        index=PRESENTATION_FORMATS.index(user_prefs.preferred_presentation),
        key=f"pers_pres_{auth_ctx.username}",
    )
    sel_chart = st.selectbox(
        "Preferred chart type",
        options=list(PREFERRED_CHART_TYPES),
        index=PREFERRED_CHART_TYPES.index(user_prefs.preferred_chart_type),
        key=f"pers_chart_{auth_ctx.username}",
    )
    sel_cats = st.multiselect(
        "Preferred categories",
        options=["sales", "customers", "finance", "inventory", "employee_information"],
        default=[c for c in user_prefs.preferred_categories if c in {"sales", "customers", "finance", "inventory", "employee_information"}],
        key=f"pers_cats_{auth_ctx.username}",
    )
    learn_opt = st.checkbox(
        "Learn from my query interactions",
        value=user_prefs.learn_from_interactions,
        key=f"pers_learn_{auth_ctx.username}",
        help="Disable for strict privacy; only authorized tables are ever tracked.",
    )
    p_b1, p_b2 = st.columns(2)
    if p_b1.button("Save", key=f"pers_save_{auth_ctx.username}", width="stretch"):
        pers_mgr.update_preferences(
            auth_ctx.username,
            explanation_style=sel_exp_style,
            knowledge_level=sel_level,
            preferred_presentation=sel_pres,
            preferred_chart_type=sel_chart,
            preferred_categories=sel_cats,
            learn_from_interactions=learn_opt,
        )
        st.success("Preferences saved.")
        st.rerun()
    if p_b2.button("Reset", key=f"pers_reset_{auth_ctx.username}", width="stretch"):
        pers_mgr.reset_preferences(auth_ctx.username, clear_patterns=True)
        st.info("Preferences and stored patterns cleared.")
        st.rerun()
    if user_prefs.table_frequencies or user_prefs.category_frequencies:
        st.caption(
            f"Top tables: {', '.join(user_prefs.top_tables()) or 'None'} | "
            f"Top categories: {', '.join(user_prefs.top_categories()) or 'None'}"
        )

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

tab_labels = [
    "Ask AI (NL -> SQL)",
    "Data & Schema Studio",
    "Model & Evaluation Lab",
]
if auth_ctx.has_operation("manage_users") or auth_ctx.has_operation("view_audit_log"):
    tab_labels.append("Access & Audit Admin")

tabs = st.tabs(tab_labels)
tab_ask, tab_studio, tab_lab = tabs[0], tabs[1], tabs[2]
tab_admin = tabs[3] if len(tabs) > 3 else None

with tab_ask:
    st.caption(
        f"**Active Conversation:** {active_conv['title']} (`{active_cid[:8]}`) | "
        f"**User:** `{active_user_id}` | **Saved turns:** {active_conv.get('turn_count', 0)}"
    )
    st.markdown("**Proactive Query Recommendations**")
    rec_limit = int(st.session_state.get("recommendation_limit", 4))
    probe_bundle = AgentOrchestrator(
        personalization_manager=pers_mgr
    ).recommend_queries(
        adapter=adapter,
        table_metadata=table_metadata,
        history=st.session_state["query_history"],
        last_result_meta=st.session_state.get("last_result_meta"),
        exclude_questions=st.session_state.get("shown_recommendations", []),
        limit=rec_limit,
        auth_ctx=auth_ctx,
        user_id=auth_ctx.username,
    )
    if st.session_state.get("recommendation_schema_fp") != probe_bundle.schema_fingerprint:
        st.session_state["recommendation_schema_fp"] = probe_bundle.schema_fingerprint
        st.session_state["shown_recommendations"] = []
        probe_bundle = AgentOrchestrator(
            personalization_manager=pers_mgr
        ).recommend_queries(
            adapter=adapter,
            table_metadata=table_metadata,
            history=st.session_state["query_history"],
            last_result_meta=st.session_state.get("last_result_meta"),
            limit=rec_limit,
            auth_ctx=auth_ctx,
            user_id=auth_ctx.username,
        )

    cat_options = ["all"] + probe_bundle.categories_present
    selected_rec_cat = st.selectbox(
        "Filter recommendations by category",
        options=cat_options,
        format_func=lambda c: "All Categories" if c == "all" else c.replace("_", " ").title(),
        key="rec_category_filter",
    )
    if selected_rec_cat != "all":
        active_bundle = AgentOrchestrator().recommend_queries(
            adapter=adapter,
            table_metadata=table_metadata,
            history=st.session_state["query_history"],
            last_result_meta=st.session_state.get("last_result_meta"),
            exclude_questions=st.session_state.get("shown_recommendations", []),
            category_filter=selected_rec_cat,
            limit=rec_limit,
        )
    else:
        active_bundle = probe_bundle

    if active_bundle.recommendations:
        rec_cols = st.columns(min(len(active_bundle.recommendations), 2))
        for idx, rec in enumerate(active_bundle.recommendations):
            rec_dict = rec.to_dict()
            col = rec_cols[idx % len(rec_cols)]
            if col.button(
                f"[{rec_dict['category_label']}] {rec_dict['question']}",
                key=f"proactive_rec_{active_cid}_{probe_bundle.schema_fingerprint}_{idx}",
                help=rec_dict.get("rationale", ""),
                width="stretch",
            ):
                st.session_state["nl_question_input"] = rec_dict["question"]
                with st.spinner("Running recommended query..."):
                    try:
                        _submit_ask_prompt(
                            rec_dict["question"],
                            adapter=adapter,
                            model=model,
                            tokenizer=tokenizer,
                            device=device,
                            mode=mode,
                            llm_config=llm_config,
                            memory_manager=memory_manager,
                            active_cid=active_cid,
                            active_user_id=active_user_id,
                            active_conn_key=active_conn_key,
                        )
                    except Exception as error:
                        st.error(f"Unable to process recommendation: {error}")
                st.rerun()
    else:
        st.caption("Connect or populate tables to see schema-grounded query recommendations.")

    with st.expander("Voice Input & Output (Microphone & Speech)", expanded=False):
        v_col, tts_col = st.columns([2, 1])
        with v_col:
            try:
                recorded_audio = st.audio_input(
                    "Speak your database question",
                    key=f"voice_audio_{active_cid}",
                )
            except Exception as mic_err:
                recorded_audio = None
                st.warning(
                    f"Microphone recording is unavailable in this browser or context: {mic_err}"
                )
            st.caption(
                "Audio is processed transiently in memory for transcription and is not saved. "
                "If microphone access is blocked, allow mic permissions in your browser or type below."
            )
            if recorded_audio is not None:
                raw_audio = recorded_audio.getvalue()
                voice_agent = VoiceInteractionAgent()
                from agents.voice_agent import compute_audio_fingerprint

                audio_fp = compute_audio_fingerprint(raw_audio)
                if audio_fp and audio_fp != st.session_state.get("last_voice_audio_hash"):
                    st.session_state["last_voice_audio_hash"] = audio_fp
                    with st.spinner("Transcribing speech..."):
                        stt_res = voice_agent.transcribe(
                            raw_audio,
                            mime_type=getattr(recorded_audio, "type", "audio/wav"),
                        )
                    del raw_audio
                    if stt_res.status == "ok":
                        st.session_state["nl_question_input"] = stt_res.text
                        st.session_state["voice_recognized_notice"] = stt_res.text
                        st.rerun()
                    else:
                        st.warning(stt_res.error_message)
        with tts_col:
            st.checkbox(
                "Enable Voice Output",
                value=False,
                key="voice_output_enabled",
                help="Read assistant summaries and explanations aloud using your browser's speech synthesis.",
            )

    if st.session_state.get("voice_recognized_notice"):
        st.success(
            "Recognized speech loaded below — review or edit the text if needed, then click **Generate SQL**."
        )

    question = st.text_area(
        "Ask a question in plain English",
        key="nl_question_input",
        placeholder="Example: Show total sales per category in products ordered by total_value desc",
        height=90,
    )

    col_run, col_clear = st.columns([2, 1])
    run_clicked = col_run.button("Generate SQL", type="primary", width="stretch")
    if col_clear.button("Start Fresh Conversation", width="stretch"):
        created = memory_manager.start_conversation(
            active_user_id, active_conn_key, dialect=adapter.dialect
        )
        st.session_state["active_conversation_id"] = created["conversation_id"]
        _hydrate_session_from_conversation(
            memory_manager,
            created["conversation_id"],
            active_user_id,
            active_conn_key,
        )
        st.rerun()

    pending_state = st.session_state.get("pending_clarification")
    if pending_state and pending_state.get("conversation_id") in {"", active_cid}:
        st.info(
            f"Clarifying: **\"{pending_state.get('original_question', '')}\"** — "
            "select one of the options below, reply with your clarification, or enter a corrected question."
        )

    if run_clicked:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Running agent pipeline..."):
                try:
                    _submit_ask_prompt(
                        question,
                        adapter=adapter,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        mode=mode,
                        llm_config=llm_config,
                        memory_manager=memory_manager,
                        active_cid=active_cid,
                        active_user_id=active_user_id,
                        active_conn_key=active_conn_key,
                    )
                except Exception as error:
                    st.session_state.pop("last_generated_result", None)
                    st.session_state.pop("last_orchestrator_response", None)
                    st.error(f"Unable to process prompt: {error}")

    last_orch = st.session_state.get("last_orchestrator_response")
    if last_orch and st.session_state.get("voice_output_enabled"):
        resp_obj = last_orch["response"]
        spoken = (
            getattr(resp_obj, "text_response", "")
            or getattr(resp_obj, "explanation", "")
        )
        if getattr(resp_obj, "execution_result", None) is not None and getattr(resp_obj.execution_result, "summary", ""):
            spoken = resp_obj.execution_result.summary
        tts_html = build_browser_tts_html(spoken)
        if tts_html:
            components.html(tts_html, height=0)

    if last_orch:
        orch_res = last_orch["response"]
        iu_info = getattr(orch_res, "input_understanding", None)
        if iu_info:
            iu_status = "Ambiguous (Clarification Needed)" if iu_info.get("is_ambiguous") else {
                "success": (
                    "AI Normalized"
                    if iu_info.get("normalized_question") != iu_info.get("original_question")
                    else "AI Provider Responded (Input Unchanged)"
                ),
                "unchanged": "AI Provider Responded (Input Unchanged)",
                "unavailable": "Provider Unavailable",
                "bypassed": "Bypassed",
            }.get(iu_info.get("status"), "Status Unknown")
            with st.expander(f"AI Input Understanding ({iu_status})", expanded=bool(iu_info.get("used_llm") or iu_info.get("is_ambiguous"))):
                st.markdown(f"**Original Question:** {iu_info.get('original_question', '')}")
                st.markdown(f"**Normalized Question:** {iu_info.get('normalized_question', '')}")
                st.markdown(
                    f"**Detected Intent:** `{iu_info.get('intent', '')}` | "
                    f"**SQL Operation:** `{iu_info.get('operation', '')}` | "
                    f"**Provider:** `{iu_info.get('configured_provider') or iu_info.get('provider', '')}`"
                )
                # Confidence score with visual indicator
                confidence = iu_info.get("confidence", 0.0)
                conf_color = "🟢" if confidence >= 0.8 else "🟡" if confidence >= 0.5 else "🔴"
                st.markdown(f"**Confidence:** {conf_color} {confidence:.0%}")

                if iu_info.get("tables") or iu_info.get("columns"):
                    st.markdown(
                        f"**Tables:** {', '.join(iu_info.get('tables') or ['(none)'])} | "
                        f"**Columns:** {', '.join(iu_info.get('columns') or ['(none)'])}"
                    )
                if iu_info.get("assignments"):
                    st.markdown(f"**Assignments (SET):** `{iu_info['assignments']}`")
                if iu_info.get("conditions"):
                    st.markdown(f"**Conditions (WHERE):** `{iu_info['conditions']}`")
                if iu_info.get("ambiguities"):
                    st.warning("Ambiguities: " + "; ".join(iu_info["ambiguities"]))
                if iu_info.get("missing_information"):
                    st.warning("Missing info: " + "; ".join(iu_info["missing_information"]))
                if iu_info.get("error"):
                    st.error(f"Preprocessing unavailable: {iu_info['error']}")

                # Enhanced: View Understanding Details expander
                with st.expander("🔍 View Understanding Details", expanded=False):
                    # Schema Grounding Status
                    schema_refs = iu_info.get("schema_references", {})
                    if schema_refs:
                        st.markdown("**Schema Grounding Status:**")
                        for ref_type in ["tables", "columns", "assignments", "conditions"]:
                            refs = schema_refs.get(ref_type, [])
                            if refs:
                                matched_count = sum(1 for r in refs if r.get("matched"))
                                total_count = len(refs)
                                status_icon = "✅" if matched_count == total_count else "⚠️" if matched_count > 0 else "❌"
                                st.markdown(f"  {status_icon} **{ref_type.title()}:** {matched_count}/{total_count} verified")
                                for ref in refs:
                                    match_icon = "✓" if ref.get("matched") else "✗"
                                    verified = ref.get("verified") or "—"
                                    st.caption(f"    {match_icon} `{ref.get('raw')}` → `{verified}`" + (f" (table: {ref.get('table')})" if ref.get('table') else ""))

                    # Value Types
                    value_types = iu_info.get("value_types", {})
                    if value_types:
                        st.markdown("**Value Types:**")
                        for col, vtype in value_types.items():
                            st.caption(f"  `{col}`: {vtype}")

                    # Conversation Context
                    if iu_info.get("conversation_context_used"):
                        st.markdown("**Conversation Context:** Used ✅")
                    else:
                        st.markdown("**Conversation Context:** Not used")

                    # Structured Instruction
                    if iu_info.get("structured_instruction"):
                        st.markdown("**Structured Instruction:**")
                        st.code(iu_info["structured_instruction"], language="text")

                    # Full JSON
                    st.markdown("**Full Structured Representation:**")
                    st.json(iu_info)
        if orch_res.answer_type == "text":
            st.caption(f"**Intent:** `{orch_res.intent}` | **Engine:** {orch_res.engine}")
            st.info(orch_res.text_response)
            _render_agent_trace(orch_res.agent_trace)
        elif orch_res.answer_type == "forecast":
            fc = getattr(orch_res, "forecast", None) or {}
            st.caption(
                f"**Intent:** `{orch_res.intent}` | **Engine:** {orch_res.engine} | "
                f"**Method:** `{fc.get('method', 'none')}`"
            )
            if fc.get("status") != "ok":
                st.warning(fc.get("narrative") or orch_res.text_response)
                for lim in fc.get("limitations") or []:
                    st.caption(f"- {lim}")
            else:
                st.info(fc.get("narrative") or orch_res.text_response)
                st.caption(fc.get("disclaimer", ""))
                combined = fc.get("combined_series") or []
                if combined:
                    fc_df = pd.DataFrame(combined)
                    st.subheader("Historical & Forecasted Trend")
                    chart_cols = [c for c in ("actual", "predicted", "lower_95", "upper_95") if c in fc_df.columns]
                    if chart_cols and "period" in fc_df.columns:
                        st.line_chart(fc_df.set_index("period")[chart_cols])
                    st.dataframe(fc_df, width="stretch")
                with st.expander("Forecast Assumptions, Method & Uncertainty", expanded=False):
                    if fc.get("selection_reason"):
                        st.markdown(f"**Method selection:** {fc['selection_reason']}")
                    if fc.get("assumptions"):
                        st.markdown("**Assumptions:**")
                        for item in fc["assumptions"]:
                            st.markdown(f"- {item}")
                    if fc.get("limitations"):
                        st.markdown("**Limitations & Uncertainty:**")
                        for item in fc["limitations"]:
                            st.markdown(f"- {item}")
                    if fc.get("sql_used"):
                        st.code(fc["sql_used"], language="sql")
                fc_followups = fc.get("follow_up_prompts") or []
                if fc_followups:
                    st.markdown("**Ask About This Forecast**")
                    fc_cols = st.columns(min(len(fc_followups), 2))
                    for idx, fc_q in enumerate(fc_followups):
                        col = fc_cols[idx % len(fc_cols)]
                        if col.button(
                            fc_q,
                            key=f"forecast_followup_{active_cid}_{idx}",
                            width="stretch",
                        ):
                            st.session_state["nl_question_input"] = fc_q
                            with st.spinner("Processing forecast question..."):
                                try:
                                    _submit_ask_prompt(
                                        fc_q,
                                        adapter=adapter,
                                        model=model,
                                        tokenizer=tokenizer,
                                        device=device,
                                        mode=mode,
                                        llm_config=llm_config,
                                        memory_manager=memory_manager,
                                        active_cid=active_cid,
                                        active_user_id=active_user_id,
                                        active_conn_key=active_conn_key,
                                    )
                                except Exception as error:
                                    st.error(f"Unable to process forecast follow-up: {error}")
                            st.rerun()
            _render_agent_trace(orch_res.agent_trace)
        elif orch_res.answer_type == "report":
            rep = getattr(orch_res, "report", None) or {}
            st.caption(
                f"**Intent:** `{orch_res.intent}` | **Engine:** {orch_res.engine} | "
                f"**Database:** `{rep.get('database_context', '')}`"
            )
            if rep.get("status") != "ok":
                st.warning(rep.get("error_message") or orch_res.text_response)
            else:
                st.subheader(rep.get("title") or "Generated Analytical Report")
                filters_txt = ", ".join(rep.get("filters_applied") or []) or "None"
                st.caption(
                    f"Generated: {rep.get('generated_at', '')} | "
                    f"Filters: {filters_txt} | Rows: {rep.get('total_rows', 0)}"
                )
                st.info(rep.get("summary") or orch_res.text_response)

                ins_list = rep.get("insights") or []
                if ins_list:
                    with st.expander(f"Discovered Insights ({len(ins_list)})", expanded=True):
                        for item in ins_list:
                            st.markdown(f"- **{item.get('title', 'Insight')}:** {item.get('observation', '')}")

                col_prev_chart, col_prev_tbl = st.columns([1.1, 1])
                with col_prev_chart:
                    if rep.get("chart_png_bytes"):
                        st.image(rep["chart_png_bytes"], caption="Report Chart Preview", width="stretch")
                with col_prev_tbl:
                    if rep.get("columns") and rep.get("preview_rows"):
                        prev_df = pd.DataFrame(rep["preview_rows"], columns=rep["columns"])
                        st.dataframe(prev_df, width="stretch")

                if rep.get("sql_used"):
                    with st.expander("Generated SQL Query", expanded=False):
                        st.code(rep["sql_used"], language="sql")

                dl_cols = st.columns(2)
                if rep.get("pdf_bytes"):
                    dl_cols[0].download_button(
                        "Download PDF Report",
                        data=rep["pdf_bytes"],
                        file_name="analytical_report.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                if rep.get("xlsx_bytes"):
                    dl_cols[1].download_button(
                        "Download Excel Report (.xlsx)",
                        data=rep["xlsx_bytes"],
                        file_name="analytical_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        width="stretch",
                    )
            _render_agent_trace(orch_res.agent_trace)
        elif orch_res.answer_type == "clarification":
            st.caption(f"**Intent:** `{orch_res.intent}`")
            st.warning(orch_res.text_response)
            options = getattr(orch_res, "clarification_options", None) or []
            if options:
                st.markdown("**Choose an interpretation:**")
                opt_cols = st.columns(min(len(options), 3))
                for idx, opt in enumerate(options):
                    col = opt_cols[idx % len(opt_cols)]
                    if col.button(
                        opt["label"],
                        key=f"clarify_opt_{active_cid}_{opt['option_id']}_{idx}",
                        help=opt.get("description") or opt.get("resolved_question", ""),
                        width="stretch",
                    ):
                        with st.spinner("Resolving clarification and generating SQL..."):
                            try:
                                _submit_ask_prompt(
                                    opt["label"],
                                    adapter=adapter,
                                    model=model,
                                    tokenizer=tokenizer,
                                    device=device,
                                    mode=mode,
                                    llm_config=llm_config,
                                    memory_manager=memory_manager,
                                    active_cid=active_cid,
                                    active_user_id=active_user_id,
                                    active_conn_key=active_conn_key,
                                )
                            except Exception as error:
                                st.error(f"Unable to process clarification: {error}")
                        st.rerun()
            if st.button("Cancel clarification", key=f"cancel_clarify_{active_cid}"):
                st.session_state.pop("pending_clarification", None)
                st.session_state.pop("last_orchestrator_response", None)
                st.rerun()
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
        opt_info = (
            getattr(last_orch["response"], "optimization", None)
            if last_orch
            else None
        )
        if opt_info and opt_info.get("status") in {"ok", "no_issues"}:
            findings = opt_info.get("findings") or []
            idx_sugs = opt_info.get("index_suggestions") or []
            has_alt = bool(opt_info.get("has_optimized_alternative") and opt_info.get("optimized_validated"))
            exp_label = (
                f"Query Optimization Advisor ({len(findings)} finding(s)"
                + (", optimized SQL available)" if has_alt else ")")
            )
            with st.expander(exp_label, expanded=has_alt):
                st.caption(opt_info.get("comparison_summary", ""))
                for f in findings:
                    st.markdown(f"- **[{f.get('severity', 'info').upper()}] {f.get('message', '')}** — {f.get('recommendation', '')}")
                for idx_s in idx_sugs:
                    st.caption(f"Index note: {idx_s}")
                if opt_info.get("execution_plan"):
                    st.markdown(f"**Execution Plan ({opt_info.get('plan_backend', 'DB')}):**")
                    st.dataframe(pd.DataFrame(opt_info["execution_plan"]), width="stretch")
                elif opt_info.get("plan_note"):
                    st.caption(opt_info["plan_note"])
                if has_alt:
                    c_orig, c_opt = st.columns(2)
                    with c_orig:
                        st.markdown("**Original SQL**")
                        st.code(opt_info["original_sql"], language="sql")
                    with c_opt:
                        st.markdown("**Validated Optimized SQL**")
                        st.code(opt_info["optimized_sql"], language="sql")
                    b_use, b_bench = st.columns(2)
                    if b_use.button("Use Optimized SQL", key=f"use_opt_sql_{active_cid}", width="stretch"):
                        st.session_state["editable_sql_box"] = opt_info["optimized_sql"]
                        st.rerun()
                    if b_bench.button("Measure & Compare Performance", key=f"bench_opt_sql_{active_cid}", width="stretch"):
                        try:
                            bench = AgentOrchestrator(
                                health_monitor=get_health_monitor(active_conn_key)
                            ).compare_query_performance(
                                opt_info["original_sql"],
                                opt_info["optimized_sql"],
                                adapter,
                                approved=True,
                                auth_ctx=auth_ctx,
                                rbac_manager=rbac_mgr,
                            )
                            st.info(bench["comparison_summary"])
                        except Exception as bench_err:
                            st.error(f"Performance comparison blocked or failed: {bench_err}")
        mem_hits = last_res.get("memory_hits") or {}
        if mem_hits:
            st.caption(
                f"**Memory retrieved:** {mem_hits.get('short_term', 0)} short-term turn(s), "
                f"{mem_hits.get('long_term', 0)} long-term relevant turn(s)"
            )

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
                        execution_result = AgentOrchestrator(
                            health_monitor=get_health_monitor(active_conn_key),
                            personalization_manager=pers_mgr,
                        ).execute_read(
                            active_sql,
                            adapter,
                            approved=True,
                            response=last_orch["response"] if last_orch else None,
                            config=AgentConfig(timeout_seconds=45.0),
                            question=last_res["question"],
                            llm_config=llm_config,
                            memory_manager=memory_manager,
                            user_id=active_user_id,
                            connection_key=active_conn_key,
                            recommendation_limit=int(st.session_state.get("recommendation_limit", 4)),
                            exclude_recommendations=st.session_state.get("shown_recommendations", []),
                            anomaly_config=AnomalyConfig(
                                method=st.session_state.get("anomaly_method", "auto"),
                                iqr_multiplier=float(st.session_state.get("anomaly_iqr_mult", 1.5)),
                                z_threshold=float(st.session_state.get("anomaly_z_thresh", 2.5)),
                            ),
                            auth_ctx=auth_ctx,
                            rbac_manager=rbac_mgr,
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
                        turns_now = memory_manager.get_conversation_turns(
                            active_cid, active_user_id, active_conn_key
                        )
                        st.session_state["query_history"] = [
                            {
                                "turn_id": t["turn_id"],
                                "question": t["question"],
                                "sql": t.get("sql_query", ""),
                                "engine": t.get("engine", ""),
                                "execution_status": t.get("execution_status", ""),
                                "result_summary": t.get("result_summary", ""),
                                "result_metadata": t.get("result_metadata", {}),
                                "created_at": t.get("created_at", ""),
                            }
                            for t in turns_now
                            if t.get("execution_status") not in {"failed", "rejected"}
                        ]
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
                    memory_manager=memory_manager,
                    user_id=active_user_id,
                    connection_key=active_conn_key,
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
            insight_followups = (
                (getattr(last_execution["result"], "insights", None) or {}).get("follow_up_prompts")
                or []
            )
            if insight_followups:
                st.markdown("**Ask About Discovered Insights**")
                ins_cols = st.columns(min(len(insight_followups), 2))
                for idx, ins_q in enumerate(insight_followups):
                    col = ins_cols[idx % len(ins_cols)]
                    if col.button(
                        ins_q,
                        key=f"insight_followup_{active_cid}_{idx}",
                        width="stretch",
                    ):
                        st.session_state["nl_question_input"] = ins_q
                        with st.spinner("Running insight follow-up..."):
                            try:
                                _submit_ask_prompt(
                                    ins_q,
                                    adapter=adapter,
                                    model=model,
                                    tokenizer=tokenizer,
                                    device=device,
                                    mode=mode,
                                    llm_config=llm_config,
                                    memory_manager=memory_manager,
                                    active_cid=active_cid,
                                    active_user_id=active_user_id,
                                    active_conn_key=active_conn_key,
                                )
                            except Exception as error:
                                st.error(f"Unable to process insight follow-up: {error}")
                        st.rerun()
            anomaly_followups = (
                (getattr(last_execution["result"], "anomalies", None) or {}).get("follow_up_prompts")
                or []
            )
            if anomaly_followups:
                st.markdown("**Investigate Flagged Records**")
                anom_cols = st.columns(min(len(anomaly_followups), 2))
                for idx, anom_q in enumerate(anomaly_followups):
                    col = anom_cols[idx % len(anom_cols)]
                    if col.button(
                        anom_q,
                        key=f"anomaly_followup_{active_cid}_{idx}",
                        width="stretch",
                    ):
                        st.session_state["nl_question_input"] = anom_q
                        with st.spinner("Investigating flagged anomaly..."):
                            try:
                                _submit_ask_prompt(
                                    anom_q,
                                    adapter=adapter,
                                    model=model,
                                    tokenizer=tokenizer,
                                    device=device,
                                    mode=mode,
                                    llm_config=llm_config,
                                    memory_manager=memory_manager,
                                    active_cid=active_cid,
                                    active_user_id=active_user_id,
                                    active_conn_key=active_conn_key,
                                )
                            except Exception as error:
                                st.error(f"Unable to investigate anomaly: {error}")
                        st.rerun()
            drill_downs = (
                getattr(last_orch["response"], "drill_down_suggestions", None)
                if last_orch
                else None
            ) or []
            if drill_downs:
                st.markdown("**Explore & Drill Down**")
                dd_cols = st.columns(min(len(drill_downs), 2))
                for idx, dd_q in enumerate(drill_downs):
                    col = dd_cols[idx % len(dd_cols)]
                    if col.button(
                        dd_q,
                        key=f"drill_down_{active_cid}_{idx}",
                        width="stretch",
                    ):
                        st.session_state["nl_question_input"] = dd_q
                        with st.spinner("Running exploration step..."):
                            try:
                                _submit_ask_prompt(
                                    dd_q,
                                    adapter=adapter,
                                    model=model,
                                    tokenizer=tokenizer,
                                    device=device,
                                    mode=mode,
                                    llm_config=llm_config,
                                    memory_manager=memory_manager,
                                    active_cid=active_cid,
                                    active_user_id=active_user_id,
                                    active_conn_key=active_conn_key,
                                )
                            except Exception as error:
                                st.error(f"Unable to run exploration step: {error}")
                        st.rerun()

            if len(st.session_state.get("query_history", [])) > 1:
                trail_turns = [t for t in st.session_state["query_history"] if t.get("sql")][-6:]
                if len(trail_turns) > 1:
                    st.markdown("**Exploration Trail (Return to Previous Stage)**")
                    trail_cols = st.columns(len(trail_turns))
                    for t_idx, t_item in enumerate(trail_turns):
                        lbl = t_item["question"][:28] + ("..." if len(t_item["question"]) > 28 else "")
                        if trail_cols[t_idx].button(
                            f"{t_idx + 1}. {lbl}",
                            key=f"trail_{active_cid}_{t_item.get('turn_id', t_idx)}",
                            width="stretch",
                        ):
                            st.session_state["nl_question_input"] = t_item["question"]
                            st.session_state["editable_sql_box"] = t_item["sql"]
                            st.session_state["last_generated_result"] = {
                                "question": t_item["question"],
                                "sql": t_item["sql"],
                                "engine": t_item.get("engine", "ExplorationTrail"),
                                "explanation": f"Returned to exploration stage {t_idx + 1}: {t_item['question']}",
                                "attempts": 1,
                                "intent": "follow_up",
                                "agent_trace": [],
                                "memory_hits": {},
                            }
                            st.rerun()

            post_recs = (
                getattr(last_orch["response"], "recommendations", None)
                if last_orch
                else None
            ) or []
            if post_recs:
                st.markdown("**Recommended Next Questions**")
                post_cols = st.columns(min(len(post_recs), 2))
                for idx, rec_dict in enumerate(post_recs):
                    col = post_cols[idx % len(post_cols)]
                    if col.button(
                        f"[{rec_dict['category_label']}] {rec_dict['question']}",
                        key=f"post_result_rec_{active_cid}_{idx}",
                        help=rec_dict.get("rationale", ""),
                        width="stretch",
                    ):
                        st.session_state["nl_question_input"] = rec_dict["question"]
                        with st.spinner("Running recommended follow-up..."):
                            try:
                                _submit_ask_prompt(
                                    rec_dict["question"],
                                    adapter=adapter,
                                    model=model,
                                    tokenizer=tokenizer,
                                    device=device,
                                    mode=mode,
                                    llm_config=llm_config,
                                    memory_manager=memory_manager,
                                    active_cid=active_cid,
                                    active_user_id=active_user_id,
                                    active_conn_key=active_conn_key,
                                )
                            except Exception as error:
                                st.error(f"Unable to process recommendation: {error}")
                        st.rerun()

        _render_agent_trace(last_res.get("agent_trace"))

    if st.session_state["query_history"]:
        with st.expander(f"Conversation History ({len(st.session_state['query_history'])} turns)", expanded=False):
            for turn in reversed(st.session_state["query_history"][-12:]):
                status_badge = turn.get("execution_status", "recorded")
                meta = turn.get("result_metadata") or {}
                meta_parts = []
                if "row_count" in meta:
                    meta_parts.append(f"rows={meta['row_count']}")
                if "affected_rows" in meta:
                    meta_parts.append(f"affected={meta['affected_rows']}")
                meta_text = f" | {', '.join(meta_parts)}" if meta_parts else ""
                st.markdown(
                    f"**Q:** {turn['question']}  \n"
                    f"*Engine:* `{turn.get('engine', '')}` | *Status:* `{status_badge}`{meta_text}"
                )
                if turn.get("sql"):
                    st.code(turn["sql"], language="sql")
                if turn.get("result_summary"):
                    st.caption(f"Summary: {turn['result_summary']}")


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
                            if not auth_ctx.has_operation("update") or not auth_ctx.is_table_allowed(selected_table):
                                raise PermissionError("Access denied for UPDATE on this table.")
                            affected = adapter.update_table_row(selected_table, key_values, changes)
                            rbac_mgr.log_audit(auth_ctx.username, auth_ctx.role, "WRITE_EXECUTED", "allowed", [selected_table], detail=f"Studio UPDATE affected={affected}")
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
                    if not auth_ctx.has_operation("insert") or not auth_ctx.is_table_allowed(selected_table):
                        raise PermissionError("Access denied for INSERT on this table.")
                    affected = adapter.insert_table_row(selected_table, values)
                    rbac_mgr.log_audit(auth_ctx.username, auth_ctx.role, "WRITE_EXECUTED", "allowed", [selected_table], detail=f"Studio INSERT affected={affected}")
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
                    if not auth_ctx.has_operation("delete") or not auth_ctx.is_table_allowed(selected_table):
                        raise PermissionError("Access denied for DELETE on this table.")
                    affected = adapter.delete_table_row(selected_table, key_values)
                    rbac_mgr.log_audit(auth_ctx.username, auth_ctx.role, "WRITE_EXECUTED", "allowed", [selected_table], detail=f"Studio DELETE affected={affected}")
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
        schema = auth_ctx.filter_schema(adapter.get_schema())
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

if tab_admin is not None:
    with tab_admin:
        st.header("Role-Based Access Management & Audit Log")
        if auth_ctx.has_operation("manage_users"):
            st.subheader("Users & Permissions")
            users_list = rbac_mgr.list_users(auth_ctx)
            st.dataframe(pd.DataFrame(users_list), width="stretch")

            col_u1, col_u2 = st.columns(2)
            with col_u1:
                st.markdown("**Create User**")
                with st.form("admin_create_user_form"):
                    new_uname = st.text_input("Username")
                    new_pw = st.text_input("Password", type="password")
                    new_role = st.selectbox("Role", options=list(VALID_ROLES), index=3)
                    new_allowed = st.text_input("Allowed tables (comma-separated or *)", value="*")
                    new_denied = st.text_input("Denied tables (comma-separated)", value="")
                    create_sub = st.form_submit_button("Create User", type="primary")
                if create_sub:
                    try:
                        allow_list = [t.strip() for t in new_allowed.split(",") if t.strip()] or ["*"]
                        deny_list = [t.strip() for t in new_denied.split(",") if t.strip()]
                        rbac_mgr.create_user(
                            new_uname,
                            new_pw,
                            role=new_role,
                            allowed_tables=allow_list,
                            denied_tables=deny_list,
                            acting_user=auth_ctx,
                        )
                        st.success(f"Created user `{new_uname}` with role `{new_role}`.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Unable to create user: {exc}")

            with col_u2:
                st.markdown("**Update User Permissions**")
                usernames = [u["username"] for u in users_list]
                if usernames:
                    with st.form("admin_update_user_form"):
                        target_u = st.selectbox("Select User", options=usernames)
                        upd_role = st.selectbox("New Role", options=list(VALID_ROLES))
                        upd_allowed = st.text_input("Allowed tables (comma-separated or *)", value="*")
                        upd_denied = st.text_input("Denied tables (comma-separated)", value="")
                        upd_active = st.checkbox("Account active", value=True)
                        upd_sub = st.form_submit_button("Update Permissions")
                    if upd_sub:
                        try:
                            allow_list = [t.strip() for t in upd_allowed.split(",") if t.strip()] or ["*"]
                            deny_list = [t.strip() for t in upd_denied.split(",") if t.strip()]
                            rbac_mgr.update_user_permissions(
                                auth_ctx,
                                target_u,
                                role=upd_role,
                                allowed_tables=allow_list,
                                denied_tables=deny_list,
                                is_active=upd_active,
                            )
                            st.success(f"Updated permissions for `{target_u}`.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Unable to update permissions: {exc}")

        if auth_ctx.has_operation("view_audit_log"):
            st.divider()
            st.subheader("Database Operation Audit Log")
            audit_rows = rbac_mgr.get_audit_logs(auth_ctx, limit=100)
            if audit_rows:
                st.dataframe(pd.DataFrame(audit_rows), width="stretch")
            else:
                st.info("No audit log events recorded yet.")
