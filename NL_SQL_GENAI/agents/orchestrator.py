import time

from agents.ambiguity_agent import (
    AmbiguityDetectionAgent,
    ClarificationOption,
    PendingClarification,
)
from agents.base import (
    AgentConfig,
    AgentContext,
    AgentLogEntry,
    AgentTimeoutError,
    run_with_timeout,
    sanitize_log_message,
)
from agents.correction_agent import SQLCorrectionAgent
from agents.context_agent import ConversationContextManager
from agents.execution_agent import SQLExecutionAgent
from agents.explanation_agent import SQLExplanationAgent
from agents.exploration_agent import ConversationalExplorationAgent
from agents.generation_agent import SQLGenerationAgent
from agents.input_understanding_agent import AIInputUnderstandingAgent
from agents.intent_agent import (
    INTENT_AMBIGUOUS,
    INTENT_FORECAST,
    INTENT_GENERAL_QUESTION,
    INTENT_REPORT,
    INTENT_SQL_EXPLANATION,
    INTENT_UNSUPPORTED,
    IntentDetectionAgent,
)
from agents.optimization_agent import QueryOptimizationAgent
from agents.predictive_agent import PredictiveAnalyticsAgent
from agents.recommendation_agent import QueryRecommendationAgent
from agents.report_agent import ReportGenerationAgent
from agents.response_agent import ResponseAgent
from agents.schema_agent import DatabaseSchemaAgent
from agents.validation_agent import SQLValidationAgent
from database.health_monitor import DatabaseHealthMonitor


class AgentOrchestrator:
    """Coordinates modular NL-to-SQL and general-prompt agents with loop, timeout, and safety guards."""

    def __init__(
        self,
        intent_agent=None,
        schema_agent=None,
        generation_agent=None,
        validation_agent=None,
        correction_agent=None,
        explanation_agent=None,
        response_agent=None,
        execution_agent=None,
        context_agent=None,
        ambiguity_agent=None,
        recommendation_agent=None,
        predictive_agent=None,
        exploration_agent=None,
        report_agent=None,
        health_monitor=None,
        optimization_agent=None,
        personalization_manager=None,
        input_understanding_agent=None,
    ):
        self.intent_agent = intent_agent or IntentDetectionAgent()
        self.schema_agent = schema_agent or DatabaseSchemaAgent()
        self.generation_agent = generation_agent or SQLGenerationAgent()
        self.validation_agent = validation_agent or SQLValidationAgent()
        self.correction_agent = correction_agent or SQLCorrectionAgent()
        self.explanation_agent = explanation_agent or SQLExplanationAgent()
        self.response_agent = response_agent or ResponseAgent()
        self.execution_agent = execution_agent or SQLExecutionAgent()
        self.context_agent = context_agent or ConversationContextManager()
        self.ambiguity_agent = ambiguity_agent or AmbiguityDetectionAgent()
        self.recommendation_agent = recommendation_agent or QueryRecommendationAgent()
        self.predictive_agent = predictive_agent or PredictiveAnalyticsAgent(
            validation_agent=self.validation_agent
        )
        self.exploration_agent = exploration_agent or ConversationalExplorationAgent()
        self.report_agent = report_agent or ReportGenerationAgent(
            validation_agent=self.validation_agent,
            execution_agent=self.execution_agent,
            explanation_agent=self.explanation_agent,
        )
        self.health_monitor = health_monitor or DatabaseHealthMonitor()
        self.optimization_agent = optimization_agent or QueryOptimizationAgent(
            validation_agent=self.validation_agent
        )
        self.personalization_manager = personalization_manager
        self.input_understanding_agent = input_understanding_agent or AIInputUnderstandingAgent()

    def recommend_queries(
        self,
        adapter=None,
        schema=None,
        table_metadata=None,
        foreign_keys=None,
        history=None,
        last_question="",
        last_sql="",
        last_result_meta=None,
        memory_context=None,
        exclude_questions=None,
        category_filter=None,
        limit=4,
        auth_ctx=None,
        user_id=None,
        personalization_manager=None,
    ):
        """Generate proactive, schema-grounded query recommendations."""
        active_schema = schema
        if auth_ctx is not None:
            if active_schema is None and adapter is not None:
                active_schema = adapter.get_schema()
            if active_schema is not None:
                active_schema = auth_ctx.filter_schema(active_schema)
        mgr = personalization_manager or self.personalization_manager
        eff_user = auth_ctx.username if auth_ctx is not None else user_id
        user_prefs = mgr.get_preferences(eff_user) if (mgr is not None and eff_user) else None
        return self.recommendation_agent.recommend(
            adapter=adapter,
            schema=active_schema,
            table_metadata=table_metadata,
            foreign_keys=foreign_keys,
            history=history,
            last_question=last_question,
            last_sql=last_sql,
            last_result_meta=last_result_meta,
            memory_context=memory_context,
            exclude_questions=exclude_questions,
            category_filter=category_filter,
            limit=limit,
            user_prefs=user_prefs,
        )

    def _record_memory_turn(
        self,
        memory_manager,
        memory_ctx,
        user_id,
        connection_key,
        dialect,
        question,
        resp,
    ):
        if memory_manager is None:
            return resp
        cid = memory_ctx.conversation_id if memory_ctx is not None else resp.conversation_id
        if resp.answer_type == "sql" and resp.validation_passed:
            exec_status = "generated"
            assistant_text = resp.explanation
        elif resp.answer_type == "text":
            exec_status = "answered"
            assistant_text = resp.text_response
        elif resp.answer_type == "forecast":
            exec_status = "executed" if resp.status == "ok" else "insufficient_data"
            assistant_text = resp.text_response
        elif resp.answer_type == "report":
            exec_status = "executed" if resp.status == "ok" else "failed"
            assistant_text = resp.text_response
        elif resp.answer_type == "clarification":
            exec_status = "needs_clarification"
            assistant_text = resp.text_response
        else:
            exec_status = "rejected"
            assistant_text = resp.text_response

        turn_meta = {"tables_used": resp.relevant_tables} if resp.relevant_tables else {}
        if resp.answer_type == "forecast" and resp.forecast:
            fc = resp.forecast
            turn_meta["forecast_summary"] = fc.get("narrative", "")
            turn_meta["forecast_method"] = fc.get("method", "")
            turn_meta["forecast_selection_reason"] = fc.get("selection_reason", "")
            turn_meta["forecast_assumptions"] = fc.get("assumptions", [])
            turn_meta["forecast_limitations"] = fc.get("limitations", [])
            turn_meta["forecast_points"] = fc.get("forecasts", [])
            turn_meta["forecast_disclaimer"] = fc.get("disclaimer", "")

        stored_cid, turn_id = memory_manager.record_turn(
            conversation_id=cid,
            user_id=user_id,
            connection_key=connection_key,
            question=question,
            intent=resp.intent,
            answer_type=resp.answer_type,
            assistant_response=assistant_text,
            sql_query=resp.sql,
            engine=resp.engine,
            execution_status=exec_status,
            result_metadata=turn_meta or None,
            dialect=dialect,
        )
        resp.conversation_id = stored_cid
        resp.turn_id = turn_id
        if memory_ctx is not None:
            resp.memory_hits = {
                "short_term": len(memory_ctx.short_term_turns),
                "long_term": len(memory_ctx.long_term_turns),
            }
        return resp

    def execute_read(
        self,
        sql,
        adapter,
        approved=False,
        response=None,
        config=None,
        row_limit=500,
        question=None,
        llm_config=None,
        memory_manager=None,
        user_id=None,
        connection_key=None,
        pending_clarification=None,
        recommendation_limit=4,
        exclude_recommendations=None,
        anomaly_config=None,
        auth_ctx=None,
        rbac_manager=None,
        personalization_manager=None,
        preprocess_llm_config=None,
        enable_input_understanding=True,
    ):
        """Run the execution stage only after explicit approval and record its outcome."""
        cfg = config or AgentConfig()
        mgr = personalization_manager or self.personalization_manager
        eff_user = auth_ctx.username if auth_ctx is not None else user_id
        user_prefs = mgr.get_preferences(eff_user) if (mgr is not None and eff_user) else None
        started = time.perf_counter()
        try:
            result = run_with_timeout(
                self.execution_agent.run,
                cfg.timeout_seconds,
                sql,
                adapter,
                approved=approved,
                row_limit=row_limit,
                auth_ctx=auth_ctx,
                rbac_manager=rbac_manager,
            )
            exec_ms = (time.perf_counter() - started) * 1000.0
            if self.health_monitor is not None:
                self.health_monitor.record_query_execution(sql, exec_ms, success=True)
        except Exception as exc:
            exec_ms = (time.perf_counter() - started) * 1000.0
            if self.health_monitor is not None:
                self.health_monitor.record_query_execution(sql, exec_ms, success=False, exc=exc)
            if response is not None:
                response.agent_trace.append(
                    AgentLogEntry(
                        agent=self.execution_agent.name,
                        status="timeout" if isinstance(exc, AgentTimeoutError) else "error",
                        duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        detail=sanitize_log_message(exc),
                    )
                )
                if memory_manager is not None and response.turn_id and response.conversation_id:
                    memory_manager.update_execution_outcome(
                        turn_id=response.turn_id,
                        conversation_id=response.conversation_id,
                        user_id=user_id,
                        connection_key=connection_key,
                        execution_status="failed",
                        result_summary=sanitize_log_message(exc),
                        sql_query=sql,
                    )
            raise

        if question is not None:
            interpretation_started = time.perf_counter()
            try:
                interp_kwargs = {"llm_config": llm_config}
                if anomaly_config is not None:
                    interp_kwargs["anomaly_config"] = anomaly_config
                if user_prefs is not None:
                    interp_kwargs["user_prefs"] = user_prefs
                result.summary = run_with_timeout(
                    self.explanation_agent.interpret_results,
                    cfg.timeout_seconds,
                    question,
                    sql,
                    result,
                    **interp_kwargs,
                )
            except Exception as exc:
                result.summary_error = sanitize_log_message(exc)
                if response is not None:
                    response.agent_trace.append(
                        AgentLogEntry(
                            agent=self.explanation_agent.name,
                            status="timeout" if isinstance(exc, AgentTimeoutError) else "error",
                            duration_ms=round(
                                (time.perf_counter() - interpretation_started) * 1000.0,
                                2,
                            ),
                            detail=sanitize_log_message(exc),
                        )
                    )
            else:
                if response is not None:
                    response.agent_trace.append(
                        AgentLogEntry(
                            agent=self.explanation_agent.name,
                            status="ok",
                            duration_ms=round(
                                (time.perf_counter() - interpretation_started) * 1000.0,
                                2,
                            ),
                            detail="Interpreted executed result metadata.",
                        )
                    )

        if response is not None:
            response.execution_result = result
            response.execution_allowed = True
            try:
                rec_started = time.perf_counter()
                bundle = self.recommendation_agent.recommend(
                    adapter=adapter,
                    schema=auth_ctx.filter_schema(adapter.get_schema()) if auth_ctx is not None else None,
                    last_question=question or "",
                    last_sql=sql,
                    last_result_meta={
                        "row_count": len(result.rows),
                        "columns": list(result.columns),
                        "truncated": result.truncated,
                    },
                    exclude_questions=exclude_recommendations,
                    limit=recommendation_limit,
                    user_prefs=user_prefs,
                )
                response.recommendations = [r.to_dict() for r in bundle.recommendations]
                try:
                    response.drill_down_suggestions = self.exploration_agent.suggest_drill_downs(
                        question=question or "",
                        sql=sql,
                        full_schema=adapter.get_schema(),
                        execution_result=result,
                    )
                except Exception:
                    response.drill_down_suggestions = []
                response.agent_trace.append(
                    AgentLogEntry(
                        agent=self.recommendation_agent.name,
                        status="ok",
                        duration_ms=round((time.perf_counter() - rec_started) * 1000.0, 2),
                        detail=f"post_result_recommendations={len(response.recommendations)}",
                    )
                )
            except Exception:
                pass
            response.agent_trace.append(
                AgentLogEntry(
                    agent=self.execution_agent.name,
                    status="ok",
                    duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    detail=(
                        f"rows={len(result.rows)}, limit={result.row_limit}, "
                        f"truncated={result.truncated}"
                    ),
                )
            )
            if memory_manager is not None and response.turn_id and response.conversation_id:
                memory_manager.update_execution_outcome(
                    turn_id=response.turn_id,
                    conversation_id=response.conversation_id,
                    user_id=user_id,
                    connection_key=connection_key,
                    execution_status="executed",
                    result_metadata={
                        "row_count": len(result.rows),
                        "columns": list(result.columns),
                        "truncated": result.truncated,
                        "row_limit": result.row_limit,
                        "insights_narrative": (result.insights or {}).get("narrative", ""),
                        "insights_items": ((result.insights or {}).get("insights") or [])[:4],
                        "anomalies_summary": (result.anomalies or {}).get("summary", ""),
                        "anomalies_items": ((result.anomalies or {}).get("anomalies") or [])[:4],
                    },
                    result_summary=result.summary or "",
                    sql_query=sql,
                )
        return result

    def execute_write(
        self,
        sql,
        adapter,
        approved=False,
        write_enabled=False,
        destructive_confirmed=False,
        response=None,
        config=None,
        memory_manager=None,
        user_id=None,
        connection_key=None,
        pending_clarification=None,
        auth_ctx=None,
        rbac_manager=None,
    ):
        """Run an approved, freshly validated write statement and record its outcome."""
        cfg = config or AgentConfig()
        started = time.perf_counter()
        try:
            affected = run_with_timeout(
                self.execution_agent.run_write,
                cfg.timeout_seconds,
                sql,
                adapter,
                approved=approved,
                write_enabled=write_enabled,
                destructive_confirmed=destructive_confirmed,
                auth_ctx=auth_ctx,
                rbac_manager=rbac_manager,
            )
        except Exception as exc:
            if response is not None:
                response.agent_trace.append(
                    AgentLogEntry(
                        agent=self.execution_agent.name,
                        status="timeout" if isinstance(exc, AgentTimeoutError) else "error",
                        duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        detail=sanitize_log_message(exc),
                    )
                )
                if memory_manager is not None and response.turn_id and response.conversation_id:
                    memory_manager.update_execution_outcome(
                        turn_id=response.turn_id,
                        conversation_id=response.conversation_id,
                        user_id=user_id,
                        connection_key=connection_key,
                        execution_status="failed",
                        result_summary=sanitize_log_message(exc),
                        sql_query=sql,
                    )
            raise

        if response is not None:
            response.execution_result = affected
            response.execution_allowed = True
            response.agent_trace.append(
                AgentLogEntry(
                    agent=self.execution_agent.name,
                    status="ok",
                    duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
                    detail=f"write applied; affected_rows={affected}",
                )
            )
            if memory_manager is not None and response.turn_id and response.conversation_id:
                memory_manager.update_execution_outcome(
                    turn_id=response.turn_id,
                    conversation_id=response.conversation_id,
                    user_id=user_id,
                    connection_key=connection_key,
                    execution_status="applied",
                    result_metadata={"affected_rows": affected},
                    result_summary=f"Applied change to {affected} row(s).",
                    sql_query=sql,
                )
        return affected

    def compare_query_performance(
        self,
        original_sql,
        optimized_sql,
        adapter,
        approved=False,
        row_limit=500,
        auth_ctx=None,
        rbac_manager=None,
    ):
        """Safely execute original and optimized SQL queries under RBAC and measure real runtimes."""
        return self.optimization_agent.benchmark_pair(
            original_sql=original_sql,
            optimized_sql=optimized_sql,
            adapter=adapter,
            execution_agent=self.execution_agent,
            approved=approved,
            row_limit=row_limit,
            auth_ctx=auth_ctx,
            rbac_manager=rbac_manager,
        )

    def run(
        self,
        question,
        schema=None,
        adapter=None,
        rich_schema=None,
        foreign_keys=None,
        model=None,
        tokenizer=None,
        device=None,
        mode="auto",
        llm_config=None,
        dialect="MySQL",
        history=None,
        last_result_meta=None,
        validator=None,
        config=None,
        memory_manager=None,
        conversation_id=None,
        user_id=None,
        connection_key=None,
        pending_clarification=None,
        recommendation_limit=4,
        exclude_recommendations=None,
        anomaly_config=None,
        forecast_config=None,
        report_config=None,
        report_approved=True,
        auth_ctx=None,
        rbac_manager=None,
        personalization_manager=None,
        preprocess_llm_config=None,
        enable_input_understanding=True,
    ):
        cfg = config or AgentConfig()
        if auth_ctx is not None:
            user_id = auth_ctx.username
        mgr = personalization_manager or self.personalization_manager
        user_prefs = mgr.get_preferences(user_id) if (mgr is not None and user_id) else None
        schema_started = time.perf_counter()
        try:
            unfiltered_schema = schema
            if unfiltered_schema is None and adapter is not None:
                unfiltered_schema = adapter.get_schema()
            unfiltered_schema = unfiltered_schema or {}
            active_schema = (
                auth_ctx.filter_schema(unfiltered_schema)
                if auth_ctx is not None
                else dict(unfiltered_schema)
            )
        except Exception as exc:
            logs = [
                AgentLogEntry(
                    agent="AgentOrchestrator",
                    status="error",
                    duration_ms=round((time.perf_counter() - schema_started) * 1000.0, 2),
                    detail=sanitize_log_message(exc),
                )
            ]
            return self.response_agent.build_clarification_or_error(
                "error", str(exc), "error", "error", "AgentOrchestrator", logs
            )

        memory_ctx = None
        memory_logs = []
        effective_history = list(history) if history else []
        effective_result_meta = last_result_meta
        if memory_manager is not None:
            t_mem = time.perf_counter()
            memory_ctx = memory_manager.build_memory_context(
                question=question,
                conversation_id=conversation_id,
                user_id=user_id,
                connection_key=connection_key,
                schema=active_schema,
                dialect=dialect,
            )
            if not effective_history and memory_ctx.history_for_agents:
                effective_history = list(memory_ctx.history_for_agents)
            if effective_result_meta is None and memory_ctx.last_result_meta:
                effective_result_meta = memory_ctx.last_result_meta
            memory_logs.append(
                AgentLogEntry(
                    agent="ConversationMemoryManager",
                    status="ok",
                    duration_ms=round((time.perf_counter() - t_mem) * 1000.0, 2),
                    detail=(
                        f"short_term={len(memory_ctx.short_term_turns)}, "
                        f"long_term={len(memory_ctx.long_term_turns)}"
                    ),
                )
            )

        working_question = question
        asked_signatures = []
        resolved_from_clarification = False
        clarification_logs = []
        if pending_clarification is not None:
            t_clar = time.perf_counter()
            clar_res = self.ambiguity_agent.resolve_clarification_reply(
                question,
                pending_clarification,
                schema=active_schema,
                foreign_keys=foreign_keys or [],
            )
            asked_signatures = list(clar_res.asked_signatures)
            if not effective_history and clar_res.preserved_history:
                effective_history = list(clar_res.preserved_history)
            if clar_res.clarification_applied and clar_res.resolved_question:
                working_question = clar_res.resolved_question
                resolved_from_clarification = True
                clarification_logs.append(
                    AgentLogEntry(
                        agent=self.ambiguity_agent.name,
                        status="resolved",
                        duration_ms=round((time.perf_counter() - t_clar) * 1000.0, 2),
                        detail=sanitize_log_message(
                            f"Applied clarification -> {working_question}"
                        ),
                    )
                )

        ctx = AgentContext(
            question=working_question,
            mode=mode,
            dialect=dialect,
            schema=active_schema,
            rich_schema=rich_schema,
            foreign_keys=foreign_keys or [],
            history=effective_history,
            last_result_meta=effective_result_meta,
            memory_context=memory_ctx,
            conversation_id=memory_ctx.conversation_id if memory_ctx else conversation_id,
            llm_config=llm_config,
            model=model,
            tokenizer=tokenizer,
            device=device,
            adapter=adapter,
            validator=validator,
            user_prefs=user_prefs,
            config=cfg,
            logs=memory_logs + clarification_logs,
            asked_clarification_signatures=asked_signatures,
            resolved_from_clarification=resolved_from_clarification,
        )
        ctx.log(
            "PipelineInput",
            "ok",
            time.perf_counter(),
            f"original_input={working_question}",
        )

        def _finish(resp):
            return self._record_memory_turn(
                memory_manager,
                memory_ctx,
                user_id,
                connection_key,
                dialect,
                question,
                resp,
            )

        # 1. Intent Detection Agent
        t0 = time.perf_counter()
        try:
            intent_res = run_with_timeout(
                self.intent_agent.run,
                cfg.timeout_seconds,
                working_question,
                schema=active_schema,
                history=ctx.history,
            )
            ctx.log(
                self.intent_agent.name,
                "ok",
                t0,
                f"classification={intent_res.intent}, route={intent_res.route}, "
                f"original_input={working_question}",
            )
        except Exception as exc:
            ctx.log(
                self.intent_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t0,
                str(exc),
            )
            return _finish(self.response_agent.build_clarification_or_error(
                "error", str(exc), "error", "error", "IntentDetectionAgent", ctx.logs
            ))

        # 2. Ambiguous / Unsupported routing
        # When AI Input Understanding is active with a configured preprocessing LLM, defer INTENT_AMBIGUOUS
        # until after Schema Retrieval + AI Input Understanding so typos/informal phrasing can be normalized first.
        eff_pre_llm_early = preprocess_llm_config if preprocess_llm_config is not None else llm_config
        defer_to_iu = (
            enable_input_understanding
            and intent_res.intent in {INTENT_AMBIGUOUS, INTENT_GENERAL_QUESTION}
            and bool(eff_pre_llm_early and eff_pre_llm_early.get("provider"))
        )
        if intent_res.intent == INTENT_UNSUPPORTED or (intent_res.intent == INTENT_AMBIGUOUS and not defer_to_iu):
            status = "needs_clarification" if intent_res.intent == INTENT_AMBIGUOUS else "rejected"
            ans_type = "clarification" if intent_res.intent == INTENT_AMBIGUOUS else "error"
            clar_options = []
            pending_dict = None
            if intent_res.intent == INTENT_AMBIGUOUS:
                clar_options = [
                    ClarificationOption(
                        option_id=str(idx),
                        label=f"Query `{tbl}`",
                        resolved_question=f"Show all {tbl}",
                        description=f"Columns: {', '.join(active_schema[tbl][:5])}",
                    )
                    for idx, tbl in enumerate(list(active_schema.keys())[:4], start=1)
                ]
                pending_dict = PendingClarification(
                    original_question=working_question,
                    ambiguity_type="missing_entity",
                    clarification_question=intent_res.clarification_message or intent_res.reason,
                    options=clar_options,
                    preserved_history=list(ctx.history),
                    asked_signatures=list(ctx.asked_clarification_signatures),
                    signature=f"intent_ambiguous:{working_question.strip().lower()}",
                    conversation_id=ctx.conversation_id or "",
                ).to_dict()
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent,
                intent_res.clarification_message or intent_res.reason,
                ans_type,
                status,
                self.intent_agent.name,
                ctx.logs,
                clarification_options=[o.to_dict() for o in clar_options],
                pending_clarification=pending_dict,
            ))

        # 3. SQL / Result Explanation routing
        if intent_res.intent == INTENT_SQL_EXPLANATION:
            t_exp = time.perf_counter()
            if ctx.mode in {"neural", "rules"} and not ctx.history:
                msg = (
                    f"Mode '{ctx.mode}' cannot explain queries without an active SQL query. "
                    "Run a database query first or switch to Auto / External LLM."
                )
                ctx.log(self.explanation_agent.name, "rejected", t_exp, msg)
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent, msg, "error", "rejected", self.explanation_agent.name, ctx.logs
                ))
            try:
                answer = run_with_timeout(
                    self.explanation_agent.answer_explanation_request,
                    cfg.timeout_seconds,
                    ctx,
                )
                ctx.log(self.explanation_agent.name, "ok", t_exp, "Explained SQL/results")
                return _finish(self.response_agent.build_text_response(
                    intent_res.intent, answer, self.explanation_agent.name, ctx.logs
                ))
            except Exception as exc:
                ctx.log(
                    self.explanation_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_exp,
                    str(exc),
                )
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent, str(exc), "error", "error", self.explanation_agent.name, ctx.logs
                ))

        # 4. General Question routing (never generates or executes SQL!)
        if intent_res.intent == INTENT_GENERAL_QUESTION and not defer_to_iu:
            t_gen_q = time.perf_counter()
            if ctx.mode == "rules":
                msg = (
                    "Deterministic Schema Rules mode only supports database queries and cannot "
                    "answer general non-database questions. Switch to Auto or External LLM / Ollama."
                )
                ctx.log(self.generation_agent.name, "rejected", t_gen_q, msg)
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent, msg, "error", "rejected", "Deterministic Schema Rules", ctx.logs
                ))
            try:
                answer = run_with_timeout(
                    self.generation_agent.run_general_question,
                    cfg.timeout_seconds,
                    ctx,
                )
                ctx.log(self.generation_agent.name, "ok", t_gen_q, "Answered general question without SQL")
                return _finish(self.response_agent.build_text_response(
                    intent_res.intent,
                    answer,
                    "Local PyTorch Transformer" if ctx.mode == "neural" else "LLM / Assistant",
                    ctx.logs,
                ))
            except Exception as exc:
                ctx.log(
                    self.generation_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_gen_q,
                    str(exc),
                )
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent, str(exc), "error", "error", "LLM / Assistant", ctx.logs
                ))

        # 5. Database Schema Agent
        t_schema = time.perf_counter()
        try:
            schema_ctx = run_with_timeout(
                self.schema_agent.run,
                cfg.timeout_seconds,
                working_question,
                adapter=adapter,
                schema=active_schema,
                rich_schema=rich_schema,
                foreign_keys=foreign_keys,
                history=ctx.history,
                memory_context=ctx.memory_context,
            )
            ctx.schema = schema_ctx.full_schema
            if auth_ctx is not None:
                schema_ctx.full_schema = auth_ctx.filter_schema(schema_ctx.full_schema)
                schema_ctx.relevant_schema = auth_ctx.filter_schema(schema_ctx.relevant_schema)
                schema_ctx.relevant_tables = [
                    t for t in schema_ctx.relevant_tables if auth_ctx.is_table_allowed(t)
                ]
                schema_ctx.foreign_keys = [
                    fk for fk in (schema_ctx.foreign_keys or [])
                    if auth_ctx.is_table_allowed(fk.get("from_table"))
                    and auth_ctx.is_table_allowed(fk.get("to_table"))
                ]
                ctx.schema = schema_ctx.full_schema
            ctx.log(
                self.schema_agent.name,
                "ok",
                t_schema,
                f"schema_retrieval=ok, tables={schema_ctx.relevant_tables}",
            )
        except Exception as exc:
            ctx.log(
                self.schema_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_schema,
                str(exc),
            )
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent, str(exc), "error", "error", self.schema_agent.name, ctx.logs
            ))

        # 5.2 AI Input Understanding Agent (normalizes typos/grammar, extracts structured intent/assignments/conditions)
        if enable_input_understanding:
            t_iu = time.perf_counter()
            eff_pre_llm = preprocess_llm_config if preprocess_llm_config is not None else llm_config
            t_meta = None
            if adapter is not None:
                try:
                    t_meta = adapter.get_table_metadata()
                except Exception:
                    t_meta = None
            ctx.table_metadata = t_meta
            try:
                iu_res = run_with_timeout(
                    self.input_understanding_agent.run,
                    cfg.timeout_seconds,
                    working_question,
                    schema_ctx,
                    history=ctx.history,
                    dialect=ctx.dialect,
                    llm_config=eff_pre_llm,
                    table_metadata=t_meta,
                    enable_llm=True,
                )
                ctx.input_understanding = iu_res.to_dict()
                ctx.log(
                    self.input_understanding_agent.name,
                    "needs_clarification" if iu_res.is_ambiguous else "ok",
                    t_iu,
                    f"provider={iu_res.configured_provider or iu_res.provider}, "
                    f"status={iu_res.status}, normalized_instruction={iu_res.normalized_question}, "
                    f"structured_intent={iu_res.to_dict()}",
                )
                if iu_res.is_ambiguous and iu_res.clarification_question and not resolved_from_clarification:
                    pending_dict = PendingClarification(
                        original_question=working_question,
                        ambiguity_type="input_understanding",
                        clarification_question=iu_res.clarification_question,
                        options=[],
                        preserved_history=list(ctx.history),
                        asked_signatures=list(ctx.asked_clarification_signatures),
                        signature=f"iu_clarify:{working_question.strip().lower()}",
                        conversation_id=ctx.conversation_id or "",
                    ).to_dict()
                    resp = self.response_agent.build_clarification_or_error(
                        INTENT_AMBIGUOUS,
                        iu_res.clarification_question,
                        "clarification",
                        "needs_clarification",
                        self.input_understanding_agent.name,
                        ctx.logs,
                        pending_clarification=pending_dict,
                    )
                    resp.input_understanding = ctx.input_understanding
                    return _finish(resp)
                if iu_res.used_llm and iu_res.normalized_question:
                    working_question = iu_res.normalized_question
                    ctx.question = working_question
                    if iu_res.intent in {"text_to_sql", "follow_up"}:
                        intent_res = self.intent_agent.run(
                            working_question,
                            schema=schema_ctx.full_schema,
                            history=ctx.history,
                        )
                        ctx.log(
                            self.intent_agent.name,
                            "ok",
                            t_iu,
                            f"reclassified_after_preprocessing={intent_res.intent}, "
                            f"route={intent_res.route}, normalized_instruction={working_question}",
                        )
                elif defer_to_iu and intent_res.intent == INTENT_AMBIGUOUS:
                    return _finish(self.response_agent.build_clarification_or_error(
                        INTENT_AMBIGUOUS,
                        intent_res.clarification_message or intent_res.reason,
                        "clarification",
                        "needs_clarification",
                        self.intent_agent.name,
                        ctx.logs,
                    ))
            except Exception as exc:
                ctx.log(self.input_understanding_agent.name, "error", t_iu, str(exc))

        # 4b. If deferred ambiguity or general question remained unresolved after Input Understanding
        if intent_res.intent == INTENT_AMBIGUOUS:
            return _finish(self.response_agent.build_clarification_or_error(
                INTENT_AMBIGUOUS,
                intent_res.clarification_message or intent_res.reason,
                "clarification",
                "needs_clarification",
                self.intent_agent.name,
                ctx.logs,
            ))
        if intent_res.intent == INTENT_GENERAL_QUESTION:
            if ctx.mode == "rules":
                msg = (
                    "Deterministic Schema Rules mode only supports database queries and cannot "
                    "answer general non-database questions. Switch to Auto or External LLM / Ollama."
                )
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent, msg, "error", "rejected", "Deterministic Schema Rules", ctx.logs
                ))
            answer = run_with_timeout(self.generation_agent.run_general_question, cfg.timeout_seconds, ctx)
            return _finish(self.response_agent.build_text_response(
                intent_res.intent,
                answer,
                "Local PyTorch Transformer" if ctx.mode == "neural" else "LLM / Assistant",
                ctx.logs,
            ))

        # 5.5 Predictive Analytics pipeline (time-series forecasting with uncertainty)
        if intent_res.intent == INTENT_FORECAST:
            t_fc = time.perf_counter()
            try:
                forecast_res = run_with_timeout(
                    self.predictive_agent.run,
                    cfg.timeout_seconds,
                    working_question,
                    schema_ctx,
                    adapter=adapter,
                    history=ctx.history,
                    dialect=ctx.dialect,
                    config=forecast_config,
                    auth_ctx=auth_ctx,
                    rbac_manager=rbac_manager,
                )
                fc_dict = forecast_res.to_dict()
                ctx.log(
                    self.predictive_agent.name,
                    forecast_res.status,
                    t_fc,
                    f"method={forecast_res.method or 'none'}, horizon={forecast_res.horizon}",
                )
                resp_status = (
                    "ok"
                    if forecast_res.status == "ok"
                    else "needs_clarification"
                    if forecast_res.status == "insufficient_data"
                    else "error"
                )
                return _finish(
                    self.response_agent.build_forecast_response(
                        intent_res.intent,
                        fc_dict,
                        self.predictive_agent.name,
                        ctx.logs,
                        status=resp_status,
                    )
                )
            except Exception as exc:
                ctx.log(
                    self.predictive_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_fc,
                    str(exc),
                )
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent, str(exc), "error", "error", self.predictive_agent.name, ctx.logs
                ))

        # 5.6 Automated Report Generation pipeline (PDF & Excel reports from real DB results)
        if intent_res.intent == INTENT_REPORT:
            t_rep = time.perf_counter()
            try:
                report_res = run_with_timeout(
                    self.report_agent.run,
                    cfg.timeout_seconds,
                    working_question,
                    schema_ctx,
                    adapter=adapter,
                    dialect=ctx.dialect,
                    approved=report_approved,
                    config=report_config,
                    auth_ctx=auth_ctx,
                    rbac_manager=rbac_manager,
                )
                ctx.log(
                    self.report_agent.name,
                    report_res.status,
                    t_rep,
                    f"rows={report_res.total_rows}, pdf={bool(report_res.pdf_bytes)}, xlsx={bool(report_res.xlsx_bytes)}",
                )
                resp_status = "ok" if report_res.status == "ok" else "error"
                return _finish(
                    self.response_agent.build_report_response(
                        intent_res.intent,
                        report_res,
                        self.report_agent.name,
                        ctx.logs,
                        status=resp_status,
                    )
                )
            except Exception as exc:
                ctx.log(
                    self.report_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_rep,
                    str(exc),
                )
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent, str(exc), "error", "error", self.report_agent.name, ctx.logs
                ))

        # 6. Resolve conversation context before generating a follow-up query.
        t_context = time.perf_counter()
        try:
            conversation = run_with_timeout(
                self.context_agent.run,
                cfg.timeout_seconds,
                working_question,
                schema_ctx,
                history=ctx.history,
                last_result_meta=ctx.last_result_meta,
                is_follow_up=intent_res.intent == "follow_up",
                memory_context=ctx.memory_context,
                dialect=ctx.dialect,
                adapter=adapter,
            )
            if conversation.needs_clarification:
                ctx.log(
                    self.context_agent.name,
                    "needs_clarification",
                    t_context,
                    conversation.clarification_message,
                )
                pending_dict = PendingClarification(
                    original_question=working_question,
                    ambiguity_type="follow_up_context",
                    clarification_question=conversation.clarification_message,
                    options=[],
                    preserved_history=list(ctx.history),
                    asked_signatures=list(ctx.asked_clarification_signatures),
                    signature=f"follow_up_clarify:{working_question.strip().lower()}",
                    conversation_id=ctx.conversation_id or "",
                ).to_dict()
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent,
                    conversation.clarification_message,
                    "clarification",
                    "needs_clarification",
                    self.context_agent.name,
                    ctx.logs,
                    pending_clarification=pending_dict,
                ))

            ctx.effective_question = conversation.question
            ctx.prior_where = conversation.prior_where
            ctx.last_result_meta = conversation.last_result_meta
            ctx.resolved_follow_up_sql = conversation.resolved_sql
            ctx.follow_up_base_sql = conversation.base_sql
            ctx.follow_up_summary = conversation.preserved_summary
            ctx.log(
                self.context_agent.name,
                "ok",
                t_context,
                f"context_retrieval={'used' if intent_res.intent == 'follow_up' else 'not_used'}, "
                f"follow_up={intent_res.intent == 'follow_up'}, "
                f"prior_filter={'yes' if conversation.prior_where else 'no'}, "
                f"resolved_delta={'yes' if conversation.resolved_sql else 'no'}, "
                f"result_context={'yes' if conversation.last_result_meta else 'no'}",
            )
        except Exception as exc:
            ctx.log(
                self.context_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_context,
                str(exc),
            )
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent, str(exc), "error", "error", self.context_agent.name, ctx.logs
            ))

        # 6.5 Ambiguity Detection Agent (check schema/filter/time/completeness before SQL generation)
        t_amb = time.perf_counter()
        try:
            amb_res = run_with_timeout(
                self.ambiguity_agent.analyze,
                cfg.timeout_seconds,
                working_question,
                schema_ctx,
                intent=intent_res.intent,
                history=ctx.history,
                is_follow_up=intent_res.intent == "follow_up",
                resolved_follow_up_sql=ctx.resolved_follow_up_sql,
                asked_signatures=ctx.asked_clarification_signatures,
                adapter=adapter,
            )
            if amb_res.is_ambiguous:
                ctx.log(self.ambiguity_agent.name, "needs_clarification", t_amb, amb_res.reason)
                new_asked = list(
                    dict.fromkeys(
                        list(ctx.asked_clarification_signatures)
                        + ([amb_res.signature] if amb_res.signature else [])
                    )
                )
                pending_dict = PendingClarification(
                    original_question=working_question,
                    ambiguity_type=amb_res.ambiguity_type,
                    clarification_question=amb_res.clarification_question,
                    options=amb_res.options,
                    preserved_history=list(ctx.history),
                    asked_signatures=new_asked,
                    signature=amb_res.signature,
                    conversation_id=ctx.conversation_id or "",
                ).to_dict()
                return _finish(self.response_agent.build_clarification_or_error(
                    INTENT_AMBIGUOUS,
                    amb_res.clarification_question,
                    "clarification",
                    "needs_clarification",
                    self.ambiguity_agent.name,
                    ctx.logs,
                    clarification_options=[o.to_dict() for o in amb_res.options],
                    pending_clarification=pending_dict,
                ))
            ctx.log(self.ambiguity_agent.name, "ok", t_amb, "No blocking ambiguity detected")
        except Exception as exc:
            ctx.log(
                self.ambiguity_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_amb,
                str(exc),
            )
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent, str(exc), "error", "error", self.ambiguity_agent.name, ctx.logs
            ))

        # 7. SQL Generation Agent
        t_gen = time.perf_counter()
        try:
            gen_res = run_with_timeout(
                self.generation_agent.run_sql_generation,
                cfg.timeout_seconds,
                ctx,
                schema_ctx,
            )
            ctx.log(
                self.generation_agent.name,
                "ok",
                t_gen,
                f"selected_engine={gen_res.engine}, generated_sql={gen_res.sql}",
            )
        except Exception as exc:
            ctx.log(
                self.generation_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_gen,
                str(exc),
            )
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent, str(exc), "error", "error", self.generation_agent.name, ctx.logs
            ))

        # 8. SQL Validation Agent + bounded Correction Agent loop (no validation bypass!)
        current_sql = gen_res.sql
        current_engine = gen_res.engine
        total_attempts = gen_res.attempts
        seen_candidates = {current_sql}

        t_val = time.perf_counter()
        try:
            val_res = run_with_timeout(
                self.validation_agent.run,
                cfg.timeout_seconds,
                current_sql,
                unfiltered_schema if auth_ctx is not None else schema_ctx.full_schema,
                adapter=adapter,
                custom_validator=validator,
                auth_ctx=auth_ctx,
                rbac_manager=rbac_manager,
                question=working_question,
                dialect=ctx.dialect,
                understanding=ctx.input_understanding,
                generated_explanation=gen_res.explanation,
            )
        except Exception as exc:
            ctx.log(
                self.validation_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_val,
                str(exc),
            )
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent,
                f"SQL validation failed: {exc}",
                "error",
                "error",
                self.validation_agent.name,
                ctx.logs,
            ))
        ctx.log(
            self.validation_agent.name,
            "ok" if val_res.is_valid else "invalid",
            t_val,
            (
                f"syntax={val_res.validation_checks['syntax']}, "
                f"safety={val_res.validation_checks['safety']}, "
                f"semantic={val_res.validation_checks['semantic']}, "
                f"type={val_res.statement_type}"
            )
            if val_res.is_valid
            else (
                f"syntax={val_res.validation_checks['syntax']}, "
                f"safety={val_res.validation_checks['safety']}, "
                f"semantic={val_res.validation_checks['semantic']}, "
                f"error={val_res.error_message}"
            ),
        )

        correction_count = 0
        while (
            not val_res.is_valid
            and not (val_res.error_message or "").startswith("Access denied:")
            and correction_count < cfg.max_correction_attempts
        ):
            correction_count += 1
            t_corr = time.perf_counter()
            try:
                corr = run_with_timeout(
                    self.correction_agent.run,
                    cfg.timeout_seconds,
                    ctx,
                    schema_ctx,
                    val_res.sql,
                    val_res.error_message,
                    correction_count,
                )
                ctx.log(self.correction_agent.name, "ok", t_corr, f"attempt={correction_count}")
            except Exception as exc:
                ctx.log(
                    self.correction_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_corr,
                    str(exc),
                )
                break

            if corr.sql in seen_candidates:
                ctx.log(self.correction_agent.name, "stopped", t_corr, "Duplicate SQL candidate; preventing loop")
                break
            seen_candidates.add(corr.sql)
            current_sql = corr.sql
            current_engine = f"{current_engine} -> {corr.engine}"
            total_attempts += 1

            t_reval = time.perf_counter()
            try:
                val_res = run_with_timeout(
                    self.validation_agent.run,
                    cfg.timeout_seconds,
                    current_sql,
                    unfiltered_schema if auth_ctx is not None else schema_ctx.full_schema,
                    adapter=adapter,
                    custom_validator=validator,
                    auth_ctx=auth_ctx,
                    rbac_manager=rbac_manager,
                    question=working_question,
                    dialect=ctx.dialect,
                    understanding=ctx.input_understanding,
                    generated_explanation=corr.explanation or gen_res.explanation,
                )
            except Exception as exc:
                ctx.log(
                    self.validation_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_reval,
                    str(exc),
                )
                return _finish(self.response_agent.build_clarification_or_error(
                    intent_res.intent,
                    f"SQL revalidation failed: {exc}",
                    "error",
                    "error",
                    self.validation_agent.name,
                    ctx.logs,
                ))
            ctx.log(
                self.validation_agent.name,
                "ok" if val_res.is_valid else "invalid",
                t_reval,
                (
                    f"syntax={val_res.validation_checks['syntax']}, "
                    f"safety={val_res.validation_checks['safety']}, "
                    f"semantic={val_res.validation_checks['semantic']}, "
                    f"revalidated={val_res.statement_type}"
                )
                if val_res.is_valid
                else (
                    f"syntax={val_res.validation_checks['syntax']}, "
                    f"safety={val_res.validation_checks['safety']}, "
                    f"semantic={val_res.validation_checks['semantic']}, "
                    f"error={val_res.error_message}"
                ),
            )

        # 8.5 In auto mode, if Transformer + bounded correction still fail validation (and not RBAC denied), invoke Ollama/LLM fallback
        if (
            not val_res.is_valid
            and ctx.mode == "auto"
            and not (val_res.error_message or "").startswith("Access denied:")
            and not gen_res.used_llm
        ):
            from model.llm_engine import detect_llm_config, generate_sql_with_llm

            fallback_llm = ctx.llm_config if ctx.llm_config is not None else detect_llm_config()
            if fallback_llm:
                t_fb = time.perf_counter()
                try:
                    fb_res = run_with_timeout(
                        generate_sql_with_llm,
                        cfg.timeout_seconds,
                        question=working_question,
                        schema=schema_ctx.full_schema,
                        llm_config=fallback_llm,
                        dialect=ctx.dialect,
                        rich_schema=schema_ctx.rich_schema,
                        history=ctx.history,
                        validator=None,
                        max_repairs=0,
                    )
                    fb_sql = fb_res["sql"]
                    fb_val = run_with_timeout(
                        self.validation_agent.run,
                        cfg.timeout_seconds,
                        fb_sql,
                        unfiltered_schema if auth_ctx is not None else schema_ctx.full_schema,
                        adapter=adapter,
                        custom_validator=validator,
                        auth_ctx=auth_ctx,
                        rbac_manager=rbac_manager,
                        question=working_question,
                        dialect=ctx.dialect,
                        understanding=ctx.input_understanding,
                        generated_explanation=fb_res.get("explanation", ""),
                    )
                    if fb_val.is_valid:
                        val_res = fb_val
                        current_engine = f"LLM Fallback ({fb_res['provider']}:{fb_res['model']})"
                        ctx.log(self.generation_agent.name, "ok", t_fb, f"Fallback succeeded after Transformer validation failure")
                except Exception as exc:
                    ctx.log(self.generation_agent.name, "error", t_fb, f"LLM fallback failed: {exc}")

        if not val_res.is_valid:
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent,
                f"SQL validation failed: {val_res.error_message}",
                "error",
                "rejected",
                current_engine,
                ctx.logs,
            ))

        # 9. SQL Explanation Agent
        t_exp = time.perf_counter()
        try:
            explanation = run_with_timeout(
                self.explanation_agent.explain_sql,
                cfg.timeout_seconds,
                val_res.sql,
                schema=schema_ctx.full_schema,
                is_validated=val_res.is_valid,
                user_prefs=user_prefs,
            )
        except Exception as exc:
            ctx.log(
                self.explanation_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_exp,
                str(exc),
            )
            return _finish(self.response_agent.build_clarification_or_error(
                intent_res.intent,
                f"SQL explanation failed: {exc}",
                "error",
                "error",
                self.explanation_agent.name,
                ctx.logs,
            ))
        if gen_res.explanation and gen_res.used_llm:
            explanation = f"{gen_res.explanation} ({explanation})"
        ctx.log(self.explanation_agent.name, "ok", t_exp, "Explanation generated")

        # 9.5 Pre-execution Query Optimization & EXPLAIN analysis for SELECT queries
        opt_dict = None
        if val_res.statement_type == "read":
            t_opt = time.perf_counter()
            try:
                opt_report = run_with_timeout(
                    self.optimization_agent.analyze,
                    cfg.timeout_seconds,
                    working_question,
                    val_res.sql,
                    schema_ctx.full_schema,
                    adapter=adapter,
                    auth_ctx=auth_ctx,
                    rbac_manager=rbac_manager,
                )
                opt_dict = opt_report.to_dict()
                ctx.log(
                    self.optimization_agent.name,
                    opt_report.status,
                    t_opt,
                    f"findings={len(opt_report.findings)}, alt={opt_report.has_optimized_alternative}",
                )
            except Exception as exc:
                ctx.log(self.optimization_agent.name, "error", t_opt, str(exc))

        # 10. Response Agent + Post-generation proactive recommendations
        resp = self.response_agent.build_sql_response(
            intent=intent_res.intent,
            sql=val_res.sql,
            statement_type=val_res.statement_type,
            engine=current_engine,
            explanation=explanation,
            validation_passed=val_res.is_valid,
            requires_confirmation=val_res.requires_confirmation,
            attempts=total_attempts,
            relevant_tables=schema_ctx.relevant_tables,
            logs=ctx.logs,
        )
        resp.optimization = opt_dict
        resp.input_understanding = ctx.input_understanding
        if user_prefs is not None:
            resp.personalization = user_prefs.to_dict()
        if val_res.statement_type == "read":
            if mgr is not None and user_id:
                try:
                    inferred_cat = None
                    q_low = working_question.lower()
                    if any(k in q_low for k in ("sales", "order", "revenue")):
                        inferred_cat = "sales"
                    elif any(k in q_low for k in ("customer", "client")):
                        inferred_cat = "customers"
                    elif any(k in q_low for k in ("salary", "finance", "payment")):
                        inferred_cat = "finance"
                    elif any(k in q_low for k in ("product", "inventory", "stock")):
                        inferred_cat = "inventory"
                    elif any(k in q_low for k in ("employee", "department", "hr")):
                        inferred_cat = "employee_information"
                    mgr.record_interaction(
                        user_id,
                        tables=schema_ctx.relevant_tables,
                        category=inferred_cat,
                        presentation=user_prefs.preferred_presentation if user_prefs else None,
                    )
                except Exception:
                    pass
            try:
                rec_bundle = self.recommendation_agent.recommend(
                    adapter=adapter,
                    schema=schema_ctx.full_schema,
                    foreign_keys=schema_ctx.foreign_keys,
                    history=ctx.history,
                    last_question=working_question,
                    last_sql=val_res.sql,
                    last_result_meta=ctx.last_result_meta,
                    memory_context=ctx.memory_context,
                    exclude_questions=exclude_recommendations,
                    limit=recommendation_limit,
                    user_prefs=user_prefs,
                )
                resp.recommendations = [r.to_dict() for r in rec_bundle.recommendations]
            except Exception:
                resp.recommendations = []
            try:
                resp.drill_down_suggestions = self.exploration_agent.suggest_drill_downs(
                    question=working_question,
                    sql=val_res.sql,
                    full_schema=schema_ctx.full_schema,
                    last_result_meta=ctx.last_result_meta,
                )
            except Exception:
                resp.drill_down_suggestions = []
        return _finish(resp)
