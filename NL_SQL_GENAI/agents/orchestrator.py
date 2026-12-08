import time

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
from agents.generation_agent import SQLGenerationAgent
from agents.intent_agent import (
    INTENT_AMBIGUOUS,
    INTENT_GENERAL_QUESTION,
    INTENT_SQL_EXPLANATION,
    INTENT_UNSUPPORTED,
    IntentDetectionAgent,
)
from agents.response_agent import ResponseAgent
from agents.schema_agent import DatabaseSchemaAgent
from agents.validation_agent import SQLValidationAgent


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
    ):
        """Run the execution stage only after explicit approval and record its outcome."""
        cfg = config or AgentConfig()
        started = time.perf_counter()
        try:
            result = run_with_timeout(
                self.execution_agent.run,
                cfg.timeout_seconds,
                sql,
                adapter,
                approved=approved,
                row_limit=row_limit,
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
            raise

        if question is not None:
            interpretation_started = time.perf_counter()
            try:
                result.summary = run_with_timeout(
                    self.explanation_agent.interpret_results,
                    cfg.timeout_seconds,
                    question,
                    sql,
                    result,
                    llm_config=llm_config,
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
        return affected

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
    ):
        cfg = config or AgentConfig()
        schema_started = time.perf_counter()
        try:
            active_schema = schema
            if active_schema is None and adapter is not None:
                active_schema = adapter.get_schema()
            active_schema = active_schema or {}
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

        ctx = AgentContext(
            question=question,
            mode=mode,
            dialect=dialect,
            schema=active_schema,
            rich_schema=rich_schema,
            foreign_keys=foreign_keys or [],
            history=history or [],
            last_result_meta=last_result_meta,
            llm_config=llm_config,
            model=model,
            tokenizer=tokenizer,
            device=device,
            adapter=adapter,
            validator=validator,
            config=cfg,
        )

        # 1. Intent Detection Agent
        t0 = time.perf_counter()
        try:
            intent_res = run_with_timeout(
                self.intent_agent.run,
                cfg.timeout_seconds,
                question,
                schema=active_schema,
                history=ctx.history,
            )
            ctx.log(self.intent_agent.name, "ok", t0, f"intent={intent_res.intent}, route={intent_res.route}")
        except Exception as exc:
            ctx.log(
                self.intent_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t0,
                str(exc),
            )
            return self.response_agent.build_clarification_or_error(
                "error", str(exc), "error", "error", "IntentDetectionAgent", ctx.logs
            )

        # 2. Ambiguous / Unsupported routing
        if intent_res.intent in {INTENT_AMBIGUOUS, INTENT_UNSUPPORTED}:
            status = "needs_clarification" if intent_res.intent == INTENT_AMBIGUOUS else "rejected"
            ans_type = "clarification" if intent_res.intent == INTENT_AMBIGUOUS else "error"
            return self.response_agent.build_clarification_or_error(
                intent_res.intent,
                intent_res.clarification_message or intent_res.reason,
                ans_type,
                status,
                self.intent_agent.name,
                ctx.logs,
            )

        # 3. SQL / Result Explanation routing
        if intent_res.intent == INTENT_SQL_EXPLANATION:
            t_exp = time.perf_counter()
            if ctx.mode in {"neural", "rules"} and not ctx.history:
                msg = (
                    f"Mode '{ctx.mode}' cannot explain queries without an active SQL query. "
                    "Run a database query first or switch to Auto / External LLM."
                )
                ctx.log(self.explanation_agent.name, "rejected", t_exp, msg)
                return self.response_agent.build_clarification_or_error(
                    intent_res.intent, msg, "error", "rejected", self.explanation_agent.name, ctx.logs
                )
            try:
                answer = run_with_timeout(
                    self.explanation_agent.answer_explanation_request,
                    cfg.timeout_seconds,
                    ctx,
                )
                ctx.log(self.explanation_agent.name, "ok", t_exp, "Explained SQL/results")
                return self.response_agent.build_text_response(
                    intent_res.intent, answer, self.explanation_agent.name, ctx.logs
                )
            except Exception as exc:
                ctx.log(
                    self.explanation_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_exp,
                    str(exc),
                )
                return self.response_agent.build_clarification_or_error(
                    intent_res.intent, str(exc), "error", "error", self.explanation_agent.name, ctx.logs
                )

        # 4. General Question routing (never generates or executes SQL!)
        if intent_res.intent == INTENT_GENERAL_QUESTION:
            t_gen_q = time.perf_counter()
            if ctx.mode == "rules":
                msg = (
                    "Deterministic Schema Rules mode only supports database queries and cannot "
                    "answer general non-database questions. Switch to Auto or External LLM / Ollama."
                )
                ctx.log(self.generation_agent.name, "rejected", t_gen_q, msg)
                return self.response_agent.build_clarification_or_error(
                    intent_res.intent, msg, "error", "rejected", "Deterministic Schema Rules", ctx.logs
                )
            try:
                answer = run_with_timeout(
                    self.generation_agent.run_general_question,
                    cfg.timeout_seconds,
                    ctx,
                )
                ctx.log(self.generation_agent.name, "ok", t_gen_q, "Answered general question without SQL")
                return self.response_agent.build_text_response(
                    intent_res.intent,
                    answer,
                    "Local PyTorch Transformer" if ctx.mode == "neural" else "LLM / Assistant",
                    ctx.logs,
                )
            except Exception as exc:
                ctx.log(
                    self.generation_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_gen_q,
                    str(exc),
                )
                return self.response_agent.build_clarification_or_error(
                    intent_res.intent, str(exc), "error", "error", "LLM / Assistant", ctx.logs
                )

        # 5. Database Schema Agent
        t_schema = time.perf_counter()
        try:
            schema_ctx = run_with_timeout(
                self.schema_agent.run,
                cfg.timeout_seconds,
                question,
                adapter=adapter,
                schema=active_schema,
                rich_schema=rich_schema,
                foreign_keys=foreign_keys,
                history=ctx.history,
            )
            ctx.schema = schema_ctx.full_schema
            ctx.log(
                self.schema_agent.name,
                "ok",
                t_schema,
                f"tables={schema_ctx.relevant_tables}",
            )
        except Exception as exc:
            ctx.log(
                self.schema_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_schema,
                str(exc),
            )
            return self.response_agent.build_clarification_or_error(
                intent_res.intent, str(exc), "error", "error", self.schema_agent.name, ctx.logs
            )

        # 6. Resolve conversation context before generating a follow-up query.
        t_context = time.perf_counter()
        try:
            conversation = run_with_timeout(
                self.context_agent.run,
                cfg.timeout_seconds,
                question,
                schema_ctx,
                history=ctx.history,
                last_result_meta=ctx.last_result_meta,
                is_follow_up=intent_res.intent == "follow_up",
            )
            ctx.effective_question = conversation.question
            ctx.prior_where = conversation.prior_where
            ctx.last_result_meta = conversation.last_result_meta
            ctx.log(
                self.context_agent.name,
                "ok",
                t_context,
                f"follow_up={intent_res.intent == 'follow_up'}, "
                f"prior_filter={'yes' if conversation.prior_where else 'no'}, "
                f"result_context={'yes' if conversation.last_result_meta else 'no'}",
            )
        except Exception as exc:
            ctx.log(
                self.context_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_context,
                str(exc),
            )
            return self.response_agent.build_clarification_or_error(
                intent_res.intent, str(exc), "error", "error", self.context_agent.name, ctx.logs
            )

        # 7. SQL Generation Agent
        t_gen = time.perf_counter()
        try:
            gen_res = run_with_timeout(
                self.generation_agent.run_sql_generation,
                cfg.timeout_seconds,
                ctx,
                schema_ctx,
            )
            ctx.log(self.generation_agent.name, "ok", t_gen, f"engine={gen_res.engine}")
        except Exception as exc:
            ctx.log(
                self.generation_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_gen,
                str(exc),
            )
            return self.response_agent.build_clarification_or_error(
                intent_res.intent, str(exc), "error", "error", self.generation_agent.name, ctx.logs
            )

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
                schema_ctx.full_schema,
                adapter=adapter,
                custom_validator=validator,
            )
        except Exception as exc:
            ctx.log(
                self.validation_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_val,
                str(exc),
            )
            return self.response_agent.build_clarification_or_error(
                intent_res.intent,
                f"SQL validation failed: {exc}",
                "error",
                "error",
                self.validation_agent.name,
                ctx.logs,
            )
        ctx.log(
            self.validation_agent.name,
            "ok" if val_res.is_valid else "invalid",
            t_val,
            val_res.error_message or f"type={val_res.statement_type}",
        )

        correction_count = 0
        while not val_res.is_valid and correction_count < cfg.max_correction_attempts:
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
                    schema_ctx.full_schema,
                    adapter=adapter,
                    custom_validator=validator,
                )
            except Exception as exc:
                ctx.log(
                    self.validation_agent.name,
                    "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                    t_reval,
                    str(exc),
                )
                return self.response_agent.build_clarification_or_error(
                    intent_res.intent,
                    f"SQL revalidation failed: {exc}",
                    "error",
                    "error",
                    self.validation_agent.name,
                    ctx.logs,
                )
            ctx.log(
                self.validation_agent.name,
                "ok" if val_res.is_valid else "invalid",
                t_reval,
                val_res.error_message or f"revalidated={val_res.statement_type}",
            )

        if not val_res.is_valid:
            return self.response_agent.build_clarification_or_error(
                intent_res.intent,
                f"SQL validation failed: {val_res.error_message}",
                "error",
                "rejected",
                current_engine,
                ctx.logs,
            )

        # 9. SQL Explanation Agent
        t_exp = time.perf_counter()
        try:
            explanation = run_with_timeout(
                self.explanation_agent.explain_sql,
                cfg.timeout_seconds,
                val_res.sql,
                schema=schema_ctx.full_schema,
                is_validated=val_res.is_valid,
            )
        except Exception as exc:
            ctx.log(
                self.explanation_agent.name,
                "timeout" if isinstance(exc, AgentTimeoutError) else "error",
                t_exp,
                str(exc),
            )
            return self.response_agent.build_clarification_or_error(
                intent_res.intent,
                f"SQL explanation failed: {exc}",
                "error",
                "error",
                self.explanation_agent.name,
                ctx.logs,
            )
        if gen_res.explanation and gen_res.used_llm:
            explanation = f"{gen_res.explanation} ({explanation})"
        ctx.log(self.explanation_agent.name, "ok", t_exp, "Explanation generated")

        # 10. Response Agent
        return self.response_agent.build_sql_response(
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
