from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
import re
import time


class AgentTimeoutError(TimeoutError):
    """Raised when an agent execution step exceeds its configured timeout."""


@dataclass
class AgentConfig:
    """Configuration controlling agent timeouts, correction bounds, and execution safety."""

    timeout_seconds: float = 75.0
    max_correction_attempts: int = 2
    allow_auto_execution: bool = False


@dataclass
class AgentLogEntry:
    """Sanitized structured log entry for an individual agent step."""

    agent: str
    status: str
    duration_ms: float
    detail: str = ""


_SENSITIVE_PATTERN = re.compile(
    r"(?i)(api[_-]?key|password|passwd|secret|token|authorization)\s*[:=]\s*['\"]?[^\s,'\";}]+['\"]?"
)


def sanitize_log_message(message):
    """Redact potential credentials or secrets from agent log messages."""
    text = str(message or "")
    text = _SENSITIVE_PATTERN.sub(r"\1=[REDACTED]", text)
    text = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", text)
    text = re.sub(r"sk-[0-9A-Za-z_-]{16,}", "[REDACTED_KEY]", text)
    return text


def run_with_timeout(func, timeout_seconds, *args, **kwargs):
    """Execute a callable under a wall-clock timeout using a single-worker pool."""
    if not timeout_seconds or timeout_seconds <= 0:
        return func(*args, **kwargs)
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout_seconds)
    except FutureTimeoutError as exc:
        future.cancel()
        raise AgentTimeoutError(
            f"Agent step '{getattr(func, '__name__', 'task')}' timed out after {timeout_seconds}s."
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


@dataclass
class AgentContext:
    """Shared context passed through the agent orchestration pipeline."""

    question: str
    effective_question: str | None = None
    prior_where: str | None = None
    resolved_follow_up_sql: str | None = None
    follow_up_base_sql: str = ""
    follow_up_summary: str = ""
    asked_clarification_signatures: list = field(default_factory=list)
    resolved_from_clarification: bool = False
    mode: str = "auto"
    dialect: str = "MySQL"
    schema: dict = field(default_factory=dict)
    rich_schema: str | None = None
    foreign_keys: list = field(default_factory=list)
    history: list = field(default_factory=list)
    last_result_meta: dict | None = None
    memory_context: object = None
    conversation_id: str | None = None
    llm_config: dict | None = None
    model: object = None
    tokenizer: object = None
    device: object = None
    adapter: object = None
    validator: object = None
    table_metadata: object = None
    user_prefs: object = None
    input_understanding: dict | None = None
    config: AgentConfig = field(default_factory=AgentConfig)
    logs: list = field(default_factory=list)

    def log(self, agent, status, start_time, detail=""):
        elapsed = (time.perf_counter() - start_time) * 1000.0
        self.logs.append(
            AgentLogEntry(
                agent=agent,
                status=status,
                duration_ms=round(elapsed, 2),
                detail=sanitize_log_message(detail),
            )
        )
