"""Execution metrics tracking for LLM calls and orchestrated tasks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class TaskStatus(StrEnum):
    """Lifecycle status of an orchestrated task or LLM call."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL_FAILURE = "partial_failure"
    FAILED = "failed"
    BLOCKED_BY_SECURITY = "blocked_by_security"


class ExecutionMode(StrEnum):
    """Truthful indicator of whether execution hit live Gemini API or a mock."""

    LIVE = "live"
    MOCK = "mock"


class TokenUsage(BaseModel):
    """Token consumption reported by the provider (never fabricated)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class TaskExecutionRecord(BaseModel):
    """Per-task execution telemetry snapshot recorded by the orchestrator."""

    task_name: str
    status: TaskStatus
    duration_ms: float
    retry_attempts: int = 0
    api_failures: int = 0
    token_usage: TokenUsage | None = None
    cache_hit: bool = False
    execution_mode: ExecutionMode
    error_type: str | None = None
    error_message: str | None = None
    report_paths: dict[str, str] = Field(default_factory=dict)


def _first_int(mapping: Mapping[str, Any], *keys: str) -> int | None:
    """Return the first non-boolean integer value matching any candidate key."""
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def extract_token_usage(message: Any) -> TokenUsage | None:
    """Extract genuine token usage metadata from an AIMessage when available."""
    if message is None:
        return None

    usage_meta = getattr(message, "usage_metadata", None)
    if not isinstance(usage_meta, Mapping):
        resp_meta = getattr(message, "response_metadata", None)
        if isinstance(resp_meta, Mapping):
            usage_meta = resp_meta.get("usage_metadata")

    if not isinstance(usage_meta, Mapping):
        return None

    input_tokens = _first_int(usage_meta, "input_tokens", "prompt_token_count")
    output_tokens = _first_int(usage_meta, "output_tokens", "candidates_token_count")
    total_tokens = _first_int(usage_meta, "total_tokens", "total_token_count")

    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


@dataclass
class ExecutionMetrics:
    """Aggregate execution metrics across LLM invocations and orchestrated tasks."""

    total_runs: int = 0
    successful_runs: int = 0
    failed_runs: int = 0
    retry_attempts: int = 0
    api_failures: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    token_usage_available: bool = False
    last_token_usage: TokenUsage | None = None
    last_execution_mode: ExecutionMode | None = None
    latencies_ms: list[float] = field(default_factory=list)
    records: list[TaskExecutionRecord] = field(default_factory=list)

    def record_token_usage(self, usage: TokenUsage | None) -> None:
        """Accumulate genuine provider token metrics when present."""
        self.last_token_usage = usage
        if usage is None:
            return
        self.token_usage_available = True
        if usage.input_tokens is not None:
            self.total_input_tokens += usage.input_tokens
        if usage.output_tokens is not None:
            self.total_output_tokens += usage.output_tokens
        if usage.total_tokens is not None:
            self.total_tokens += usage.total_tokens

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of collected execution metrics."""
        avg_latency = (
            round(sum(self.latencies_ms) / len(self.latencies_ms), 2)
            if self.latencies_ms
            else 0.0
        )
        return {
            "total_runs": self.total_runs,
            "successful_runs": self.successful_runs,
            "failed_runs": self.failed_runs,
            "retry_attempts": self.retry_attempts,
            "api_failures": self.api_failures,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "average_latency_ms": avg_latency,
            "token_usage_available": self.token_usage_available,
            "total_input_tokens": self.total_input_tokens if self.token_usage_available else None,
            "total_output_tokens": self.total_output_tokens if self.token_usage_available else None,
            "total_tokens": self.total_tokens if self.token_usage_available else None,
            "last_execution_mode": (
                self.last_execution_mode.value if self.last_execution_mode else None
            ),
        }
