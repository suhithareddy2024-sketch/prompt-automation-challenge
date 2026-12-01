"""Abstract base contract for domain automation risk analysis chains."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Generic, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from src.llm import GeminiChainExecutor
from src.security.input_validation import sanitize_and_validate_payload
from src.security.prompt_injection import (
    PromptInjectionDetector,
    validate_output_safety,
)

TInput = TypeVar("TInput", bound=BaseModel)
TOutput = TypeVar("TOutput", bound=BaseModel)

_ORCHESTRATED_SECURITY_ACTIVE: ContextVar[bool] = ContextVar(
    "orchestrated_security_active",
    default=False,
)


@contextmanager
def orchestrated_security_context() -> Iterator[None]:
    """Skip redundant per-chain scans when RiskAnalysisOrchestrator already enforces them."""
    token = _ORCHESTRATED_SECURITY_ACTIVE.set(True)
    try:
        yield
    finally:
        _ORCHESTRATED_SECURITY_ACTIVE.reset(token)


class BaseAnalysisChain(ABC, Generic[TOutput]):
    """Base interface and shared helpers for all task-specific LangChain pipelines."""

    task_name: str
    input_schema: type[BaseModel]
    output_schema: type[TOutput]

    def __init__(self, executor: GeminiChainExecutor) -> None:
        self._executor = executor

    @abstractmethod
    def get_prompt(self) -> ChatPromptTemplate:
        """Return the ChatPromptTemplate for this analysis task."""

    def build_chain(self) -> Runnable[dict[str, Any], Any]:
        """Construct the executable LCEL structured-output chain."""
        return self._executor.build_structured_chain(
            prompt=self.get_prompt(),
            output_schema=self.output_schema,
            include_raw=True,
        )

    @staticmethod
    def enforce_input_security(
        payload: Mapping[str, Any] | BaseModel,
    ) -> dict[str, Any]:
        """Sanitize, bound-check, and scan untrusted payloads for prompt injection."""
        raw_dict = (
            payload.model_dump()
            if isinstance(payload, BaseModel)
            else dict(payload)
            if isinstance(payload, Mapping)
            else None
        )
        if raw_dict is None:
            raise TypeError(
                f"Expected mapping or Pydantic model, got {type(payload).__name__}"
            )
        sanitized = sanitize_and_validate_payload(raw_dict)
        PromptInjectionDetector().inspect_payload(sanitized)
        return sanitized

    @staticmethod
    def enforce_output_security(output: TOutput, *, check_phi: bool = False) -> TOutput:
        """Verify validated chain output contains no leaked secrets, prompts, or XSS."""
        if not _ORCHESTRATED_SECURITY_ACTIVE.get():
            validate_output_safety(output, check_phi=check_phi)
        return output

    @classmethod
    def validate_model_input(
        cls,
        payload: Mapping[str, Any] | TInput,
        model_cls: type[TInput],
    ) -> TInput:
        """Security-check and coerce a mapping or model into the target Pydantic input model."""
        if isinstance(payload, model_cls):
            if not _ORCHESTRATED_SECURITY_ACTIVE.get():
                cls.enforce_input_security(payload)
            return payload
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Expected mapping or {model_cls.__name__}, got {type(payload).__name__}"
            )
        if _ORCHESTRATED_SECURITY_ACTIVE.get():
            return model_cls.model_validate(dict(payload))
        sanitized = cls.enforce_input_security(payload)
        return model_cls.model_validate(sanitized)

    @staticmethod
    def merge_unique_items(*groups: Iterable[str]) -> list[str]:
        """Merge string iterables preserving insertion order and dropping blank duplicates."""
        merged: list[str] = []
        seen: set[str] = set()
        for group in groups:
            for item in group:
                cleaned = item.strip()
                if cleaned and cleaned not in seen:
                    seen.add(cleaned)
                    merged.append(cleaned)
        return merged

    @abstractmethod
    def analyze(self, payload: Mapping[str, Any] | Any) -> TOutput:
        """Run the analysis pipeline and return a validated Pydantic result."""
