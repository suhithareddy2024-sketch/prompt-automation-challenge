"""Reusable Google Gemini and LangChain LCEL integration layer."""

from __future__ import annotations

import threading
import time
import unittest.mock
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, SecretStr, ValidationError

from src.config import GeminiConfig
from src.security.secrets import register_secret_for_masking
from src.utils.error_handler import (
    ConfigurationError,
    LLMIntegrationError,
    LLMInvalidResponseError,
    PromptFormattingError,
    StructuredOutputValidationError,
    build_llm_retrying,
    classify_llm_error,
)
from src.utils.logger import get_logger
from src.utils.metrics import ExecutionMetrics, ExecutionMode, extract_token_usage

TModel = TypeVar("TModel", bound=BaseModel)

logger = get_logger("llm")


class GeminiClientFactory:
    """Thread-safe factory that initializes and reuses a ChatGoogleGenerativeAI model."""

    def __init__(self, config: GeminiConfig) -> None:
        self._config = config
        self._cached_model: ChatGoogleGenerativeAI | None = None
        self._lock = threading.Lock()
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @property
    def config(self) -> GeminiConfig:
        """Return the active Gemini configuration."""
        return self._config

    def get_chat_model_with_cache_status(self) -> tuple[ChatGoogleGenerativeAI, bool]:
        """Return (model, cache_hit), initializing ChatGoogleGenerativeAI at most once."""
        with self._lock:
            if self._cached_model is not None:
                self.cache_hits += 1
                return self._cached_model, True

            try:
                raw_api_key = self._config.require_api_key()
            except ValueError as exc:
                raise ConfigurationError(str(exc)) from exc

            register_secret_for_masking(raw_api_key)
            logger.info(
                "Initializing ChatGoogleGenerativeAI (model=%s, timeout=%ss)",
                self._config.model,
                self._config.timeout_seconds,
            )

            try:
                # Set SDK max_retries=1 (single attempt) so Tenacity controls retries cleanly.
                self._cached_model = ChatGoogleGenerativeAI(
                    model=self._config.model,
                    google_api_key=SecretStr(raw_api_key),
                    temperature=self._config.temperature,
                    max_output_tokens=self._config.max_output_tokens,
                    timeout=self._config.timeout_seconds,
                    max_retries=1,
                )
            except Exception as exc:
                raise classify_llm_error(exc) from exc

            self.cache_misses += 1
            return self._cached_model, False

    def get_chat_model(self) -> ChatGoogleGenerativeAI:
        """Return a cached ChatGoogleGenerativeAI instance, initializing once on demand."""
        model, _ = self.get_chat_model_with_cache_status()
        return model

    def create_chat_model(self) -> ChatGoogleGenerativeAI:
        """Return the reusable ChatGoogleGenerativeAI instance."""
        return self.get_chat_model()

    def detect_execution_mode(self) -> ExecutionMode:
        """Return ExecutionMode.MOCK if underlying client is mocked, otherwise LIVE."""
        model = self._cached_model
        if model is None:
            return ExecutionMode.LIVE
        if isinstance(model, unittest.mock.Base):
            return ExecutionMode.MOCK
        client = getattr(model, "client", None)
        models_attr = getattr(client, "models", None)
        gen_fn = getattr(models_attr, "generate_content", None)
        if isinstance(gen_fn, unittest.mock.Base) or isinstance(client, unittest.mock.Base):
            return ExecutionMode.MOCK
        return ExecutionMode.LIVE

    def reset_cache(self) -> None:
        """Clear the cached model instance (for reconfiguration or testing)."""
        with self._lock:
            self._cached_model = None


class GeminiChainExecutor:
    """Builds and executes resilient LCEL chains with Google Gemini."""

    def __init__(
        self,
        factory: GeminiClientFactory,
        *,
        retry_min_wait_seconds: float = 1.0,
        retry_max_wait_seconds: float = 16.0,
        metrics: ExecutionMetrics | None = None,
    ) -> None:
        self._factory = factory
        self._retry_min_wait_seconds = retry_min_wait_seconds
        self._retry_max_wait_seconds = retry_max_wait_seconds
        self._metrics = metrics or ExecutionMetrics()
        self._structured_cache_lock = threading.Lock()
        self._structured_llm_cache: dict[
            tuple[type[BaseModel], bool],
            tuple[ChatGoogleGenerativeAI, Runnable[Any, Any]],
        ] = {}

    @property
    def factory(self) -> GeminiClientFactory:
        """Return the underlying GeminiClientFactory."""
        return self._factory

    @property
    def metrics(self) -> ExecutionMetrics:
        """Return collected execution metrics for this executor."""
        return self._metrics

    def build_text_chain(
        self,
        prompt: ChatPromptTemplate,
    ) -> Runnable[dict[str, Any], str]:
        """Compose an LCEL text chain: ChatPromptTemplate | ChatGoogleGenerativeAI | StrOutputParser."""
        chat_model = self._factory.get_chat_model()
        return prompt | chat_model | StrOutputParser()

    def _get_structured_llm(
        self,
        chat_model: ChatGoogleGenerativeAI,
        output_schema: type[TModel],
        *,
        include_raw: bool = True,
    ) -> Runnable[Any, Any]:
        """Return a cached with_structured_output binding for the active chat_model."""
        cache_key = (output_schema, include_raw)
        with self._structured_cache_lock:
            cached = self._structured_llm_cache.get(cache_key)
            if cached is not None and cached[0] is chat_model:
                return cached[1]
            structured_llm = chat_model.with_structured_output(
                output_schema,
                method="json_schema",
                include_raw=include_raw,
            )
            self._structured_llm_cache[cache_key] = (chat_model, structured_llm)
            return structured_llm

    def _compose_structured_chain(
        self,
        chat_model: ChatGoogleGenerativeAI,
        prompt: ChatPromptTemplate,
        output_schema: type[TModel],
        *,
        include_raw: bool = True,
    ) -> Runnable[dict[str, Any], Any]:
        structured_llm = self._get_structured_llm(
            chat_model=chat_model,
            output_schema=output_schema,
            include_raw=include_raw,
        )
        return prompt | structured_llm

    def build_structured_chain(
        self,
        prompt: ChatPromptTemplate,
        output_schema: type[TModel],
        *,
        include_raw: bool = True,
    ) -> Runnable[dict[str, Any], Any]:
        """Compose an LCEL structured-output chain using native JSON schema binding."""
        chat_model = self._factory.get_chat_model()
        return self._compose_structured_chain(
            chat_model=chat_model,
            prompt=prompt,
            output_schema=output_schema,
            include_raw=include_raw,
        )

    def invoke_text(
        self,
        prompt: ChatPromptTemplate,
        variables: Mapping[str, Any] | None = None,
    ) -> str:
        """Execute a text LCEL chain with Tenacity retries, token capture, and validation."""
        payload = dict(variables or {})
        self._validate_prompt_formatting(prompt, payload)

        chat_model, was_cache_hit = self._factory.get_chat_model_with_cache_status()
        chain: Runnable[dict[str, Any], Any] = prompt | chat_model
        return self._execute_with_retry(
            chain=chain,
            payload=payload,
            operation_label="text",
            was_cache_hit=was_cache_hit,
            validator=self._validate_text_message,
        )

    def invoke_structured(
        self,
        prompt: ChatPromptTemplate,
        output_schema: type[TModel],
        variables: Mapping[str, Any] | None = None,
    ) -> TModel:
        """Execute a Pydantic structured-output LCEL chain with retries and validation."""
        payload = dict(variables or {})
        self._validate_prompt_formatting(prompt, payload)

        chat_model, was_cache_hit = self._factory.get_chat_model_with_cache_status()
        chain = self._compose_structured_chain(
            chat_model=chat_model,
            prompt=prompt,
            output_schema=output_schema,
            include_raw=True,
        )
        return self._execute_with_retry(
            chain=chain,
            payload=payload,
            operation_label=f"structured:{output_schema.__name__}",
            was_cache_hit=was_cache_hit,
            validator=lambda result: self._validate_structured_result(
                result, output_schema
            ),
        )

    @staticmethod
    def _validate_prompt_formatting(
        prompt: ChatPromptTemplate,
        payload: Mapping[str, Any],
    ) -> None:
        """Validate all prompt template variables prior to entering LLM retry loops."""
        try:
            prompt.format_messages(**payload)
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            raise PromptFormattingError(
                f"Failed to format prompt template: {exc}"
            ) from exc

    def _execute_with_retry(
        self,
        chain: Runnable[dict[str, Any], Any],
        payload: dict[str, Any],
        operation_label: str,
        was_cache_hit: bool,
        validator: Callable[[Any], Any],
    ) -> Any:
        """Run an LCEL chain under controlled Tenacity retries and accurate metrics."""
        retrying = build_llm_retrying(
            max_retries=self._factory.config.max_retries,
            min_wait_seconds=self._retry_min_wait_seconds,
            max_wait_seconds=self._retry_max_wait_seconds,
            logger=logger,
        )
        start_time = time.perf_counter()
        self._metrics.total_runs += 1
        if was_cache_hit:
            self._metrics.cache_hits += 1
        else:
            self._metrics.cache_misses += 1

        execution_mode = self._factory.detect_execution_mode()
        self._metrics.last_execution_mode = execution_mode

        attempts_made = 0
        output: Any = None
        try:
            for attempt in retrying:
                with attempt:
                    attempts_made = attempt.retry_state.attempt_number
                    if attempts_made > 1:
                        self._metrics.retry_attempts += 1
                    try:
                        output = chain.invoke(payload)
                    except LLMIntegrationError:
                        self._metrics.api_failures += 1
                        raise
                    except Exception as exc:
                        self._metrics.api_failures += 1
                        raise classify_llm_error(exc) from exc

            self._record_response_tokens(output)
            validated = validator(output)
        except Exception as exc:
            self._metrics.failed_runs += 1
            logger.error(
                "Gemini %s invocation failed | error_type=%s | attempts=%d | mode=%s | detail=%s",
                operation_label,
                type(exc).__name__,
                attempts_made,
                execution_mode.value,
                exc,
            )
            raise

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        self._metrics.successful_runs += 1
        self._metrics.latencies_ms.append(elapsed_ms)
        logger.debug(
            "Gemini %s invocation succeeded in %.1fms (mode=%s, retries=%d)",
            operation_label,
            elapsed_ms,
            execution_mode.value,
            max(0, attempts_made - 1),
        )
        return validated

    def _record_response_tokens(self, output: Any) -> None:
        """Extract and record token usage from raw AIMessage or structured dict when present."""
        raw_msg = output.get("raw") if isinstance(output, Mapping) else output
        usage = extract_token_usage(raw_msg)
        self._metrics.record_token_usage(usage)

    @staticmethod
    def _validate_text_message(raw_output: Any) -> str:
        """Extract text from AIMessage or string and ensure non-empty content."""
        if isinstance(raw_output, str):
            text = raw_output
        else:
            text = StrOutputParser().invoke(raw_output)
        if not isinstance(text, str) or not text.strip():
            raise LLMInvalidResponseError("Gemini returned an empty text response.")
        return text

    @staticmethod
    def _validate_structured_result(
        result: Any,
        output_schema: type[TModel],
    ) -> TModel:
        """Validate raw/parsed structured output returned by with_structured_output."""
        if isinstance(result, output_schema):
            return result

        if not isinstance(result, Mapping):
            raise LLMInvalidResponseError(
                f"Unexpected structured chain return type: {type(result).__name__}"
            )

        parsing_error = result.get("parsing_error")
        if parsing_error is not None:
            raise classify_llm_error(parsing_error) from (
                parsing_error if isinstance(parsing_error, BaseException) else None
            )

        parsed = result.get("parsed")
        if parsed is None:
            raw_msg = result.get("raw")
            raw_content = getattr(raw_msg, "content", None) if raw_msg is not None else None
            if not raw_content:
                raise LLMInvalidResponseError(
                    "Gemini returned an empty response for structured output."
                )
            raise StructuredOutputValidationError(
                f"Gemini response could not be parsed into {output_schema.__name__}."
            )

        if isinstance(parsed, output_schema):
            return parsed

        if isinstance(parsed, Mapping):
            try:
                return output_schema.model_validate(parsed)
            except ValidationError as exc:
                raise classify_llm_error(exc) from exc

        raise StructuredOutputValidationError(
            f"Parsed output type {type(parsed).__name__} does not match {output_schema.__name__}."
        )
