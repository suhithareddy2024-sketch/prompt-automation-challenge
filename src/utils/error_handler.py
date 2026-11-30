"""Domain exceptions, Gemini error classification, and Tenacity retry policies."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from google.genai.errors import APIError, ClientError, ServerError
from langchain_core.exceptions import OutputParserException
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleAPIError,
    GoogleAuthenticationError,
    GoogleContextOverflowError,
    GoogleInvalidRequestError,
    GoogleModelNotFoundError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
)
from pydantic import ValidationError
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from src.security.secrets import redact_secrets
from src.utils.logger import get_logger

_logger = get_logger("error_handler")

_QUOTA_INDICATORS = (
    "exceeded your current quota",
    "insufficient_quota",
    "quota exceeded",
    "billing",
    "free_tier_requests",
    "daily limit",
)
_AUTH_INDICATORS = (
    "api key not valid",
    "api_key_invalid",
    "invalid api key",
    "api key expired",
    "permission_denied",
    "unauthenticated",
)
_TIMEOUT_INDICATORS = ("deadline exceeded", "timed out", "timeout", "504")


class RiskAnalyzerError(Exception):
    """Base exception for all application errors with automatic secret redaction."""

    def __init__(self, message: str) -> None:
        super().__init__(redact_secrets(message))


class ConfigurationError(RiskAnalyzerError):
    """Raised when required runtime configuration is invalid or missing."""


class SecurityGuardrailError(RiskAnalyzerError):
    """Raised when input validation or prompt-injection checks reject a request."""


class PromptFormattingError(RiskAnalyzerError):
    """Raised when prompt template rendering fails due to missing or invalid variables."""


class ChainExecutionError(RiskAnalyzerError):
    """Raised when an analysis chain fails execution outside transient LLM retries."""


class ReportGenerationError(RiskAnalyzerError):
    """Raised when report serialization or persistence fails."""


class LLMIntegrationError(RiskAnalyzerError):
    """Base exception for Google Gemini / LangChain integration failures."""


class LLMAuthenticationError(LLMIntegrationError):
    """Raised on missing, invalid, expired, or unauthorized Gemini API keys."""


class LLMQuotaExhaustedError(LLMIntegrationError):
    """Raised when the Gemini account/project quota is exhausted."""


class LLMRateLimitError(LLMIntegrationError):
    """Raised on transient Gemini rate limiting (HTTP 429)."""


class LLMTimeoutError(LLMIntegrationError):
    """Raised when a Gemini API request exceeds the configured timeout."""


class LLMNetworkError(LLMIntegrationError):
    """Raised on network or transport connectivity failures."""


class LLMServiceError(LLMIntegrationError):
    """Raised on transient upstream Gemini server errors (HTTP 5xx)."""


class LLMInvalidResponseError(LLMIntegrationError):
    """Raised when the model returns an empty, truncated, or unusable response."""


class StructuredOutputValidationError(LLMIntegrationError):
    """Raised when model output fails Pydantic schema validation."""


RETRYABLE_LLM_EXCEPTIONS: tuple[type[LLMIntegrationError], ...] = (
    LLMRateLimitError,
    LLMTimeoutError,
    LLMNetworkError,
    LLMServiceError,
)


def _safe_error_text(exc: BaseException) -> str:
    """Return a secret-redacted string representation of an exception."""
    return redact_secrets(str(exc))


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


def classify_llm_error(exc: BaseException) -> LLMIntegrationError:
    """Map raw LangChain, Google GenAI, HTTP, and Pydantic errors to domain errors."""
    if isinstance(exc, LLMIntegrationError):
        return exc

    detail = _safe_error_text(exc)

    if isinstance(exc, (GoogleAuthenticationError, GooglePermissionDeniedError)):
        return LLMAuthenticationError(
            f"Gemini API authentication or permission failed: {detail}"
        )

    if isinstance(exc, GoogleRateLimitError):
        if _contains_any(detail, _QUOTA_INDICATORS):
            return LLMQuotaExhaustedError(f"Gemini API quota exhausted: {detail}")
        return LLMRateLimitError(f"Gemini API rate limit reached: {detail}")

    if isinstance(exc, GoogleContextOverflowError):
        return LLMInvalidResponseError(
            "Input exceeded the Gemini model context window."
        )

    if isinstance(exc, GoogleModelNotFoundError):
        return LLMInvalidResponseError(f"Configured Gemini model not found: {detail}")

    if isinstance(exc, GoogleInvalidRequestError):
        if _contains_any(detail, _AUTH_INDICATORS):
            return LLMAuthenticationError(f"Invalid Gemini API key: {detail}")
        return LLMInvalidResponseError(f"Invalid Gemini request: {detail}")

    if isinstance(exc, GoogleAPIError):
        if _contains_any(detail, _TIMEOUT_INDICATORS):
            return LLMTimeoutError(f"Gemini API request timed out: {detail}")
        return LLMServiceError(f"Gemini upstream service error: {detail}")

    if isinstance(exc, ClientError):
        code = getattr(exc, "code", None)
        if code in (401, 403) or _contains_any(detail, _AUTH_INDICATORS):
            return LLMAuthenticationError(f"Gemini API authentication failed: {detail}")
        if code == 429:
            if _contains_any(detail, _QUOTA_INDICATORS):
                return LLMQuotaExhaustedError(f"Gemini API quota exhausted: {detail}")
            return LLMRateLimitError(f"Gemini API rate limit reached: {detail}")
        return LLMInvalidResponseError(f"Gemini client error (code={code}): {detail}")

    if isinstance(exc, ServerError):
        if getattr(exc, "code", None) == 504 or _contains_any(
            detail, _TIMEOUT_INDICATORS
        ):
            return LLMTimeoutError(f"Gemini API server timeout: {detail}")
        return LLMServiceError(f"Gemini upstream server error: {detail}")

    if isinstance(exc, APIError):
        if _contains_any(detail, _AUTH_INDICATORS):
            return LLMAuthenticationError(f"Gemini API authentication failed: {detail}")
        if _contains_any(detail, _QUOTA_INDICATORS):
            return LLMQuotaExhaustedError(f"Gemini API quota exhausted: {detail}")
        return LLMServiceError(f"Gemini API error: {detail}")

    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return LLMTimeoutError(f"Gemini API request timed out: {detail}")

    if isinstance(exc, (ConnectionError, httpx.NetworkError, httpx.TransportError)):
        return LLMNetworkError(f"Network error communicating with Gemini API: {detail}")

    if isinstance(exc, ValidationError):
        return StructuredOutputValidationError(
            f"Structured output failed Pydantic validation: {detail}"
        )

    if isinstance(exc, OutputParserException):
        cause = exc.__cause__
        if isinstance(cause, ValidationError) or "validation" in detail.lower():
            return StructuredOutputValidationError(
                f"Structured output parsing/validation failed: {detail}"
            )
        return LLMInvalidResponseError(
            f"Model returned an unparsable structured response: {detail}"
        )

    if isinstance(exc, ChatGoogleGenerativeAIError):
        if _contains_any(detail, _AUTH_INDICATORS):
            return LLMAuthenticationError(f"Gemini authentication error: {detail}")
        if _contains_any(detail, _QUOTA_INDICATORS):
            return LLMQuotaExhaustedError(f"Gemini quota exhausted: {detail}")
        if _contains_any(detail, _TIMEOUT_INDICATORS):
            return LLMTimeoutError(f"Gemini request timed out: {detail}")
        return LLMServiceError(f"Gemini client failure: {detail}")

    return LLMInvalidResponseError(f"Unexpected Gemini integration failure: {detail}")


def _log_retry_attempt(retry_state: RetryCallState) -> None:
    """Log retry attempts safely without exposing prompts or secrets."""
    outcome = retry_state.outcome
    exc_name = type(outcome.exception()).__name__ if outcome and outcome.failed else "UnknownError"
    sleep_for = retry_state.next_action.sleep if retry_state.next_action else 0.0
    _logger.warning(
        "Transient LLM error (%s) on attempt %d; retrying in %.2fs",
        exc_name,
        retry_state.attempt_number,
        sleep_for,
    )


def build_llm_retrying(
    max_retries: int = 3,
    min_wait_seconds: float = 1.0,
    max_wait_seconds: float = 16.0,
    logger: logging.Logger | None = None,
) -> Retrying:
    """Create a controlled Tenacity Retrying controller for transient LLM failures."""
    active_logger = logger or _logger

    def _before_sleep(retry_state: RetryCallState) -> None:
        outcome = retry_state.outcome
        exc_name = (
            type(outcome.exception()).__name__
            if outcome and outcome.failed
            else "UnknownError"
        )
        sleep_for = retry_state.next_action.sleep if retry_state.next_action else 0.0
        active_logger.warning(
            "Transient LLM failure (%s) on attempt %d; retrying in %.2fs",
            exc_name,
            retry_state.attempt_number,
            sleep_for,
        )

    return Retrying(
        reraise=True,
        stop=stop_after_attempt(1 + max(0, max_retries)),
        wait=wait_exponential_jitter(initial=min_wait_seconds, max=max_wait_seconds),
        retry=retry_if_exception_type(RETRYABLE_LLM_EXCEPTIONS),
        before_sleep=_before_sleep,
    )


def build_retry_decorator(max_retries: int = 3) -> Any:
    """Return a Tenacity retry decorator for transient LLM/network operations."""
    from tenacity import retry

    return retry(
        reraise=True,
        stop=stop_after_attempt(1 + max(0, max_retries)),
        wait=wait_exponential_jitter(initial=1.0, max=16.0),
        retry=retry_if_exception_type(RETRYABLE_LLM_EXCEPTIONS),
        before_sleep=_log_retry_attempt,
    )
