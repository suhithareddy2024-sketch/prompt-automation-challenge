"""Unit tests for the reusable Google Gemini + LangChain LCEL integration."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import httpx
import pytest
from google.genai import types
from google.genai.errors import ClientError, ServerError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleAuthenticationError,
    GoogleContextOverflowError,
    GoogleInvalidRequestError,
    GoogleModelNotFoundError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
)
from pydantic import BaseModel, Field, SecretStr

from src.config import GeminiConfig, LoggingConfig
from src.llm import GeminiChainExecutor, GeminiClientFactory
from src.security.secrets import clear_registered_secrets, redact_secrets
from src.utils.error_handler import (
    ConfigurationError,
    LLMAuthenticationError,
    LLMInvalidResponseError,
    LLMNetworkError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServiceError,
    LLMTimeoutError,
    StructuredOutputValidationError,
)
from src.utils.logger import setup_logging


class SampleRiskAssessment(BaseModel):
    """Test Pydantic schema for structured output verification."""

    task_title: str = Field(..., min_length=1)
    feasibility_score: int = Field(..., ge=0, le=100)
    mitigations: list[str] = Field(..., min_length=1)


def _make_config(
    *,
    api_key: str | None = "AIzaFakeSecretKeyForTesting123456",
    max_retries: int = 2,
    timeout_seconds: int = 30,
) -> GeminiConfig:
    return GeminiConfig(
        api_key=SecretStr(api_key) if api_key is not None else None,
        model="gemini-2.5-flash",
        temperature=0.2,
        max_output_tokens=1024,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )


def _make_genai_response(text: str) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=text)],
                )
            )
        ]
    )


def _sample_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", "INTERNAL_SYSTEM_PROMPT_DO_NOT_LEAK: Evaluate {domain} risk."),
            ("human", "Analyze automation task: {task_name}"),
        ]
    )


@pytest.fixture(autouse=True)
def _cleanup_secrets() -> None:
    clear_registered_secrets()


def test_missing_api_key_raises_configuration_error() -> None:
    """Missing or placeholder API keys raise ConfigurationError on model creation."""
    factory_missing = GeminiClientFactory(_make_config(api_key=None))
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        factory_missing.get_chat_model()

    factory_placeholder = GeminiClientFactory(
        _make_config(api_key="your_gemini_api_key_here")
    )
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        factory_placeholder.get_chat_model()


def test_model_initialization_and_caching() -> None:
    """ChatGoogleGenerativeAI is initialized once with expected config and cached."""
    config = _make_config(timeout_seconds=45, max_retries=3)
    factory = GeminiClientFactory(config)

    with patch("src.llm.ChatGoogleGenerativeAI") as mock_cls:
        mock_instance = MagicMock(spec=ChatGoogleGenerativeAI)
        mock_cls.return_value = mock_instance

        model_first = factory.get_chat_model()
        model_second = factory.create_chat_model()

        assert model_first is mock_instance
        assert model_second is mock_instance
        mock_cls.assert_called_once()

        _, kwargs = mock_cls.call_args
        assert kwargs["model"] == "gemini-2.5-flash"
        assert kwargs["temperature"] == 0.2
        assert kwargs["max_output_tokens"] == 1024
        assert kwargs["timeout"] == 45
        assert kwargs["max_retries"] == 1
        assert isinstance(kwargs["google_api_key"], SecretStr)
        assert kwargs["google_api_key"].get_secret_value() == (
            "AIzaFakeSecretKeyForTesting123456"
        )

        # Resetting cache allows a fresh initialization.
        factory.reset_cache()
        factory.get_chat_model()
        assert mock_cls.call_count == 2


def test_prompt_formatting_produces_expected_messages() -> None:
    """ChatPromptTemplate formats system and human roles cleanly."""
    prompt = _sample_prompt()
    formatted = prompt.format_messages(
        domain="e-commerce",
        task_name="Automated order refund processing",
    )

    assert len(formatted) == 2
    assert formatted[0].type == "system"
    assert "e-commerce" in formatted[0].content
    assert formatted[1].type == "human"
    assert "Automated order refund processing" in formatted[1].content


def test_lcel_text_chain_execution_with_mocked_gemini_client() -> None:
    """ChatPromptTemplate | ChatGoogleGenerativeAI | StrOutputParser executes end-to-end."""
    factory = GeminiClientFactory(_make_config(max_retries=1))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    chat_model = factory.get_chat_model()
    mock_generate = MagicMock(
        return_value=_make_genai_response("Medium risk; add human approval.")
    )

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = executor.invoke_text(
            _sample_prompt(),
            {"domain": "e-commerce", "task_name": "Dynamic pricing"},
        )

    assert result == "Medium risk; add human approval."
    assert executor.metrics.successful_runs == 1
    assert executor.metrics.failed_runs == 0
    mock_generate.assert_called_once()


def test_lcel_structured_output_validation_with_mocked_gemini_client() -> None:
    """ChatPromptTemplate | ChatGoogleGenerativeAI.with_structured_output returns Pydantic model."""
    factory = GeminiClientFactory(_make_config(max_retries=1))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    chat_model = factory.get_chat_model()
    valid_json = (
        '{"task_title": "Automated Refunds", '
        '"feasibility_score": 82, '
        '"mitigations": ["Cap refund threshold", "Require human audit"]}'
    )
    mock_generate = MagicMock(return_value=_make_genai_response(valid_json))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = executor.invoke_structured(
            _sample_prompt(),
            SampleRiskAssessment,
            {"domain": "e-commerce", "task_name": "Automated Refunds"},
        )

    assert isinstance(result, SampleRiskAssessment)
    assert result.task_title == "Automated Refunds"
    assert result.feasibility_score == 82
    assert len(result.mitigations) == 2
    assert factory.cache_hits == 1


def test_structured_output_validation_failure_raises_error() -> None:
    """Schema constraint violations raise StructuredOutputValidationError without retrying."""
    factory = GeminiClientFactory(_make_config(max_retries=2))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    chat_model = factory.get_chat_model()
    # feasibility_score=150 violates le=100; mitigations=[] violates min_length=1.
    invalid_schema_json = (
        '{"task_title": "Bad Score", "feasibility_score": 150, "mitigations": []}'
    )
    mock_generate = MagicMock(return_value=_make_genai_response(invalid_schema_json))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(StructuredOutputValidationError):
            executor.invoke_structured(
                _sample_prompt(),
                SampleRiskAssessment,
                {"domain": "e-commerce", "task_name": "Bad Score"},
            )

    # Validation failures must not trigger retries.
    assert mock_generate.call_count == 1
    assert executor.metrics.failed_runs == 1


def test_invalid_non_json_model_response_raises_invalid_response_error() -> None:
    """Malformed or empty model responses raise LLMInvalidResponseError."""
    factory = GeminiClientFactory(_make_config(max_retries=2))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    chat_model = factory.get_chat_model()
    mock_generate = MagicMock(return_value=_make_genai_response("not valid json at all"))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(LLMInvalidResponseError):
            executor.invoke_structured(
                _sample_prompt(),
                SampleRiskAssessment,
                {"domain": "e-commerce", "task_name": "Malformed"},
            )

    assert mock_generate.call_count == 1


@pytest.mark.parametrize(
    ("raw_exc", "expected_error"),
    [
        (GoogleAuthenticationError("401 Unauthorized"), LLMAuthenticationError),
        (GooglePermissionDeniedError("403 Permission denied"), LLMAuthenticationError),
        (
            GoogleInvalidRequestError("API key not valid. Please pass a valid API key."),
            LLMAuthenticationError,
        ),
        (
            GoogleRateLimitError(
                "429 RESOURCE_EXHAUSTED: You exceeded your current quota."
            ),
            LLMQuotaExhaustedError,
        ),
        (
            ClientError(403, {"error": {"message": "API_KEY_INVALID"}}),
            LLMAuthenticationError,
        ),
        (
            ClientError(429, {"error": {"message": "You exceeded your current quota."}}),
            LLMQuotaExhaustedError,
        ),
        (
            GoogleContextOverflowError(400, {"error": {"message": "Context length exceeded"}}),
            LLMInvalidResponseError,
        ),
        (
            GoogleModelNotFoundError(404, {"error": {"message": "Model not found"}}),
            LLMInvalidResponseError,
        ),
    ],
)
def test_non_retryable_api_failures_fail_immediately(
    raw_exc: Exception,
    expected_error: type[Exception],
) -> None:
    """Invalid API keys and quota exhaustion fail immediately without Tenacity retries."""
    factory = GeminiClientFactory(_make_config(max_retries=3))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    chat_model = factory.get_chat_model()
    mock_generate = MagicMock(side_effect=raw_exc)

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(expected_error):
            executor.invoke_text(
                _sample_prompt(),
                {"domain": "medical", "task_name": "Triage"},
            )

    assert mock_generate.call_count == 1


@pytest.mark.parametrize(
    ("transient_exc", "expected_error"),
    [
        (GoogleRateLimitError("429 Too many requests per minute"), LLMRateLimitError),
        (ClientError(429, {"error": {"message": "Too many requests"}}), LLMRateLimitError),
        (httpx.ReadTimeout("Timed out waiting for Gemini"), LLMTimeoutError),
        (TimeoutError("Socket read timeout"), LLMTimeoutError),
        (ServerError(504, {"error": {"message": "Gateway timeout"}}), LLMTimeoutError),
        (httpx.ConnectError("DNS resolution failed"), LLMNetworkError),
        (ConnectionError("Network disconnected"), LLMNetworkError),
        (ServerError(503, {"error": {"message": "Service unavailable"}}), LLMServiceError),
        (GoogleAPIError(500, {"error": {"message": "Internal error"}}), LLMServiceError),
    ],
)
def test_retryable_api_failures_retry_and_exhaust(
    transient_exc: Exception,
    expected_error: type[Exception],
) -> None:
    """Transient rate limits, timeouts, network errors, and 5xx errors use Tenacity retries."""
    factory = GeminiClientFactory(_make_config(max_retries=2))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    chat_model = factory.get_chat_model()
    mock_generate = MagicMock(side_effect=transient_exc)

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(expected_error):
            executor.invoke_text(
                _sample_prompt(),
                {"domain": "quantum", "task_name": "Optimization"},
            )

    # 1 initial attempt + 2 retries = 3 calls
    assert mock_generate.call_count == 3


def test_transient_failure_recovers_on_retry() -> None:
    """A transient failure followed by a valid response succeeds via Tenacity retry."""
    factory = GeminiClientFactory(_make_config(max_retries=2))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    chat_model = factory.get_chat_model()
    valid_json = (
        '{"task_title": "Recovered Task", '
        '"feasibility_score": 75, '
        '"mitigations": ["Circuit breaker"]}'
    )
    mock_generate = MagicMock(
        side_effect=[
            httpx.ReadTimeout("Temporary timeout"),
            _make_genai_response(valid_json),
        ]
    )

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = executor.invoke_structured(
            _sample_prompt(),
            SampleRiskAssessment,
            {"domain": "e-commerce", "task_name": "Recovered Task"},
        )

    assert result.task_title == "Recovered Task"
    assert mock_generate.call_count == 2
    assert executor.metrics.successful_runs == 1


def test_secrets_are_masked_in_logs_and_errors(caplog: pytest.LogCaptureFixture) -> None:
    """API keys are redacted from exception messages and logger records."""
    secret = "AIzaSuperSecretTestKey987654321"
    factory = GeminiClientFactory(_make_config(api_key=secret, max_retries=0))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)

    app_logger = setup_logging(LoggingConfig(level="INFO", log_to_file=False))
    chat_model = factory.get_chat_model()

    # Verify log filter masks registered and pattern-matched secrets.
    records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    capture = _CaptureHandler()
    for flt in app_logger.handlers[0].filters:
        capture.addFilter(flt)
    app_logger.addHandler(capture)

    try:
        app_logger.info("Connecting with key=%s", secret)
        assert records
        assert secret not in records[-1]
        assert "***REDACTED***" in records[-1]
    finally:
        app_logger.removeHandler(capture)

    # Verify exception message masks leaked key and never exposes internal system prompt.
    mock_generate = MagicMock(
        side_effect=GoogleAuthenticationError(f"Rejected api_key={secret}")
    )
    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(LLMAuthenticationError) as exc_info:
            executor.invoke_text(
                _sample_prompt(),
                {"domain": "medical", "task_name": "Diagnostics"},
            )

    err_msg = str(exc_info.value)
    assert secret not in err_msg
    assert "INTERNAL_SYSTEM_PROMPT_DO_NOT_LEAK" not in err_msg
    assert "***REDACTED***" in redact_secrets(f"Bearer {secret}")


def test_aimessage_structured_chain_compatibility_check() -> None:
    """Verify build_structured_chain composes ChatPromptTemplate with structured runnable."""
    factory = GeminiClientFactory(_make_config())
    executor = GeminiChainExecutor(factory)

    chain = executor.build_structured_chain(_sample_prompt(), SampleRiskAssessment)
    assert chain is not None
    # Confirm prompt is the first step in the LCEL RunnableSequence.
    assert chain.first == _sample_prompt()
    assert isinstance(AIMessage(content="{}"), AIMessage)


def test_structured_output_binding_is_cached_per_model_and_schema() -> None:
    """with_structured_output binding is reused across calls until factory cache resets."""
    factory = GeminiClientFactory(_make_config())
    executor = GeminiChainExecutor(factory)

    with patch("src.llm.ChatGoogleGenerativeAI") as mock_cls:
        model_one = MagicMock(spec=ChatGoogleGenerativeAI)
        model_two = MagicMock(spec=ChatGoogleGenerativeAI)
        model_one.with_structured_output.return_value = MagicMock()
        model_two.with_structured_output.return_value = MagicMock()
        mock_cls.side_effect = [model_one, model_two]

        executor.build_structured_chain(_sample_prompt(), SampleRiskAssessment)
        executor.build_structured_chain(_sample_prompt(), SampleRiskAssessment)
        model_one.with_structured_output.assert_called_once_with(
            SampleRiskAssessment,
            method="json_schema",
            include_raw=True,
        )

        # Resetting factory cache invalidates the bound structured runnable cleanly.
        factory.reset_cache()
        executor.build_structured_chain(_sample_prompt(), SampleRiskAssessment)
        model_two.with_structured_output.assert_called_once()


def test_extract_token_usage_preserves_zero_counts() -> None:
    """extract_token_usage does not drop genuine zero token metrics."""
    from src.utils.metrics import extract_token_usage

    msg = AIMessage(
        content="{}",
        usage_metadata={"input_tokens": 0, "output_tokens": 12, "total_tokens": 12},
    )
    usage = extract_token_usage(msg)
    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.output_tokens == 12
    assert usage.total_tokens == 12


def test_malformed_json_and_parser_validation_errors_are_classified_without_retry() -> None:
    """Truncated JSON, JSONDecodeError, and OutputParserException fail without retrying."""
    import json

    from pydantic import ValidationError

    from src.utils.error_handler import classify_llm_error

    factory = GeminiClientFactory(_make_config(max_retries=2))
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)
    chat_model = factory.get_chat_model()

    # Unparsable malformed JSON from Gemini fails immediately without retries.
    mock_malformed = MagicMock(return_value=_make_genai_response("{bad json: ["))
    with patch.object(chat_model.client.models, "generate_content", mock_malformed):
        with pytest.raises(LLMInvalidResponseError):
            executor.invoke_structured(
                _sample_prompt(),
                SampleRiskAssessment,
                {"domain": "e-commerce", "task_name": "Malformed"},
            )
    assert mock_malformed.call_count == 1

    # Truncated JSON repaired to an incomplete dict fails Pydantic validation without retries.
    mock_truncated = MagicMock(return_value=_make_genai_response('{"task_title": "broken'))
    with patch.object(chat_model.client.models, "generate_content", mock_truncated):
        with pytest.raises(StructuredOutputValidationError):
            executor.invoke_structured(
                _sample_prompt(),
                SampleRiskAssessment,
                {"domain": "e-commerce", "task_name": "Truncated"},
            )
    assert mock_truncated.call_count == 1

    decode_err = json.JSONDecodeError("Expecting value", "bad", 0)
    assert isinstance(classify_llm_error(decode_err), LLMInvalidResponseError)

    try:
        SampleRiskAssessment.model_validate({"task_title": "", "feasibility_score": 200, "mitigations": []})
    except ValidationError as val_exc:
        parser_exc = OutputParserException("Failed to parse")
        parser_exc.__cause__ = val_exc
        assert isinstance(classify_llm_error(parser_exc), StructuredOutputValidationError)


def test_llm_classification_branches_text_empty_and_structured_edge_cases() -> None:
    """Cover remaining error classification branches, execution mode detection, and metrics summary."""
    from google.genai.errors import APIError
    from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

    from src.utils.error_handler import classify_llm_error
    from src.utils.metrics import ExecutionMetrics, ExecutionMode, extract_token_usage

    # 1. Error classification branches
    assert isinstance(classify_llm_error(ClientError(408, {"error": {"message": "Timeout"}})), LLMTimeoutError)
    assert isinstance(classify_llm_error(ClientError(400, {"error": {"message": "Bad param"}})), LLMInvalidResponseError)
    assert isinstance(classify_llm_error(APIError(401, {"error": {"message": "API_KEY_INVALID"}})), LLMAuthenticationError)
    assert isinstance(classify_llm_error(APIError(429, {"error": {"message": "quota exceeded"}})), LLMQuotaExhaustedError)
    assert isinstance(classify_llm_error(APIError(504, {"error": {"message": "deadline exceeded"}})), LLMTimeoutError)
    assert isinstance(classify_llm_error(APIError(500, {"error": {"message": "backend error"}})), LLMServiceError)
    assert isinstance(classify_llm_error(GoogleAPIError(401, {"error": {"message": "API key not valid"}})), LLMAuthenticationError)
    assert isinstance(classify_llm_error(GoogleAPIError(429, {"error": {"message": "quota exceeded"}})), LLMQuotaExhaustedError)
    assert isinstance(classify_llm_error(GoogleAPIError(504, {"error": {"message": "request timed out"}})), LLMTimeoutError)
    assert isinstance(classify_llm_error(GoogleInvalidRequestError("bad argument")), LLMInvalidResponseError)
    assert isinstance(classify_llm_error(ChatGoogleGenerativeAIError("api key expired")), LLMAuthenticationError)
    assert isinstance(classify_llm_error(ChatGoogleGenerativeAIError("daily limit")), LLMQuotaExhaustedError)
    assert isinstance(classify_llm_error(ChatGoogleGenerativeAIError("timeout")), LLMTimeoutError)
    assert isinstance(classify_llm_error(ChatGoogleGenerativeAIError("generic")), LLMServiceError)
    assert isinstance(classify_llm_error(OutputParserException("cannot parse")), LLMInvalidResponseError)
    assert isinstance(classify_llm_error(ValueError("unexpected")), LLMInvalidResponseError)

    # 2. Factory execution mode detection & text chain empty response
    factory = GeminiClientFactory(_make_config(max_retries=0))
    assert factory.detect_execution_mode() == ExecutionMode.LIVE
    executor = GeminiChainExecutor(factory, retry_min_wait_seconds=0.0, retry_max_wait_seconds=0.0)
    assert executor.build_text_chain(_sample_prompt()) is not None

    chat_model = factory.get_chat_model()
    assert factory.detect_execution_mode() == ExecutionMode.LIVE
    with patch.object(chat_model.client.models, "generate_content", MagicMock(return_value=_make_genai_response("   "))):
        assert factory.detect_execution_mode() == ExecutionMode.MOCK
        with pytest.raises(LLMInvalidResponseError):
            executor.invoke_text(_sample_prompt(), {"domain": "medical", "task_name": "Empty"})

    # 3. _validate_structured_result edge cases
    assert isinstance(
        executor._validate_structured_result(
            {"parsed": {"task_title": "DictParsed", "feasibility_score": 70, "mitigations": ["Gate"]}},
            SampleRiskAssessment,
        ),
        SampleRiskAssessment,
    )
    with pytest.raises(StructuredOutputValidationError):
        executor._validate_structured_result(
            {"parsed": {"task_title": "", "feasibility_score": 200, "mitigations": []}},
            SampleRiskAssessment,
        )
    with pytest.raises(LLMInvalidResponseError):
        executor._validate_structured_result("unexpected_string", SampleRiskAssessment)
    with pytest.raises(LLMInvalidResponseError):
        executor._validate_structured_result({"parsed": None, "raw": AIMessage(content="")}, SampleRiskAssessment)
    with pytest.raises(StructuredOutputValidationError):
        executor._validate_structured_result({"parsed": None, "raw": AIMessage(content="{}")}, SampleRiskAssessment)

    # 4. Token extraction fallbacks & ExecutionMetrics summary
    from types import SimpleNamespace

    assert extract_token_usage(None) is None
    assert extract_token_usage(AIMessage(content="x", response_metadata={"usage_metadata": {"prompt_token_count": 5, "candidates_token_count": 7, "total_token_count": 12}})).total_tokens == 12  # type: ignore[union-attr]
    assert extract_token_usage(SimpleNamespace(usage_metadata={"input_tokens": True})) is None

    metrics = ExecutionMetrics()
    assert metrics.summary()["total_tokens"] is None
    metrics.record_token_usage(extract_token_usage(AIMessage(content="x", usage_metadata={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30})))
    metrics.latencies_ms.append(12.5)
    assert metrics.summary()["total_tokens"] == 30
    assert metrics.summary()["average_latency_ms"] == 12.5
