"""Centralized application orchestrator coordinating security, tasks, metrics, and reports."""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.chains import (
    BaseAnalysisChain,
    EcommerceAnalysisChain,
    MedicalAnalysisChain,
    QuantumComparisonChain,
)
from src.config import AppConfig, validate_environment
from src.llm import GeminiChainExecutor, GeminiClientFactory
from src.reports.report_generator import ReportGenerator
from src.schemas.common import CriticalityLevel
from src.schemas.ecommerce import EcommerceRiskAnalysis
from src.schemas.medical import MedicalRiskAnalysis
from src.schemas.quantum import QuantumComparisonAnalysis
from src.security.input_validation import sanitize_and_validate_payload
from src.security.prompt_injection import (
    PromptInjectionDetector,
    validate_output_safety,
)
from src.security.secrets import register_secret_for_masking
from src.utils.error_handler import (
    ChainExecutionError,
    ConfigurationError,
    RiskAnalyzerError,
    SecurityGuardrailError,
    StructuredOutputValidationError,
)
from src.utils.logger import get_logger
from src.utils.metrics import (
    ExecutionMetrics,
    ExecutionMode,
    TaskExecutionRecord,
    TaskStatus,
)

logger = get_logger("orchestrator")


class OrchestrationResult(BaseModel):
    """Structured result returned by executing a single task through the orchestrator."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_name: str
    status: TaskStatus
    result: Any
    metrics: TaskExecutionRecord
    report_paths: dict[str, Path] = Field(default_factory=dict)


class OrchestrationSuiteResult(BaseModel):
    """Structured result returned by running all three tasks sequentially."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: TaskStatus
    results: dict[str, OrchestrationResult]
    summary_report_paths: dict[str, Path] = Field(default_factory=dict)
    total_duration_ms: float
    metrics_summary: dict[str, Any]


def _normalize_raw_payload(payload: Mapping[str, Any] | BaseModel) -> dict[str, Any]:
    """Convert BaseModel or nested BaseModels into plain dicts before sanitization."""
    if isinstance(payload, BaseModel):
        return payload.model_dump()
    if not isinstance(payload, Mapping):
        raise SecurityGuardrailError(
            f"Task payload must be a mapping or Pydantic model, got {type(payload).__name__}."
        )
    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, BaseModel):
            normalized[key] = value.model_dump()
        else:
            normalized[key] = value
    return normalized


class RiskAnalysisOrchestrator:
    """Coordinates security validation, task chain execution, metrics, and reporting."""

    def __init__(
        self,
        config: AppConfig,
        *,
        executor: GeminiChainExecutor | None = None,
        report_generator: ReportGenerator | None = None,
        injection_detector: PromptInjectionDetector | None = None,
    ) -> None:
        try:
            validate_environment(config, require_api_key=False)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc

        if config.gemini.is_api_key_configured and config.gemini.api_key is not None:
            register_secret_for_masking(config.gemini.api_key.get_secret_value())

        self._config = config
        self._metrics = executor.metrics if executor is not None else ExecutionMetrics()
        self._llm_factory = (
            executor.factory if executor is not None else GeminiClientFactory(config.gemini)
        )
        self._llm_executor = executor or GeminiChainExecutor(
            self._llm_factory,
            metrics=self._metrics,
        )
        self._report_generator = report_generator or ReportGenerator(config.output_dir)
        self._injection_detector = injection_detector or PromptInjectionDetector()

        self._chain_instances: dict[str, BaseAnalysisChain[Any]] = {
            "ecommerce": EcommerceAnalysisChain(self._llm_executor),
            "medical": MedicalAnalysisChain(self._llm_executor),
            "quantum": QuantumComparisonChain(self._llm_executor),
        }

    @property
    def config(self) -> AppConfig:
        """Return the active application configuration."""
        return self._config

    @property
    def llm_executor(self) -> GeminiChainExecutor:
        """Return the shared Gemini LCEL executor."""
        return self._llm_executor

    @property
    def metrics(self) -> ExecutionMetrics:
        """Return the aggregate execution metrics collector."""
        return self._metrics

    @property
    def report_generator(self) -> ReportGenerator:
        """Return the safe report generator."""
        return self._report_generator

    def list_registered_tasks(self) -> list[str]:
        """Return the names of registered analysis task engines."""
        return list(self._chain_instances.keys())

    def run_ecommerce_task(
        self,
        payload: Mapping[str, Any] | BaseModel,
        *,
        generate_report: bool = True,
        report_prefix: str | None = None,
    ) -> OrchestrationResult:
        """Execute Task 1 (Medium-Criticality E-commerce Automation Risk Analyzer)."""
        return self.run_task(
            "ecommerce",
            payload,
            generate_report=generate_report,
            report_prefix=report_prefix,
        )

    def run_medical_task(
        self,
        payload: Mapping[str, Any] | BaseModel,
        *,
        generate_report: bool = True,
        report_prefix: str | None = None,
    ) -> OrchestrationResult:
        """Execute Task 2 (High-Criticality Medical Safety Analyzer)."""
        return self.run_task(
            "medical",
            payload,
            generate_report=generate_report,
            report_prefix=report_prefix,
        )

    def run_quantum_task(
        self,
        payload: Mapping[str, Any] | BaseModel | None = None,
        *,
        run_all_categories: bool = False,
        generate_report: bool = True,
        report_prefix: str | None = None,
    ) -> OrchestrationResult:
        """Execute Task 3 (Classical AI vs. Quantum Computing Comparison)."""
        effective_payload: Mapping[str, Any] | BaseModel
        if payload is None:
            effective_payload = {
                "criticality_level": CriticalityLevel.LOW.value,
                "run_all_categories": True,
            }
        elif run_all_categories:
            raw = _normalize_raw_payload(payload)
            raw["run_all_categories"] = True
            effective_payload = raw
        else:
            effective_payload = payload

        return self.run_task(
            "quantum",
            effective_payload,
            generate_report=generate_report,
            report_prefix=report_prefix,
        )

    def run_task(
        self,
        task_name: str,
        payload: Mapping[str, Any] | BaseModel,
        *,
        generate_report: bool = True,
        report_prefix: str | None = None,
    ) -> OrchestrationResult:
        """Execute a registered task engine with validation, security checks, metrics, and reporting."""
        if task_name not in self._chain_instances:
            raise ValueError(f"Unsupported task engine: {task_name!r}")

        chain = self._chain_instances[task_name]
        start_time = time.perf_counter()

        prev_total = self._metrics.total_runs
        prev_retries = self._metrics.retry_attempts
        prev_api_failures = self._metrics.api_failures
        prev_cache_hits = self._metrics.cache_hits
        self._metrics.last_token_usage = None

        status = TaskStatus.RUNNING
        error_type: str | None = None
        validated_result: Any = None
        report_paths: dict[str, Path] = {}

        try:
            # 1. Input normalization, length/depth validation, and prompt-injection scanning.
            raw_dict = _normalize_raw_payload(payload)
            sanitized_payload = sanitize_and_validate_payload(raw_dict)
            self._injection_detector.inspect_payload(sanitized_payload)

            # 2. Execute selected LangChain task pipeline.
            if task_name == "quantum" and sanitized_payload.pop("run_all_categories", False):
                assert isinstance(chain, QuantumComparisonChain)
                validated_result = chain.analyze_all_categories()
            else:
                validated_result = chain.analyze(sanitized_payload)

            # 3. Validate structured output schema and output safety.
            self._validate_task_output(task_name, validated_result)
            validate_output_safety(validated_result)

            status = TaskStatus.SUCCEEDED
        except SecurityGuardrailError as exc:
            status = TaskStatus.BLOCKED_BY_SECURITY
            error_type = type(exc).__name__
            raise
        except (RiskAnalyzerError, ValidationError) as exc:
            status = TaskStatus.FAILED
            error_type = type(exc).__name__
            raise
        except Exception as exc:
            status = TaskStatus.FAILED
            error_type = type(exc).__name__
            raise ChainExecutionError(
                f"Task {task_name!r} failed unexpectedly: {exc}"
            ) from exc
        finally:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            llm_invoked = self._metrics.total_runs > prev_total
            execution_mode = (
                self._llm_factory.detect_execution_mode()
                if llm_invoked
                else ExecutionMode.LIVE
            )
            record = TaskExecutionRecord(
                task_name=task_name,
                status=status,
                duration_ms=round(elapsed_ms, 2),
                retry_attempts=max(0, self._metrics.retry_attempts - prev_retries),
                api_failures=max(0, self._metrics.api_failures - prev_api_failures),
                token_usage=self._metrics.last_token_usage if llm_invoked else None,
                cache_hit=(self._metrics.cache_hits - prev_cache_hits) > 0,
                execution_mode=execution_mode,
                error_type=error_type,
            )
            self._metrics.records.append(record)

        # 4. Generate persistent JSON/Markdown reports outside LLM execution block.
        if generate_report:
            try:
                report_paths = self._report_generator.export_task_report(
                    task_name=task_name,
                    analysis=validated_result,
                    metrics=record,
                    prefix=report_prefix,
                )
                record.report_paths = {k: str(v) for k, v in report_paths.items()}
            except Exception as exc:
                record.status = TaskStatus.FAILED
                record.error_type = type(exc).__name__
                raise

        logger.info(
            "Task %r completed (status=%s, duration=%.1fms, retries=%d)",
            task_name,
            status.value,
            record.duration_ms,
            record.retry_attempts,
        )
        return OrchestrationResult(
            task_name=task_name,
            status=status,
            result=validated_result,
            metrics=record,
            report_paths=report_paths,
        )

    def run_all_tasks(
        self,
        *,
        ecommerce_payload: Mapping[str, Any] | BaseModel,
        medical_payload: Mapping[str, Any] | BaseModel,
        quantum_payload: Mapping[str, Any] | BaseModel | None = None,
        generate_report: bool = True,
        report_prefix: str = "suite",
    ) -> OrchestrationSuiteResult:
        """Run Task 1, Task 2, and Task 3 sequentially and export an aggregate report."""
        suite_start = time.perf_counter()
        results: dict[str, OrchestrationResult] = {}

        results["ecommerce"] = self.run_ecommerce_task(
            ecommerce_payload,
            generate_report=generate_report,
            report_prefix=report_prefix,
        )
        results["medical"] = self.run_medical_task(
            medical_payload,
            generate_report=generate_report,
            report_prefix=report_prefix,
        )
        results["quantum"] = self.run_quantum_task(
            quantum_payload,
            run_all_categories=(quantum_payload is None),
            generate_report=generate_report,
            report_prefix=report_prefix,
        )

        total_duration_ms = round((time.perf_counter() - suite_start) * 1000.0, 2)
        metrics_summary = self._metrics.summary()

        summary_report_paths: dict[str, Path] = {}
        if generate_report:
            suite_export_payload = {
                "status": TaskStatus.SUCCEEDED.value,
                "total_duration_ms": total_duration_ms,
                "metrics_summary": metrics_summary,
                "tasks": {
                    name: {
                        "status": res.status.value,
                        "metrics": res.metrics,
                        "analysis": res.result,
                    }
                    for name, res in results.items()
                },
            }
            summary_report_paths = self._report_generator.export_task_report(
                task_name="all_tasks_summary",
                analysis=suite_export_payload,
                metrics=metrics_summary,
                prefix=report_prefix,
            )

        return OrchestrationSuiteResult(
            status=TaskStatus.SUCCEEDED,
            results=results,
            summary_report_paths=summary_report_paths,
            total_duration_ms=total_duration_ms,
            metrics_summary=metrics_summary,
        )

    @staticmethod
    def _validate_task_output(task_name: str, result: Any) -> None:
        """Verify that task output conforms strictly to the expected Pydantic contract."""
        expected_types: dict[str, type[BaseModel]] = {
            "ecommerce": EcommerceRiskAnalysis,
            "medical": MedicalRiskAnalysis,
            "quantum": QuantumComparisonAnalysis,
        }
        expected_cls = expected_types[task_name]

        if task_name == "quantum" and isinstance(result, Mapping):
            if not result or not all(isinstance(v, expected_cls) for v in result.values()):
                raise StructuredOutputValidationError(
                    "Quantum multi-category output did not conform to QuantumComparisonAnalysis."
                )
            return

        if not isinstance(result, expected_cls):
            raise StructuredOutputValidationError(
                f"Task {task_name!r} returned {type(result).__name__}, expected {expected_cls.__name__}."
            )
