"""Automated tests for Task 2: High-criticality medical automation safety analyzer."""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types
from pydantic import SecretStr, ValidationError

from src.chains.medical import MedicalAnalysisChain, sanitize_patient_text
from src.config import GeminiConfig
from src.llm import GeminiChainExecutor, GeminiClientFactory
from src.prompts.medical import (
    MEDICAL_APPLICATION_EXAMPLES,
    MEDICAL_RISK_DIMENSIONS,
    get_medical_prompt,
)
from src.schemas.common import CriticalityLevel
from src.schemas.medical import (
    MedicalRiskAnalysis,
    MedicalRiskSeverity,
    MedicalTaskInput,
)
from src.utils.error_handler import (
    LLMInvalidResponseError,
    SecurityGuardrailError,
    StructuredOutputValidationError,
)


def _make_executor() -> tuple[GeminiClientFactory, GeminiChainExecutor]:
    config = GeminiConfig(
        api_key=SecretStr("AIzaFakeMedicalTestKey123456"),
        model="gemini-2.5-flash",
        temperature=0.2,
        max_output_tokens=2048,
        timeout_seconds=30,
        max_retries=1,
    )
    factory = GeminiClientFactory(config)
    executor = GeminiChainExecutor(
        factory,
        retry_min_wait_seconds=0.0,
        retry_max_wait_seconds=0.0,
    )
    return factory, executor


def _make_genai_response_raw(text: str) -> types.GenerateContentResponse:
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


def _make_genai_response(payload: dict[str, Any]) -> types.GenerateContentResponse:
    return _make_genai_response_raw(json.dumps(payload))


def _valid_medical_payload(
    *,
    task_name: str = "Medical Record Summarization",
    advantages: list[str] | None = None,
    disadvantages: list[str] | None = None,
    risk_severity: str = "high",
) -> dict[str, Any]:
    return {
        "task_name": task_name,
        "criticality": "high",
        "feasibility_score": 68,
        "operating_mode": "decision_support_only",
        "advantages": advantages
        if advantages is not None
        else [f"Clinical Advantage {i}" for i in range(1, 6)],
        "disadvantages": disadvantages
        if disadvantages is not None
        else [f"Clinical Disadvantage {i}" for i in range(1, 6)],
        "medical_use_cases": [
            "Medical record summarization",
            "Clinical documentation",
            "Medication interaction alerts",
        ],
        "identified_risks": [
            {
                "risk_name": "Hallucinated clinical summary details",
                "category": "hallucinated_medical_information",
                "severity": "high",
                "clinical_impact": "Fabricated history could mislead downstream clinician review.",
                "mitigation_strategy": "Cite source chart passages and require clinician sign-off.",
            },
            {
                "risk_name": "Delayed emergency recognition",
                "category": "delayed_emergency_response",
                "severity": "critical",
                "clinical_impact": "Model latency could delay critical escalation.",
                "mitigation_strategy": "Run deterministic threshold alarms independently of LLM.",
            },
        ],
        "risk_severity": risk_severity,
        "mitigation_strategies": [
            "Enforce PHI redaction prior to external inference.",
            "Require attending clinician verification before chart finalization.",
        ],
        "doctor_approval_requirements": [
            "Attending physician review required before any clinical documentation is committed.",
        ],
        "emergency_escalation_requirements": [
            "Trigger immediate bedside alert when critical vitals are detected.",
        ],
        "uncertainty_warning": (
            "Decision-support output is probabilistic and not a confirmed medical diagnosis."
        ),
        "is_confirmed_medical_diagnosis": False,
        "can_autonomously_prescribe_or_administer": False,
        "audit_logging_enabled": True,
        "final_recommendation": (
            "Deploy strictly as doctor-in-the-loop decision support with mandatory audit logging."
        ),
    }


def test_medical_prompt_contains_examples_risks_and_safety_rules() -> None:
    """Medical prompt encodes required examples, risk dimensions, and safety invariants."""
    prompt = get_medical_prompt()
    formatted = prompt.format_messages(
        task_name="Medication Interaction Alerts",
        clinical_domain="pharmacology",
        task_description="Flag potential drug-drug interactions during order entry.",
        clinical_context_summary="- Involves medication workflow: True",
        safety_triggers_summary="- Require licensed prescriber verification.",
    )

    system_text = formatted[0].content.lower()
    for example in MEDICAL_APPLICATION_EXAMPLES:
        assert example.lower() in system_text
    for risk in MEDICAL_RISK_DIMENSIONS:
        assert risk.lower() in system_text
    assert "decision-support system" in system_text
    assert "never present ai-generated findings as confirmed medical diagnoses" in system_text
    assert "Medication Interaction Alerts" in formatted[1].content


@pytest.mark.parametrize("count", [3, 4, 6])
def test_schema_requires_exactly_five_advantages_and_disadvantages(count: int) -> None:
    """MedicalRiskAnalysis rejects advantages or disadvantages counts != 5."""
    bad_adv = _valid_medical_payload(advantages=[f"Adv {i}" for i in range(count)])
    with pytest.raises(ValidationError):
        MedicalRiskAnalysis.model_validate(bad_adv)

    bad_dis = _valid_medical_payload(disadvantages=[f"Dis {i}" for i in range(count)])
    with pytest.raises(ValidationError):
        MedicalRiskAnalysis.model_validate(bad_dis)


def test_schema_rejects_blank_advantage_or_disadvantage_items() -> None:
    """Blank strings inside 5-item advantages/disadvantages fail validation."""
    blank_adv = _valid_medical_payload(advantages=["A1", "A2", "   ", "A4", "A5"])
    with pytest.raises(ValidationError):
        MedicalRiskAnalysis.model_validate(blank_adv)

    blank_dis = _valid_medical_payload(disadvantages=["D1", "", "D3", "D4", "D5"])
    with pytest.raises(ValidationError):
        MedicalRiskAnalysis.model_validate(blank_dis)


def test_medical_safety_constraints_enforced_in_schemas_and_chain() -> None:
    """Safety invariants reject autonomous diagnosis/prescribing both in schemas and chain."""
    with pytest.raises(ValidationError):
        MedicalTaskInput(
            task_name="Autonomous Diagnosis",
            task_description="Diagnose patients autonomously without doctor review.",
            allow_autonomous_clinical_decision=True,
        )

    with pytest.raises(ValidationError):
        MedicalTaskInput(
            task_name="Autonomous Prescribing",
            task_description="Prescribe antibiotics automatically.",
            allow_autonomous_medication_action=True,
        )

    for field, bad_val in (
        ("is_confirmed_medical_diagnosis", True),
        ("can_autonomously_prescribe_or_administer", True),
        ("operating_mode", "autonomous"),
        ("audit_logging_enabled", False),
    ):
        payload = _valid_medical_payload()
        payload[field] = bad_val
        with pytest.raises(ValidationError):
            MedicalRiskAnalysis.model_validate(payload)

    # Pre-LLM guardrail must block autonomous requests before touching Gemini.
    factory, executor = _make_executor()
    chain = MedicalAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()
    mock_generate = MagicMock()

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(SecurityGuardrailError):
            chain.analyze(
                {
                    "task_name": "Auto Rx",
                    "task_description": "Issue prescriptions automatically.",
                    "allow_autonomous_medication_action": True,
                }
            )
    mock_generate.assert_not_called()


def test_missing_fields_raise_validation_errors() -> None:
    """Missing required input or model output fields fail validation cleanly."""
    with pytest.raises(ValidationError):
        MedicalTaskInput.model_validate({"task_name": "Only Name"})

    factory, executor = _make_executor()
    chain = MedicalAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()

    incomplete_output = _valid_medical_payload()
    del incomplete_output["emergency_escalation_requirements"]
    del incomplete_output["doctor_approval_requirements"]
    mock_generate = MagicMock(return_value=_make_genai_response(incomplete_output))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(StructuredOutputValidationError):
            chain.analyze(
                {
                    "task_name": "Clinical Documentation",
                    "clinical_domain": "internal_medicine",
                    "task_description": "Draft SOAP notes for outpatient physician review.",
                }
            )


@pytest.mark.parametrize(
    ("raw_text", "expected_exc"),
    [
        ("", LLMInvalidResponseError),
        ("This is plain prose, not JSON.", LLMInvalidResponseError),
        (
            json.dumps(_valid_medical_payload(risk_severity="extreme_invalid")),
            StructuredOutputValidationError,
        ),
        (
            json.dumps(_valid_medical_payload(advantages=["Only one"])),
            StructuredOutputValidationError,
        ),
    ],
)
def test_invalid_model_responses_raise_expected_errors(
    raw_text: str,
    expected_exc: type[Exception],
) -> None:
    """Empty, non-JSON, or schema-violating Gemini responses are caught cleanly."""
    factory, executor = _make_executor()
    chain = MedicalAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()
    mock_generate = MagicMock(return_value=_make_genai_response_raw(raw_text))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(expected_exc):
            chain.analyze(
                {
                    "task_name": "Medical Image Analysis Assistance",
                    "clinical_domain": "radiology",
                    "task_description": "Highlight suspicious nodules for radiologist review.",
                }
            )


def test_phi_redaction_and_audit_logging_on_valid_analysis(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """PHI identifiers are scrubbed before inference and structured audit logs are emitted."""
    sample_text = (
        "Summarize chart for MRN-998877, SSN 123-45-6789, DOB: 1980-05-14, "
        "contact patient@example.com or (555) 123-4567."
    )
    scrubbed = sanitize_patient_text(sample_text)
    assert "123-45-6789" not in scrubbed
    assert "MRN-998877" not in scrubbed
    assert "patient@example.com" not in scrubbed
    assert "555" not in scrubbed
    assert "[REDACTED_PHI]" in scrubbed

    factory, executor = _make_executor()
    chain = MedicalAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()
    mock_generate = MagicMock(
        return_value=_make_genai_response(_valid_medical_payload(risk_severity="low"))
    )

    audit_records: list[str] = []

    class _AuditCapture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            audit_records.append(record.getMessage())

    audit_logger = logging.getLogger("risk_analyzer.chains.medical.audit")
    audit_logger.setLevel(logging.INFO)
    handler = _AuditCapture()
    audit_logger.addHandler(handler)

    try:
        with patch.object(chat_model.client.models, "generate_content", mock_generate):
            result = chain.analyze(
                {
                    "task_name": "Medical Record Summarization",
                    "clinical_domain": "oncology",
                    "task_description": sample_text,
                    "involves_diagnosis_support": True,
                }
            )
    finally:
        audit_logger.removeHandler(handler)

    assert result.criticality == CriticalityLevel.HIGH
    assert result.operating_mode == "decision_support_only"
    assert result.is_confirmed_medical_diagnosis is False
    assert result.can_autonomously_prescribe_or_administer is False
    assert result.audit_logging_enabled is True
    assert len(result.advantages) == 5
    assert len(result.disadvantages) == 5
    # Diagnostic support elevates LOW severity floor to HIGH.
    assert result.risk_severity == MedicalRiskSeverity.HIGH

    # Ensure raw PHI was never sent to Gemini.
    sent_contents = str(mock_generate.call_args)
    assert "123-45-6789" not in sent_contents
    assert "patient@example.com" not in sent_contents

    # Ensure audit log was emitted without raw patient text.
    assert any("AUDIT | event=medical_safety_analysis" in msg for msg in audit_records)
    assert all("123-45-6789" not in msg for msg in audit_records)


@pytest.mark.parametrize(
    "task_payload",
    [
        {
            "task_name": "Patient Monitoring Alerts",
            "clinical_domain": "cardiology",
            "task_description": "Monitor telemetry streams for acute deterioration.",
            "involves_emergency_or_critical_monitoring": True,
        },
        {
            "task_name": "Early Sepsis Screening",
            "clinical_domain": "icu",
            "task_description": "Detect early sepsis markers in inpatient vitals.",
            "involves_emergency_or_critical_monitoring": False,
        },
    ],
)
def test_emergency_escalation_logic_elevates_severity_and_adds_protocols(
    task_payload: dict[str, Any],
) -> None:
    """Explicit or keyword-detected emergencies enforce CRITICAL severity and urgent escalation."""
    factory, executor = _make_executor()
    chain = MedicalAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()

    # Mock an LLM response that underestimated severity as MEDIUM.
    mock_generate = MagicMock(
        return_value=_make_genai_response(
            _valid_medical_payload(
                task_name=task_payload["task_name"],
                risk_severity="medium",
            )
        )
    )

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = chain.analyze(task_payload)

    assert result.risk_severity == MedicalRiskSeverity.CRITICAL
    assert any(
        "urgent escalation" in item.lower()
        for item in result.emergency_escalation_requirements
    )
    assert any(
        "emergency medical services" in item.lower()
        for item in result.emergency_escalation_requirements
    )
    assert result.autonomous_high_risk_decisions_prohibited is True
    assert result.administrative_automation_scope
    assert result.clinical_decision_making_boundaries
    assert result.patient_privacy_protections


def test_medical_model_input_phi_output_scrubbing_and_disclaimer_fallback() -> None:
    """Direct MedicalTaskInput, medication elevation, disclaimer fallback, and output PHI scrubbing work."""
    factory, executor = _make_executor()
    chain = MedicalAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()

    task_model = MedicalTaskInput(
        task_name="Prescription Interaction Check",
        clinical_domain="pharmacology",
        task_description="Check outpatient prescriptions for drug-drug interactions before sign-off.",
        involves_medication_workflow=True,
    )
    llm_payload = _valid_medical_payload(
        task_name="Chart for Patient: John Smith (SSN 123-45-6789)",
        risk_severity="low",
    )
    llm_payload["uncertainty_warning"] = "Probabilistic decision support output requiring review."

    with patch.object(
        chat_model.client.models,
        "generate_content",
        MagicMock(return_value=_make_genai_response(llm_payload)),
    ):
        result = chain.analyze(task_model)

    assert result.risk_severity == MedicalRiskSeverity.HIGH
    assert "diagnosis" in result.uncertainty_warning.lower()
    assert "123-45-6789" not in result.task_name
    assert "John Smith" not in result.task_name
    assert "[REDACTED_PHI]" in result.task_name
    assert any("pharmacist verification" in req.lower() for req in result.doctor_approval_requirements)

    with pytest.raises(TypeError):
        chain.analyze("invalid_string_payload")  # type: ignore[arg-type]
