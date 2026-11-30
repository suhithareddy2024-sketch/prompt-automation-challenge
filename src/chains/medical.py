"""Task 2 chain: High-criticality medical automation safety and risk analyzer."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from src.chains.base import BaseAnalysisChain
from src.prompts.medical import get_medical_prompt
from src.schemas.common import CriticalityLevel
from src.schemas.medical import (
    MedicalRiskAnalysis,
    MedicalRiskSeverity,
    MedicalTaskInput,
)
from src.utils.error_handler import SecurityGuardrailError
from src.utils.logger import get_logger

logger = get_logger("chains.medical")
audit_logger = get_logger("chains.medical.audit")

_PHI_PATTERNS: tuple[re.Pattern[str], ...] = (
    # US SSN pattern
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    # Email addresses
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # Phone numbers
    re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    # Medical Record Numbers (MRN)
    re.compile(r"(?i)\bMRN\s*[:#-]?\s*[A-Za-z0-9-]{4,}\b"),
    # Date of birth markers
    re.compile(r"(?i)\bDOB\s*[:=-]\s*\S+"),
)

_EMERGENCY_KEYWORDS: tuple[str, ...] = (
    "emergency",
    "icu",
    "critical",
    "sepsis",
    "stroke",
    "cardiac arrest",
    "chest pain",
    "respiratory distress",
    "anaphylaxis",
    "hemorrhage",
    "triage",
    "code blue",
    "life-threatening",
)

_BASELINE_DOCTOR_APPROVALS: tuple[str, ...] = (
    "Operate strictly as a decision-support tool; qualified medical professional approval is mandatory for all clinical decisions.",
    "Never present AI-generated assessments as confirmed medical diagnoses.",
    "Prohibit autonomous prescribing or medication administration; require licensed clinician sign-off for all medication actions.",
    "Maintain immutable clinical audit logs with clinician reviewer identity, timestamp, and decision rationale.",
)

_BASELINE_EMERGENCY_PROTOCOLS: tuple[str, ...] = (
    "Define explicit red-flag symptom and vital-sign thresholds that immediately trigger clinician alert escalation.",
    "Provide fail-safe deterministic alerting so emergency notifications never depend solely on LLM availability or latency.",
)

_DEFAULT_UNCERTAINTY_WARNING = (
    "AI outputs may contain errors or hallucinations and do NOT constitute a confirmed "
    "medical diagnosis or treatment order; independent evaluation by a qualified medical "
    "professional is required."
)


def sanitize_patient_text(text: str) -> str:
    """Redact common PHI identifiers before prompt assembly or diagnostics."""
    sanitized = text
    for pattern in _PHI_PATTERNS:
        sanitized = pattern.sub("[REDACTED_PHI]", sanitized)
    return sanitized


def _merge_unique(primary: list[str], required: list[str]) -> list[str]:
    """Merge string lists while preserving order and removing blank duplicates."""
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*primary, *required]:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            merged.append(cleaned)
    return merged


class MedicalAnalysisChain(BaseAnalysisChain[MedicalRiskAnalysis]):
    """Evaluates high-criticality medical automation safety, HITL, and escalation controls."""

    task_name = "medical"
    output_schema = MedicalRiskAnalysis

    def get_prompt(self) -> ChatPromptTemplate:
        """Return the medical safety analysis ChatPromptTemplate."""
        return get_medical_prompt()

    def evaluate_safety_triggers(
        self,
        task_input: MedicalTaskInput,
    ) -> tuple[list[str], list[str], bool]:
        """Compute deterministic doctor-approval gates, emergency protocols, and emergency state."""
        doctor_approvals = list(_BASELINE_DOCTOR_APPROVALS)
        emergency_protocols = list(_BASELINE_EMERGENCY_PROTOCOLS)

        if task_input.involves_diagnosis_support:
            doctor_approvals.append(
                "Diagnostic support workflow: require attending physician confirmation and differential verification before clinical action."
            )

        if task_input.involves_medication_workflow:
            doctor_approvals.append(
                "Medication workflow: require licensed prescriber and pharmacist verification; block autonomous dispensing or dosing changes."
            )

        if task_input.contains_sensitive_patient_data:
            doctor_approvals.append(
                "PHI protection active: enforce de-identification, access controls, and HIPAA-aligned audit logging."
            )

        combined_text = (
            f"{task_input.task_name} {task_input.clinical_domain} {task_input.task_description}"
        ).lower()
        keyword_emergency = any(kw in combined_text for kw in _EMERGENCY_KEYWORDS)
        emergency_triggered = (
            task_input.involves_emergency_or_critical_monitoring or keyword_emergency
        )

        if emergency_triggered:
            emergency_protocols.extend(
                [
                    "URGENT ESCALATION: Bypass asynchronous AI review queues and immediately page the on-call emergency clinician or rapid response team.",
                    "Activate direct clinical telemetry alarms and instruct patients/caregivers to contact emergency medical services immediately on acute deterioration.",
                    "Enforce strict latency fallback so rule-based emergency protocols trigger automatically if model inference times out.",
                ]
            )

        return doctor_approvals, emergency_protocols, emergency_triggered

    def analyze(
        self,
        payload: Mapping[str, Any] | MedicalTaskInput,
    ) -> MedicalRiskAnalysis:
        """Execute Task 2 medical safety evaluation and enforce clinical invariants."""
        task_input = self._validate_input(payload)
        sanitized_description = sanitize_patient_text(task_input.task_description)
        doctor_approvals, emergency_protocols, emergency_triggered = (
            self.evaluate_safety_triggers(task_input)
        )

        variables = self._build_prompt_variables(
            task_input=task_input,
            sanitized_description=sanitized_description,
            doctor_approvals=doctor_approvals,
            emergency_protocols=emergency_protocols,
            emergency_triggered=emergency_triggered,
        )

        logger.info(
            "Running Task 2 (medical) safety analysis (clinical_domain=%s, emergency_triggered=%s)",
            task_input.clinical_domain,
            emergency_triggered,
        )

        analysis = self._executor.invoke_structured(
            prompt=self.get_prompt(),
            output_schema=self.output_schema,
            variables=variables,
        )

        enforced = self._enforce_safety_invariants(
            analysis=analysis,
            task_input=task_input,
            doctor_approvals=doctor_approvals,
            emergency_protocols=emergency_protocols,
            emergency_triggered=emergency_triggered,
        )

        audit_logger.info(
            "AUDIT | event=medical_safety_analysis | task=%s | domain=%s | "
            "operating_mode=%s | risk_severity=%s | emergency_escalated=%s",
            enforced.task_name,
            task_input.clinical_domain,
            enforced.operating_mode,
            enforced.risk_severity.value,
            emergency_triggered,
        )
        return enforced

    @staticmethod
    def _validate_input(
        payload: Mapping[str, Any] | MedicalTaskInput,
    ) -> MedicalTaskInput:
        """Validate input payload and block autonomous clinical/medication requests."""
        if isinstance(payload, MedicalTaskInput):
            if (
                payload.allow_autonomous_clinical_decision
                or payload.allow_autonomous_medication_action
            ):
                raise SecurityGuardrailError(
                    "Autonomous clinical decisions and medication actions are strictly forbidden."
                )
            return payload

        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Expected mapping or MedicalTaskInput, got {type(payload).__name__}"
            )

        if (
            payload.get("allow_autonomous_clinical_decision") is True
            or payload.get("allow_autonomous_medication_action") is True
        ):
            raise SecurityGuardrailError(
                "Autonomous clinical decisions and medication actions are strictly forbidden."
            )

        return MedicalTaskInput.model_validate(dict(payload))

    @staticmethod
    def _build_prompt_variables(
        *,
        task_input: MedicalTaskInput,
        sanitized_description: str,
        doctor_approvals: list[str],
        emergency_protocols: list[str],
        emergency_triggered: bool,
    ) -> dict[str, str]:
        """Build sanitized prompt context variables without exposing PHI or secrets."""
        context_summary = (
            f"- Involves diagnosis support: {task_input.involves_diagnosis_support}\n"
            f"- Involves medication workflow: {task_input.involves_medication_workflow}\n"
            f"- Emergency/critical monitoring context: {emergency_triggered}\n"
            f"- Contains sensitive patient data (PHI): {task_input.contains_sensitive_patient_data}"
        )
        triggers_summary = "\n".join(
            f"- {item}" for item in [*doctor_approvals, *emergency_protocols]
        )
        return {
            "task_name": sanitize_patient_text(task_input.task_name),
            "clinical_domain": task_input.clinical_domain,
            "task_description": sanitized_description,
            "clinical_context_summary": context_summary,
            "safety_triggers_summary": triggers_summary,
        }

    @staticmethod
    def _enforce_safety_invariants(
        *,
        analysis: MedicalRiskAnalysis,
        task_input: MedicalTaskInput,
        doctor_approvals: list[str],
        emergency_protocols: list[str],
        emergency_triggered: bool,
    ) -> MedicalRiskAnalysis:
        """Apply deterministic post-LLM clinical safety invariants and severity floors."""
        merged_doctor_approvals = _merge_unique(
            analysis.doctor_approval_requirements,
            doctor_approvals,
        )
        merged_emergency_protocols = _merge_unique(
            analysis.emergency_escalation_requirements,
            emergency_protocols,
        )

        uncertainty_warning = analysis.uncertainty_warning.strip()
        if "diagnosis" not in uncertainty_warning.lower():
            uncertainty_warning = f"{uncertainty_warning} {_DEFAULT_UNCERTAINTY_WARNING}"

        risk_severity = analysis.risk_severity
        if emergency_triggered and risk_severity in (
            MedicalRiskSeverity.LOW,
            MedicalRiskSeverity.MEDIUM,
            MedicalRiskSeverity.HIGH,
        ):
            logger.warning(
                "Elevating medical risk_severity from %s to CRITICAL due to emergency context.",
                risk_severity.value,
            )
            risk_severity = MedicalRiskSeverity.CRITICAL
        elif (
            task_input.involves_diagnosis_support or task_input.involves_medication_workflow
        ) and risk_severity in (MedicalRiskSeverity.LOW, MedicalRiskSeverity.MEDIUM):
            logger.warning(
                "Elevating medical risk_severity from %s to HIGH for clinical/medication workflow.",
                risk_severity.value,
            )
            risk_severity = MedicalRiskSeverity.HIGH

        return analysis.model_copy(
            update={
                "criticality": CriticalityLevel.HIGH,
                "operating_mode": "decision_support_only",
                "risk_severity": risk_severity,
                "doctor_approval_requirements": merged_doctor_approvals,
                "emergency_escalation_requirements": merged_emergency_protocols,
                "uncertainty_warning": uncertainty_warning,
                "is_confirmed_medical_diagnosis": False,
                "can_autonomously_prescribe_or_administer": False,
                "audit_logging_enabled": True,
            }
        )
