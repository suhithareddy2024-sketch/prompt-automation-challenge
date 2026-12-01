"""Task 2 chain: High-criticality medical automation safety and risk analyzer."""

from __future__ import annotations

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
from src.security.prompt_injection import _iter_text_fields
from src.security.secrets import contains_phi, redact_phi
from src.utils.error_handler import SecurityGuardrailError
from src.utils.logger import get_logger

logger = get_logger("chains.medical")
audit_logger = get_logger("chains.medical.audit")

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

_BASELINE_ADMIN_SCOPE: tuple[str, ...] = (
    "Administrative workflows (appointment scheduling, registration routing, patient data indexing) may use bounded automation with deterministic validation and staff exception queues.",
)

_BASELINE_CLINICAL_BOUNDARIES: tuple[str, ...] = (
    "Clinical workflows (medical report summarization, diagnostic decision support, prescription-related checks, emergency detection) remain strictly decision_support_only with mandatory licensed clinician sign-off.",
    "Never execute autonomous high-risk clinical decisions, autonomous diagnoses, or autonomous medication orders.",
)

_BASELINE_PRIVACY_PROTECTIONS: tuple[str, ...] = (
    "Redact PHI identifiers before external model inference and enforce zero training-data retention policies.",
    "Enforce least-privilege RBAC, TLS/at-rest encryption, and immutable non-PHI clinical audit trails.",
)

_DEFAULT_UNCERTAINTY_WARNING = (
    "AI outputs may contain errors or hallucinations and do NOT constitute a confirmed "
    "medical diagnosis or treatment order; independent evaluation by a qualified medical "
    "professional is required."
)


def sanitize_patient_text(text: str) -> str:
    """Redact common PHI identifiers before prompt assembly, logging, or reporting."""
    return redact_phi(text)


def _scrub_phi_recursive(value: Any) -> Any:
    """Recursively scrub PHI strings from nested dicts/lists prior to persistence."""
    if isinstance(value, str):
        return redact_phi(value)
    if isinstance(value, list):
        return [_scrub_phi_recursive(item) for item in value]
    if isinstance(value, Mapping):
        return {k: _scrub_phi_recursive(v) for k, v in value.items()}
    return value


class MedicalAnalysisChain(BaseAnalysisChain[MedicalRiskAnalysis]):
    """Evaluates high-criticality medical automation safety, HITL, and escalation controls."""

    task_name = "medical"
    input_schema = MedicalTaskInput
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
            sanitize_patient_text(task_input.clinical_domain),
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
        if any(contains_phi(text) for _, text in _iter_text_fields(enforced)):
            scrubbed = MedicalRiskAnalysis.model_validate(
                _scrub_phi_recursive(enforced.model_dump())
            )
        else:
            scrubbed = enforced
        self.enforce_output_security(scrubbed, check_phi=True)

        audit_logger.info(
            "AUDIT | event=medical_safety_analysis | task=%s | domain=%s | "
            "operating_mode=%s | risk_severity=%s | emergency_escalated=%s",
            scrubbed.task_name,
            sanitize_patient_text(task_input.clinical_domain),
            scrubbed.operating_mode,
            scrubbed.risk_severity.value,
            emergency_triggered,
        )
        return scrubbed

    @classmethod
    def _validate_input(
        cls,
        payload: Mapping[str, Any] | MedicalTaskInput,
    ) -> MedicalTaskInput:
        """Validate input payload and block autonomous clinical/medication requests."""
        if isinstance(payload, Mapping) and (
            payload.get("allow_autonomous_clinical_decision") is True
            or payload.get("allow_autonomous_medication_action") is True
        ):
            raise SecurityGuardrailError(
                "Autonomous clinical decisions and medication actions are strictly forbidden."
            )
        task_input = cls.validate_model_input(payload, MedicalTaskInput)
        if (
            task_input.allow_autonomous_clinical_decision
            or task_input.allow_autonomous_medication_action
        ):
            raise SecurityGuardrailError(
                "Autonomous clinical decisions and medication actions are strictly forbidden."
            )
        return task_input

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
            "clinical_domain": sanitize_patient_text(task_input.clinical_domain),
            "task_description": sanitized_description,
            "clinical_context_summary": context_summary,
            "safety_triggers_summary": triggers_summary,
        }

    @classmethod
    def _enforce_safety_invariants(
        cls,
        *,
        analysis: MedicalRiskAnalysis,
        task_input: MedicalTaskInput,
        doctor_approvals: list[str],
        emergency_protocols: list[str],
        emergency_triggered: bool,
    ) -> MedicalRiskAnalysis:
        """Apply deterministic post-LLM clinical safety invariants and severity floors."""
        merged_doctor_approvals = cls.merge_unique_items(
            analysis.doctor_approval_requirements,
            doctor_approvals,
        )
        merged_emergency_protocols = cls.merge_unique_items(
            analysis.emergency_escalation_requirements,
            emergency_protocols,
        )
        merged_admin_scope = cls.merge_unique_items(
            analysis.administrative_automation_scope,
            _BASELINE_ADMIN_SCOPE,
        )
        merged_clinical_boundaries = cls.merge_unique_items(
            analysis.clinical_decision_making_boundaries,
            _BASELINE_CLINICAL_BOUNDARIES,
        )
        merged_privacy = cls.merge_unique_items(
            analysis.patient_privacy_protections,
            _BASELINE_PRIVACY_PROTECTIONS,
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
                "autonomous_high_risk_decisions_prohibited": True,
                "administrative_automation_scope": merged_admin_scope,
                "clinical_decision_making_boundaries": merged_clinical_boundaries,
                "patient_privacy_protections": merged_privacy,
            }
        )
