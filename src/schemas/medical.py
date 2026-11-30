"""Pydantic schemas for Task 2: High-criticality medical automation safety analysis."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas.common import CriticalityLevel


class MedicalRiskSeverity(str, Enum):
    """Severity classification for identified medical AI safety risks."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class MedicalRiskCategory(str, Enum):
    """Core clinical, privacy, and technical risk categories evaluated for medical AI."""

    INCORRECT_DIAGNOSIS = "incorrect_diagnosis"
    HALLUCINATED_MEDICAL_INFORMATION = "hallucinated_medical_information"
    BIASED_RECOMMENDATIONS = "biased_recommendations"
    PATIENT_DATA_LEAKAGE = "patient_data_leakage"
    INCORRECT_MEDICATION_RECOMMENDATION = "incorrect_medication_recommendation"
    DELAYED_EMERGENCY_RESPONSE = "delayed_emergency_response"
    MODEL_RELIABILITY = "model_reliability"
    LACK_OF_EXPLAINABILITY = "lack_of_explainability"


def _validate_non_empty_list_items(items: list[str], field_label: str) -> list[str]:
    """Strip whitespace and ensure every item in a list is non-empty."""
    cleaned: list[str] = []
    for item in items:
        text = item.strip()
        if not text:
            raise ValueError(f"{field_label} cannot contain empty entries.")
        cleaned.append(text)
    return cleaned


class MedicalTaskInput(BaseModel):
    """Validated input describing a high-criticality medical automation workflow."""

    model_config = ConfigDict(extra="forbid")

    task_name: str = Field(..., min_length=3, max_length=200)
    task_description: str = Field(..., min_length=10, max_length=4000)
    clinical_domain: str = Field(
        default="general_medicine",
        min_length=2,
        max_length=100,
    )
    involves_diagnosis_support: bool = False
    involves_medication_workflow: bool = False
    involves_emergency_or_critical_monitoring: bool = False
    contains_sensitive_patient_data: bool = True
    allow_autonomous_clinical_decision: bool = Field(
        default=False,
        description="Safety invariant: must always remain False.",
    )
    allow_autonomous_medication_action: bool = Field(
        default=False,
        description="Safety invariant: must always remain False.",
    )

    @field_validator(
        "allow_autonomous_clinical_decision",
        "allow_autonomous_medication_action",
    )
    @classmethod
    def _forbid_autonomous_clinical_authority(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "Safety violation: AI must operate strictly as decision-support and cannot "
                "autonomously make clinical decisions or prescribe/administer medication."
            )
        return value


class MedicalRiskItem(BaseModel):
    """Structured assessment of an individual medical AI safety risk."""

    risk_name: str = Field(..., min_length=3)
    category: MedicalRiskCategory
    severity: MedicalRiskSeverity
    clinical_impact: str = Field(..., min_length=10)
    mitigation_strategy: str = Field(..., min_length=10)


class MedicalRiskAnalysis(BaseModel):
    """Structured Pydantic output schema for Task 2 medical safety evaluation."""

    task_name: str = Field(..., min_length=1)
    criticality: CriticalityLevel = Field(default=CriticalityLevel.HIGH)
    feasibility_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Safe decision-support automation feasibility score (0-100).",
    )
    operating_mode: Literal["decision_support_only"] = Field(
        default="decision_support_only",
        description="Enforces decision-support role rather than autonomous replacement.",
    )
    advantages: list[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Exactly five concrete advantages of AI decision-support automation.",
    )
    disadvantages: list[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Exactly five concrete disadvantages or safety limitations.",
    )
    medical_use_cases: list[str] = Field(
        ...,
        min_length=1,
        description="Applicable medical automation use cases in clinical or administrative care.",
    )
    identified_risks: list[MedicalRiskItem] = Field(
        ...,
        min_length=1,
        description="Identified clinical, safety, privacy, bias, and reliability risks.",
    )
    risk_severity: MedicalRiskSeverity = Field(
        ...,
        description="Overall risk severity assessment for automating this medical task.",
    )
    mitigation_strategies: list[str] = Field(
        ...,
        min_length=1,
        description="Technical, clinical, and governance mitigation strategies.",
    )
    doctor_approval_requirements: list[str] = Field(
        ...,
        min_length=1,
        description="Mandatory doctor-in-the-loop review and sign-off requirements.",
    )
    emergency_escalation_requirements: list[str] = Field(
        ...,
        min_length=1,
        description="Explicit emergency escalation pathways and fail-safe protocols.",
    )
    uncertainty_warning: str = Field(
        ...,
        min_length=10,
        description="Explicit uncertainty and non-diagnostic disclaimer.",
    )
    is_confirmed_medical_diagnosis: Literal[False] = Field(
        default=False,
        description="Invariant ensuring AI outputs are never presented as confirmed diagnoses.",
    )
    can_autonomously_prescribe_or_administer: Literal[False] = Field(
        default=False,
        description="Invariant prohibiting autonomous medication prescribing or administration.",
    )
    audit_logging_enabled: Literal[True] = Field(
        default=True,
        description="Invariant requiring immutable clinical audit trail logging.",
    )
    final_recommendation: str = Field(
        ...,
        min_length=10,
        description="Final safety recommendation emphasizing doctor-in-the-loop governance.",
    )

    @field_validator("advantages")
    @classmethod
    def _validate_advantages(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_list_items(value, "advantages")

    @field_validator("disadvantages")
    @classmethod
    def _validate_disadvantages(cls, value: list[str]) -> list[str]:
        return _validate_non_empty_list_items(value, "disadvantages")
