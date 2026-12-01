"""Pydantic schemas for Task 3: Classical AI vs. quantum computing comparison."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from src.schemas.common import CriticalityLevel, validate_non_empty_list_items


class QuantumMaturityStage(StrEnum):
    """Current technological readiness of quantum computing for a task tier."""

    THEORETICAL = "theoretical"
    EXPERIMENTAL_NISQ = "experimental_nisq"
    HYBRID_PILOT = "hybrid_pilot"
    PRODUCTION_READY = "production_ready"


class FeasibilityAssessment(BaseModel):
    """Structured feasibility evaluation for classical AI or quantum computing."""

    score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Practical present-day feasibility score from 0 to 100.",
    )
    maturity_stage: QuantumMaturityStage | None = Field(
        default=None,
        description="Readiness stage (applicable to quantum computing evaluations).",
    )
    rationale: str = Field(
        ...,
        min_length=10,
        description="Evidence-based explanation of current feasibility.",
    )


class ComparisonMatrix(BaseModel):
    """Ten technical comparison dimensions complementing the feasibility assessments."""

    computational_capabilities: str = Field(..., min_length=10)
    optimization: str = Field(..., min_length=10)
    processing_requirements: str = Field(..., min_length=10)
    accuracy_and_reliability: str = Field(..., min_length=10)
    hardware_availability: str = Field(..., min_length=10)
    scalability: str = Field(..., min_length=10)
    practical_applications: str = Field(..., min_length=10)
    security_considerations: str = Field(..., min_length=10)
    practical_limitations: str = Field(..., min_length=10)
    future_possibilities: str = Field(..., min_length=10)


class QuantumConceptsSummary(BaseModel):
    """Structured explanations of foundational quantum computing concepts and NISQ limits."""

    qubits: str = Field(..., min_length=10)
    superposition: str = Field(..., min_length=10)
    entanglement: str = Field(..., min_length=10)
    quantum_gates: str = Field(..., min_length=10)
    quantum_algorithms: str = Field(..., min_length=10)
    quantum_machine_learning: str = Field(..., min_length=10)
    hybrid_quantum_classical_computing: str = Field(..., min_length=10)
    qubit_instability: str = Field(..., min_length=10)
    quantum_hardware_limitations: str = Field(..., min_length=10)
    noise_and_decoherence: str = Field(..., min_length=10)
    quantum_error_correction: str = Field(..., min_length=10)
    nisq_systems: str = Field(..., min_length=10)


class QuantumComparisonRisk(BaseModel):
    """Identified technical, operational, or security risk for the evaluated tier."""

    risk_name: str = Field(..., min_length=3)
    applies_to: Literal["classical_ai", "quantum_computing", "both"]
    severity: Literal["low", "medium", "high", "critical"]
    description: str = Field(..., min_length=10)
    mitigation: str = Field(..., min_length=10)


class QuantumTaskInput(BaseModel):
    """Validated input specification for comparing classical AI vs. quantum automation."""

    model_config = ConfigDict(extra="forbid")

    criticality_level: CriticalityLevel
    task_category: str = Field(..., min_length=3, max_length=200)
    task_examples: list[str] = Field(default_factory=list)
    focus_question: str = Field(
        default="Evaluate present-day practicality versus theoretical future potential.",
        min_length=5,
        max_length=1000,
    )


class QuantumComparisonAnalysis(BaseModel):
    """Structured Pydantic output schema for Task 3 classical vs. quantum comparison."""

    criticality_level: CriticalityLevel
    task_category: str = Field(..., min_length=3)
    classical_ai_feasibility: FeasibilityAssessment
    quantum_computing_feasibility: FeasibilityAssessment
    classical_ai_advantages: list[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Exactly five concrete advantages of classical AI for this criticality tier.",
    )
    quantum_computing_advantages: list[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Five realistic theoretical or hybrid advantages of quantum computing, scoped honestly.",
    )
    key_comparison_points: list[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Five meaningful comparison points for this criticality tier covering processing capabilities, optimization, scalability, reliability, and practical applications.",
    )
    comparison_matrix: ComparisonMatrix
    quantum_concepts: QuantumConceptsSummary
    limitations: list[str] = Field(
        ...,
        min_length=5,
        description="At least five concrete hardware, algorithmic, and practical limitations/disadvantages of present-day quantum computing.",
    )
    risk_analysis: list[QuantumComparisonRisk] = Field(..., min_length=1)
    hybrid_computing_possibilities: list[str] = Field(..., min_length=1)
    theoretical_vs_practical_distinction: str = Field(..., min_length=15)
    why_classical_ai_remains_practical: str = Field(..., min_length=15)
    can_replace_classical_ai_currently: Literal[False] = Field(
        default=False,
        description="Invariant confirming quantum computers cannot currently replace classical AI.",
    )
    quantum_automatically_faster_claim_rejected: Literal[True] = Field(
        default=True,
        description="Invariant rejecting unqualified claims that quantum is automatically faster.",
    )
    no_fabricated_benchmarks_confirmed: Literal[True] = Field(
        default=True,
        description="Invariant confirming no fabricated quantum benchmarks are reported.",
    )
    final_recommendation: str = Field(..., min_length=15)

    @field_validator(
        "classical_ai_advantages",
        "quantum_computing_advantages",
        "key_comparison_points",
        "limitations",
        "hybrid_computing_possibilities",
    )
    @classmethod
    def _validate_non_empty_entries(
        cls, value: list[str], info: ValidationInfo
    ) -> list[str]:
        return validate_non_empty_list_items(value, info.field_name or "items")
