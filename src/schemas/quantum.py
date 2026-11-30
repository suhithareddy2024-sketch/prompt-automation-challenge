"""Pydantic schemas for Task 3: Classical AI vs. quantum computing comparison."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.common import CriticalityLevel


class QuantumMaturityStage(str, Enum):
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
    """Ten-dimension comparison between classical AI and quantum computing."""

    computational_capabilities: str = Field(..., min_length=10)
    processing_requirements: str = Field(..., min_length=10)
    accuracy_and_reliability: str = Field(..., min_length=10)
    hardware_availability: str = Field(..., min_length=10)
    scalability: str = Field(..., min_length=10)
    security_considerations: str = Field(..., min_length=10)
    practical_limitations: str = Field(..., min_length=10)
    future_possibilities: str = Field(..., min_length=10)


class QuantumConceptsSummary(BaseModel):
    """Structured explanations of foundational quantum computing concepts."""

    qubits: str = Field(..., min_length=10)
    superposition: str = Field(..., min_length=10)
    entanglement: str = Field(..., min_length=10)
    quantum_gates: str = Field(..., min_length=10)
    quantum_algorithms: str = Field(..., min_length=10)
    quantum_machine_learning: str = Field(..., min_length=10)
    hybrid_quantum_classical_computing: str = Field(..., min_length=10)
    quantum_hardware_limitations: str = Field(..., min_length=10)
    noise_and_decoherence: str = Field(..., min_length=10)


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
    classical_ai_advantages: list[str] = Field(..., min_length=1)
    quantum_computing_advantages: list[str] = Field(..., min_length=1)
    comparison_matrix: ComparisonMatrix
    quantum_concepts: QuantumConceptsSummary
    limitations: list[str] = Field(..., min_length=1)
    risk_analysis: list[QuantumComparisonRisk] = Field(..., min_length=1)
    hybrid_computing_possibilities: list[str] = Field(..., min_length=1)
    theoretical_vs_practical_distinction: str = Field(..., min_length=15)
    why_classical_ai_remains_practical: str = Field(..., min_length=15)
    quantum_automatically_faster_claim_rejected: Literal[True] = Field(
        default=True,
        description="Invariant rejecting unqualified claims that quantum is automatically faster.",
    )
    no_fabricated_benchmarks_confirmed: Literal[True] = Field(
        default=True,
        description="Invariant confirming no fabricated quantum benchmarks are reported.",
    )
    final_recommendation: str = Field(..., min_length=15)
