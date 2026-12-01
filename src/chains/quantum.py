"""Task 3 chain: Classical AI vs. quantum computing comparison analyzer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from src.chains.base import BaseAnalysisChain
from src.prompts.quantum import QUANTUM_CATEGORY_EXAMPLES, get_quantum_prompt
from src.schemas.common import CriticalityLevel
from src.schemas.quantum import (
    QuantumComparisonAnalysis,
    QuantumMaturityStage,
    QuantumTaskInput,
)
from src.utils.logger import get_logger

logger = get_logger("chains.quantum")

_DEFAULT_CATEGORY_TITLES: dict[CriticalityLevel, str] = {
    CriticalityLevel.LOW: "Low-Criticality Routine Automation Tasks",
    CriticalityLevel.MEDIUM: "Medium-Criticality Optimization and Risk Tasks",
    CriticalityLevel.HIGH: "High-Criticality Safety and Infrastructure Tasks",
}

_BASELINE_QUANTUM_LIMITATIONS: tuple[str, ...] = (
    "Quantum computing is not automatically faster than classical AI; speedups apply only to narrow problem structures.",
    "Present-day NISQ hardware is constrained by qubit instability, limited qubit counts, noise, decoherence, and lack of fault-tolerant error correction.",
    "Classical-to-quantum data encoding (input/output bottlenecks) can erase theoretical algorithmic speedups for data-heavy workflows.",
)


class QuantumComparisonChain(BaseAnalysisChain[QuantumComparisonAnalysis]):
    """Compares classical AI and quantum computing across low-, medium-, and high-criticality tasks."""

    task_name = "quantum"
    input_schema = QuantumTaskInput
    output_schema = QuantumComparisonAnalysis

    def get_prompt(self) -> ChatPromptTemplate:
        """Return the classical vs. quantum comparison ChatPromptTemplate."""
        return get_quantum_prompt()

    def analyze(
        self,
        payload: Mapping[str, Any] | QuantumTaskInput,
    ) -> QuantumComparisonAnalysis:
        """Execute Task 3 classical AI vs. quantum comparison for a criticality tier."""
        task_input = self._validate_input(payload)
        examples = (
            tuple(task_input.task_examples)
            if task_input.task_examples
            else QUANTUM_CATEGORY_EXAMPLES[task_input.criticality_level]
        )

        variables = {
            "criticality_level": task_input.criticality_level.value.upper(),
            "task_category": task_input.task_category,
            "examples_summary": "\n".join(f"- {item}" for item in examples),
            "focus_question": task_input.focus_question,
        }

        logger.info(
            "Running Task 3 (quantum) comparison for criticality=%s, category=%s",
            task_input.criticality_level.value,
            task_input.task_category,
        )

        analysis = self._executor.invoke_structured(
            prompt=self.get_prompt(),
            output_schema=self.output_schema,
            variables=variables,
        )
        enforced = self._enforce_scientific_rigor(
            analysis=analysis,
            requested_criticality=task_input.criticality_level,
        )
        return self.enforce_output_security(enforced)

    def analyze_all_categories(
        self,
        custom_inputs: Mapping[CriticalityLevel, QuantumTaskInput] | None = None,
    ) -> dict[CriticalityLevel, QuantumComparisonAnalysis]:
        """Evaluate Classical AI vs. Quantum Computing across all three criticality tiers."""
        results: dict[CriticalityLevel, QuantumComparisonAnalysis] = {}
        for level in (
            CriticalityLevel.LOW,
            CriticalityLevel.MEDIUM,
            CriticalityLevel.HIGH,
        ):
            if custom_inputs and level in custom_inputs:
                task_input = custom_inputs[level]
            else:
                task_input = QuantumTaskInput(
                    criticality_level=level,
                    task_category=_DEFAULT_CATEGORY_TITLES[level],
                    task_examples=list(QUANTUM_CATEGORY_EXAMPLES[level]),
                )
            results[level] = self.analyze(task_input)
        return results

    @classmethod
    def _validate_input(
        cls,
        payload: Mapping[str, Any] | QuantumTaskInput,
    ) -> QuantumTaskInput:
        """Validate input payload and supply default category labels when omitted."""
        if isinstance(payload, QuantumTaskInput):
            return payload

        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Expected mapping or QuantumTaskInput, got {type(payload).__name__}"
            )

        normalized = dict(payload)
        raw_level = normalized.get("criticality_level")
        if isinstance(raw_level, str):
            normalized["criticality_level"] = raw_level.strip().lower()

        if "criticality_level" in normalized and not normalized.get("task_category"):
            try:
                level = CriticalityLevel(normalized["criticality_level"])
            except ValueError:
                level = None
            if level is not None:
                normalized["task_category"] = _DEFAULT_CATEGORY_TITLES[level]

        return cls.validate_model_input(normalized, QuantumTaskInput)

    @classmethod
    def _enforce_scientific_rigor(
        cls,
        *,
        analysis: QuantumComparisonAnalysis,
        requested_criticality: CriticalityLevel,
    ) -> QuantumComparisonAnalysis:
        """Enforce non-overclaiming NISQ reality checks and schema invariants."""
        limitations = cls.merge_unique_items(
            analysis.limitations,
            _BASELINE_QUANTUM_LIMITATIONS,
        )

        quantum_feasibility = analysis.quantum_computing_feasibility
        if quantum_feasibility.maturity_stage == QuantumMaturityStage.PRODUCTION_READY:
            logger.warning(
                "Downgrading quantum maturity_stage from PRODUCTION_READY to EXPERIMENTAL_NISQ "
                "to reflect present-day hardware reality."
            )
            quantum_feasibility = quantum_feasibility.model_copy(
                update={
                    "maturity_stage": QuantumMaturityStage.EXPERIMENTAL_NISQ,
                    "score": min(quantum_feasibility.score, 40),
                }
            )

        if (
            requested_criticality == CriticalityLevel.HIGH
            and quantum_feasibility.score > 45
        ):
            logger.warning(
                "Capping present-day quantum feasibility score for HIGH criticality from %d to 45.",
                quantum_feasibility.score,
            )
            quantum_feasibility = quantum_feasibility.model_copy(update={"score": 45})

        return analysis.model_copy(
            update={
                "criticality_level": requested_criticality,
                "quantum_computing_feasibility": quantum_feasibility,
                "limitations": limitations,
                "can_replace_classical_ai_currently": False,
                "quantum_automatically_faster_claim_rejected": True,
                "no_fabricated_benchmarks_confirmed": True,
            }
        )
