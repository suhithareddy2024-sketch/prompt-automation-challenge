"""Automated tests for Task 3: Classical AI vs. quantum computing comparison."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types
from pydantic import SecretStr, ValidationError

from src.chains.quantum import QuantumComparisonChain
from src.config import GeminiConfig
from src.llm import GeminiChainExecutor, GeminiClientFactory
from src.prompts.quantum import (
    COMPARISON_DIMENSIONS_REQUIRED,
    QUANTUM_CATEGORY_EXAMPLES,
    QUANTUM_CONCEPTS_REQUIRED,
    get_quantum_prompt,
)
from src.schemas.common import CriticalityLevel
from src.schemas.quantum import (
    QuantumComparisonAnalysis,
    QuantumMaturityStage,
)
from src.utils.error_handler import (
    LLMInvalidResponseError,
    StructuredOutputValidationError,
)


def _make_executor() -> tuple[GeminiClientFactory, GeminiChainExecutor]:
    config = GeminiConfig(
        api_key=SecretStr("AIzaFakeQuantumTestKey123456"),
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


def _valid_quantum_payload(
    *,
    criticality_level: str = "medium",
    task_category: str = "Medium-Criticality Optimization and Risk Tasks",
    quantum_score: int = 25,
    maturity_stage: str = "experimental_nisq",
) -> dict[str, Any]:
    return {
        "criticality_level": criticality_level,
        "task_category": task_category,
        "classical_ai_feasibility": {
            "score": 88,
            "maturity_stage": None,
            "rationale": "Mature classical ML and operations-research pipelines run reliably in production.",
        },
        "quantum_computing_feasibility": {
            "score": quantum_score,
            "maturity_stage": maturity_stage,
            "rationale": "Current NISQ hardware remains experimental with noisy qubits and no demonstrated broad advantage.",
        },
        "classical_ai_advantages": [
            "Mature GPU/CPU ecosystem, tooling, and predictable inference latency.",
            "Lower operational cost and proven deterministic guardrails.",
            "Deterministic software testing, CI/CD, and observability pipelines.",
            "Horizontal cloud scaling across commodity accelerators.",
            "Seamless integration with relational databases and APIs without encoding overhead.",
        ],
        "quantum_computing_advantages": [
            "Theoretical asymptotic potential for specialized combinatorial optimization or simulation subroutines.",
            "Interference-based amplitude amplification for structured search problems.",
            "Natural representation of quantum many-body Hamiltonians for chemistry/materials.",
            "Linear-algebra subroutines (HHL-style) under idealized fault-tolerant assumptions.",
            "Hybrid variational exploration when paired with classical outer-loop optimizers.",
        ],
        "key_comparison_points": [
            "Processing capabilities: Classical GPUs handle dense tensor workloads today; NISQ QPUs are constrained to shallow circuits.",
            "Optimization: Classical MILP/metaheuristics solve large enterprise instances reliably; QAOA remains experimental.",
            "Scalability: Classical clusters scale horizontally; physical qubit error rates limit circuit depth and width.",
            "Reliability: Classical inference is reproducible; NISQ circuits suffer stochastic noise and decoherence.",
            "Practical applications: Classical AI powers production automation now; quantum remains restricted to R&D pilots.",
        ],
        "comparison_matrix": {
            "computational_capabilities": "Classical AI excels at high-dimensional pattern recognition; quantum targets niche linear-algebra/combinatorial structures.",
            "optimization": "Classical MILP, CP-SAT, and gradient methods solve large production instances; variational QAOA shows no broad NISQ advantage.",
            "processing_requirements": "Classical runs on commodity cloud GPUs; quantum requires cryogenic dilution refrigerators and classical pre/post-processing.",
            "accuracy_and_reliability": "Classical models provide reproducible execution; NISQ circuits suffer stochastic noise and decoherence.",
            "hardware_availability": "Classical hardware is ubiquitous; quantum processors have limited cloud queue access.",
            "scalability": "Classical scales horizontally across data centers; quantum scaling is constrained by physical qubit error rates.",
            "practical_applications": "Classical AI runs live enterprise pipelines today; quantum applications remain limited to research simulations.",
            "security_considerations": "Both require access control; long-term quantum advances necessitate post-quantum cryptography migration.",
            "practical_limitations": "Classical faces data bias/cost; quantum faces data-loading bottlenecks and short coherence windows.",
            "future_possibilities": "Fault-tolerant hybrid quantum-classical pipelines could assist specific optimization and molecular tasks.",
        },
        "quantum_concepts": {
            "qubits": "Quantum bits capable of existing in coherent linear combinations of |0> and |1> states.",
            "superposition": "Property allowing a quantum register to represent a coherent combination of basis states before measurement.",
            "entanglement": "Non-classical correlation across qubits enabling joint state transformations.",
            "quantum_gates": "Unitary reversible operations that manipulate qubit amplitudes and phases.",
            "quantum_algorithms": "Specialized procedures such as QAOA, VQE, and Grover/Shor variants exploiting interference.",
            "quantum_machine_learning": "Parameterized quantum circuits or kernel methods explored for specialized learning tasks.",
            "hybrid_quantum_classical_computing": "Variational workflows pairing classical optimizers with quantum state evaluation.",
            "qubit_instability": "High sensitivity of physical qubits to thermal fluctuations, crosstalk, and control-pulse drift.",
            "quantum_hardware_limitations": "Restricted qubit counts, sparse connectivity, and high error-correction overhead.",
            "noise_and_decoherence": "Environmental interference causing phase/bit flips and rapid loss of quantum state fidelity.",
            "quantum_error_correction": "Encoding logical qubits across many physical qubits (e.g., surface codes) with large overhead.",
            "nisq_systems": "Noisy Intermediate-Scale Quantum devices with 50-1000+ physical qubits lacking fault tolerance.",
        },
        "limitations": [
            "No demonstrated practical speedup over classical AI for routine business automation.",
            "Short T1/T2 coherence windows restrict circuit depth before decoherence corrupts results.",
            "Data-loading I/O bottlenecks erase asymptotic speedups on large classical datasets.",
            "Lack of fault-tolerant quantum error correction prevents reliable multi-step production execution.",
            "Limited qubit connectivity and compilation SWAP overhead degrade gate fidelity.",
        ],
        "risk_analysis": [
            {
                "risk_name": "NISQ result unreliability",
                "applies_to": "quantum_computing",
                "severity": "high",
                "description": "Gate errors and decoherence degrade output fidelity on current hardware.",
                "mitigation": "Use classical AI for production decisions and limit quantum to offline research pilots.",
            },
            {
                "risk_name": "Harvest-now decrypt-later cryptography risk",
                "applies_to": "both",
                "severity": "medium",
                "description": "Future fault-tolerant quantum computers threaten legacy public-key encryption.",
                "mitigation": "Adopt NIST-standardized post-quantum cryptography.",
            },
        ],
        "hybrid_computing_possibilities": [
            "Classical ML feature extraction paired with small variational quantum optimization research pilots.",
        ],
        "theoretical_vs_practical_distinction": (
            "Asymptotic theoretical speedups assume fault-tolerant logical qubits and zero-cost data loading, "
            "whereas present-day NISQ devices cannot outperform classical AI on these workloads."
        ),
        "why_classical_ai_remains_practical": (
            "Classical AI provides mature frameworks, high throughput, deterministic governance, and "
            "superior cost-efficiency across low-, medium-, and high-criticality tasks today."
        ),
        "can_replace_classical_ai_currently": False,
        "quantum_automatically_faster_claim_rejected": True,
        "no_fabricated_benchmarks_confirmed": True,
        "final_recommendation": (
            "Deploy classical AI with domain safety guardrails today; restrict quantum computing to "
            "targeted R&D and hybrid exploratory benchmarks."
        ),
    }


def test_quantum_prompt_covers_categories_dimensions_concepts_and_rigor() -> None:
    """Prompt encodes all 10 comparison dimensions, 9 quantum concepts, and scientific rigor."""
    prompt = get_quantum_prompt()
    formatted = prompt.format_messages(
        criticality_level="HIGH",
        task_category="High-Criticality Safety and Infrastructure Tasks",
        examples_summary="- Medical decision support\n- Critical infrastructure monitoring",
        focus_question="Compare feasibility and hardware readiness.",
    )

    system_text = formatted[0].content.lower()
    for concept in QUANTUM_CONCEPTS_REQUIRED:
        assert concept.lower() in system_text
    for dimension in COMPARISON_DIMENSIONS_REQUIRED:
        assert dimension.lower() in system_text
    assert "never claim that quantum computers can currently replace classical ai" in system_text
    assert "never claim that quantum computing is automatically faster" in system_text
    assert "never fabricate quantum performance benchmarks" in system_text
    assert "Medical decision support" in formatted[1].content


def test_schema_enforces_scientific_integrity_invariants() -> None:
    """QuantumComparisonAnalysis rejects violated integrity invariants and missing fields."""
    bad_replace = _valid_quantum_payload()
    bad_replace["can_replace_classical_ai_currently"] = True
    with pytest.raises(ValidationError):
        QuantumComparisonAnalysis.model_validate(bad_replace)

    bad_faster = _valid_quantum_payload()
    bad_faster["quantum_automatically_faster_claim_rejected"] = False
    with pytest.raises(ValidationError):
        QuantumComparisonAnalysis.model_validate(bad_faster)

    bad_bench = _valid_quantum_payload()
    bad_bench["no_fabricated_benchmarks_confirmed"] = False
    with pytest.raises(ValidationError):
        QuantumComparisonAnalysis.model_validate(bad_bench)

    missing_concepts = _valid_quantum_payload()
    del missing_concepts["quantum_concepts"]
    with pytest.raises(ValidationError):
        QuantumComparisonAnalysis.model_validate(missing_concepts)


@pytest.mark.parametrize(
    ("level", "category_title"),
    [
        (CriticalityLevel.LOW, "Low-Criticality Routine Automation Tasks"),
        (CriticalityLevel.MEDIUM, "Medium-Criticality Optimization and Risk Tasks"),
        (CriticalityLevel.HIGH, "High-Criticality Safety and Infrastructure Tasks"),
    ],
)
def test_chain_analyzes_each_criticality_category(
    level: CriticalityLevel,
    category_title: str,
) -> None:
    """QuantumComparisonChain executes LCEL structured output for LOW, MEDIUM, and HIGH tiers."""
    factory, executor = _make_executor()
    chain = QuantumComparisonChain(executor=executor)
    chat_model = factory.get_chat_model()

    payload = _valid_quantum_payload(
        criticality_level=level.value,
        task_category=category_title,
    )
    mock_generate = MagicMock(return_value=_make_genai_response(payload))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = chain.analyze(
            {
                "criticality_level": level.value,
                "task_category": category_title,
                "task_examples": list(QUANTUM_CATEGORY_EXAMPLES[level]),
            }
        )

    assert isinstance(result, QuantumComparisonAnalysis)
    assert result.criticality_level == level
    assert result.task_category == category_title
    assert result.quantum_automatically_faster_claim_rejected is True
    assert result.no_fabricated_benchmarks_confirmed is True
    assert result.quantum_concepts.noise_and_decoherence
    assert len(result.limitations) >= 3
    mock_generate.assert_called_once()


def test_chain_analyze_all_categories_returns_all_three_tiers() -> None:
    """analyze_all_categories evaluates LOW, MEDIUM, and HIGH criticality categories."""
    factory, executor = _make_executor()
    chain = QuantumComparisonChain(executor=executor)
    chat_model = factory.get_chat_model()

    responses = [
        _make_genai_response(
            _valid_quantum_payload(
                criticality_level=CriticalityLevel.LOW.value,
                task_category="Low-Criticality Routine Automation Tasks",
            )
        ),
        _make_genai_response(
            _valid_quantum_payload(
                criticality_level=CriticalityLevel.MEDIUM.value,
                task_category="Medium-Criticality Optimization and Risk Tasks",
            )
        ),
        _make_genai_response(
            _valid_quantum_payload(
                criticality_level=CriticalityLevel.HIGH.value,
                task_category="High-Criticality Safety and Infrastructure Tasks",
            )
        ),
    ]
    mock_generate = MagicMock(side_effect=responses)

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        suite = chain.analyze_all_categories()

    assert set(suite.keys()) == {
        CriticalityLevel.LOW,
        CriticalityLevel.MEDIUM,
        CriticalityLevel.HIGH,
    }
    assert suite[CriticalityLevel.LOW].criticality_level == CriticalityLevel.LOW
    assert suite[CriticalityLevel.MEDIUM].criticality_level == CriticalityLevel.MEDIUM
    assert suite[CriticalityLevel.HIGH].criticality_level == CriticalityLevel.HIGH
    assert mock_generate.call_count == 3


def test_chain_downgrades_overclaimed_production_ready_quantum_maturity() -> None:
    """Over-claimed PRODUCTION_READY quantum readiness and high-tier score are capped."""
    factory, executor = _make_executor()
    chain = QuantumComparisonChain(executor=executor)
    chat_model = factory.get_chat_model()

    overclaimed = _valid_quantum_payload(
        criticality_level=CriticalityLevel.HIGH.value,
        quantum_score=95,
        maturity_stage=QuantumMaturityStage.PRODUCTION_READY.value,
    )
    mock_generate = MagicMock(return_value=_make_genai_response(overclaimed))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = chain.analyze({"criticality_level": "high"})

    assert result.quantum_computing_feasibility.maturity_stage == QuantumMaturityStage.EXPERIMENTAL_NISQ
    assert result.quantum_computing_feasibility.score <= 45
    assert any("not automatically faster" in item.lower() for item in result.limitations)


def test_chain_handles_invalid_and_incomplete_llm_responses() -> None:
    """Non-JSON or incomplete structured responses raise appropriate LLM validation errors."""
    factory, executor = _make_executor()
    chain = QuantumComparisonChain(executor=executor)
    chat_model = factory.get_chat_model()

    mock_non_json = MagicMock(return_value=_make_genai_response_raw("Not valid JSON"))
    with patch.object(chat_model.client.models, "generate_content", mock_non_json):
        with pytest.raises(LLMInvalidResponseError):
            chain.analyze({"criticality_level": "low"})

    incomplete = _valid_quantum_payload(criticality_level="low")
    del incomplete["comparison_matrix"]
    mock_incomplete = MagicMock(return_value=_make_genai_response(incomplete))
    with patch.object(chat_model.client.models, "generate_content", mock_incomplete):
        with pytest.raises(StructuredOutputValidationError):
            chain.analyze({"criticality_level": "low"})


def test_quantum_model_input_uppercase_tier_custom_suite_and_schema_edge_cases() -> None:
    """QuantumComparisonChain handles QuantumTaskInput, uppercase tiers, custom suites, and blank checks."""
    from src.schemas.quantum import QuantumTaskInput

    factory, executor = _make_executor()
    chain = QuantumComparisonChain(executor=executor)
    chat_model = factory.get_chat_model()

    # 1. Uppercase criticality string + HIGH score cap under EXPERIMENTAL_NISQ
    high_over = _valid_quantum_payload(
        criticality_level="high",
        quantum_score=80,
        maturity_stage=QuantumMaturityStage.EXPERIMENTAL_NISQ.value,
    )
    with patch.object(
        chat_model.client.models,
        "generate_content",
        MagicMock(return_value=_make_genai_response(high_over)),
    ):
        res = chain.analyze({"criticality_level": "HIGH"})
    assert res.criticality_level == CriticalityLevel.HIGH
    assert res.quantum_computing_feasibility.score == 45
    assert res.can_replace_classical_ai_currently is False

    # 2. Custom inputs in analyze_all_categories + direct QuantumTaskInput
    custom_inputs = {
        CriticalityLevel.LOW: QuantumTaskInput(
            criticality_level=CriticalityLevel.LOW,
            task_category="Custom Low Tier",
            task_examples=["Text tagging"],
        ),
        CriticalityLevel.MEDIUM: QuantumTaskInput(
            criticality_level=CriticalityLevel.MEDIUM,
            task_category="Custom Medium Tier",
            task_examples=["Route optimization"],
        ),
        CriticalityLevel.HIGH: QuantumTaskInput(
            criticality_level=CriticalityLevel.HIGH,
            task_category="Custom High Tier",
            task_examples=["Clinical triage"],
        ),
    }
    responses = [
        _make_genai_response(_valid_quantum_payload(criticality_level="low", task_category="Custom Low Tier")),
        _make_genai_response(_valid_quantum_payload(criticality_level="medium", task_category="Custom Medium Tier")),
        _make_genai_response(_valid_quantum_payload(criticality_level="high", task_category="Custom High Tier")),
    ]
    with patch.object(
        chat_model.client.models,
        "generate_content",
        MagicMock(side_effect=responses),
    ):
        custom_suite = chain.analyze_all_categories(custom_inputs=custom_inputs)
    assert custom_suite[CriticalityLevel.MEDIUM].task_category == "Custom Medium Tier"

    # 3. Non-mapping input and blank list item validation
    with pytest.raises(TypeError):
        chain.analyze(42)  # type: ignore[arg-type]

    bad_blank = _valid_quantum_payload()
    bad_blank["key_comparison_points"][2] = "   "
    with pytest.raises(ValidationError):
        QuantumComparisonAnalysis.model_validate(bad_blank)
