"""Automated tests for Task 1: Medium-criticality e-commerce automation analyzer."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types
from pydantic import SecretStr, ValidationError

from src.chains.ecommerce import EcommerceAnalysisChain
from src.config import GeminiConfig
from src.llm import GeminiChainExecutor, GeminiClientFactory
from src.prompts.ecommerce import (
    ECOMMERCE_AUTOMATION_EXAMPLES,
    ECOMMERCE_RISK_DIMENSIONS,
    get_ecommerce_prompt,
)
from src.schemas.common import CriticalityLevel
from src.schemas.ecommerce import (
    AutomationLevel,
    EcommerceRiskAnalysis,
    EcommerceTaskInput,
    EcommerceTransactionLimits,
    RiskSeverity,
)
from src.utils.error_handler import (
    SecurityGuardrailError,
    StructuredOutputValidationError,
)


def _make_executor() -> tuple[GeminiClientFactory, GeminiChainExecutor]:
    config = GeminiConfig(
        api_key=SecretStr("AIzaFakeEcommerceTestKey123456"),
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


def _make_genai_response(payload: dict[str, Any]) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=json.dumps(payload))],
                )
            )
        ]
    )


def _valid_llm_payload(
    *,
    task_name: str = "Automated Refund Triage",
    automation_level: str = "human_in_the_loop",
    advantages_count: int = 5,
) -> dict[str, Any]:
    return {
        "task_name": task_name,
        "criticality": "medium",
        "feasibility_score": 78,
        "automation_level": automation_level,
        "advantages": [f"Advantage {i}" for i in range(1, advantages_count + 1)],
        "disadvantages": [f"Disadvantage {i}" for i in range(1, 6)],
        "real_world_applications": [
            "Product categorization",
            "Inventory forecasting",
            "Customer support",
            "Product recommendations",
            "Order processing",
            "Refund processing",
            "Dynamic pricing",
            "Fraud detection",
        ],
        "identified_risks": [
            {
                "risk_name": "Unauthorized high-value refund",
                "category": "incorrect_refund",
                "severity": "high",
                "impact_description": "Excessive refund issued without supervisor review.",
                "mitigation_strategy": "Enforce deterministic refund caps and HITL approval.",
            },
            {
                "risk_name": "Prompt injection via customer ticket",
                "category": "prompt_injection_attack",
                "severity": "high",
                "impact_description": "Attacker embeds override text in refund reason.",
                "mitigation_strategy": "Sanitize inputs and restrict LLM to advisory output.",
            },
        ],
        "risk_severity": RiskSeverity.MEDIUM.value,
        "mitigation_strategies": [
            "Enforce configurable refund and pricing thresholds in backend services.",
            "Keep LLM outputs advisory with zero direct payment execution permissions.",
        ],
        "human_approval_requirements": [
            "Escalate high-value refunds to finance operations.",
        ],
        "can_execute_financial_transactions_directly": False,
        "final_recommendation": (
            "Adopt partial human-in-the-loop automation with strict transaction limits."
        ),
    }


def test_ecommerce_prompt_covers_examples_risks_and_safety_rules() -> None:
    """Prompt template encodes required domain examples, risk vectors, and safety rules."""
    prompt = get_ecommerce_prompt()
    formatted = prompt.format_messages(
        task_name="Dynamic Pricing Engine",
        workflow_category="dynamic_pricing",
        task_description="Adjust catalog prices based on demand elasticity.",
        transaction_limits_summary="Max price change: 10%",
        operation_context_summary="Proposed change: 5%",
        mandated_approval_triggers="- Require approval for unusual pricing changes.",
    )

    system_text = formatted[0].content.lower()
    for example in ECOMMERCE_AUTOMATION_EXAMPLES:
        assert example.lower() in system_text
    for risk in ECOMMERCE_RISK_DIMENSIONS:
        assert risk.lower() in system_text
    assert "never allow the llm to directly execute financial transactions" in system_text
    assert "Dynamic Pricing Engine" in formatted[1].content


def test_transaction_limits_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """EcommerceTransactionLimits loads configurable limits from environment variables."""
    monkeypatch.setenv("ECOMMERCE_MAX_AUTONOMOUS_REFUND", "125.5")
    monkeypatch.setenv("ECOMMERCE_MAX_AUTONOMOUS_PRICE_CHANGE_PCT", "7.5")
    monkeypatch.setenv("ECOMMERCE_MAX_AUTONOMOUS_ORDER_VALUE", "500")
    monkeypatch.setenv("ECOMMERCE_FRAUD_RISK_THRESHOLD", "0.85")
    monkeypatch.setenv("ECOMMERCE_CURRENCY", "eur")

    limits = EcommerceTransactionLimits.from_env()
    assert limits.max_autonomous_refund_amount == 125.5
    assert limits.max_autonomous_price_change_pct == 7.5
    assert limits.max_autonomous_order_value == 500.0
    assert limits.fraud_risk_score_threshold == 0.85
    assert limits.currency == "EUR"


def test_schema_forbids_direct_financial_execution() -> None:
    """Both input and output schemas reject direct financial execution permissions."""
    with pytest.raises(ValidationError):
        EcommerceTaskInput(
            task_name="Direct Payouts",
            task_description="Allow AI to execute wire transfers autonomously.",
            allow_direct_financial_execution=True,
        )

    bad_payload = _valid_llm_payload()
    bad_payload["can_execute_financial_transactions_directly"] = True
    with pytest.raises(ValidationError):
        EcommerceRiskAnalysis.model_validate(bad_payload)


def test_chain_rejects_direct_financial_execution_before_llm_call() -> None:
    """Chain blocks direct financial execution requests before invoking Gemini."""
    factory, executor = _make_executor()
    chain = EcommerceAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()
    mock_generate = MagicMock()

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(SecurityGuardrailError):
            chain.analyze(
                {
                    "task_name": "Autonomous Refund Payout",
                    "task_description": "Issue Stripe refunds without review.",
                    "allow_direct_financial_execution": True,
                }
            )

    mock_generate.assert_not_called()


def test_chain_analyze_valid_medium_criticality_workflow() -> None:
    """EcommerceAnalysisChain executes LCEL pipeline and returns validated output."""
    factory, executor = _make_executor()
    chain = EcommerceAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()

    payload = _valid_llm_payload(task_name="Product Categorization & Tagging")
    mock_generate = MagicMock(return_value=_make_genai_response(payload))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = chain.analyze(
            {
                "task_name": "Product Categorization & Tagging",
                "workflow_category": "product_categorization",
                "task_description": "Classify incoming catalog SKUs into store taxonomy.",
            }
        )

    assert isinstance(result, EcommerceRiskAnalysis)
    assert result.criticality == CriticalityLevel.MEDIUM
    assert len(result.advantages) == 5
    assert len(result.disadvantages) == 5
    assert result.can_execute_financial_transactions_directly is False
    assert any("financial transactions" in req.lower() for req in result.human_approval_requirements)
    mock_generate.assert_called_once()


@pytest.mark.parametrize(
    ("task_overrides", "expected_trigger_substring"),
    [
        (
            {
                "task_name": "High-Value Refund Processing",
                "workflow_category": "refund_processing",
                "estimated_transaction_value": 250.0,
                "involves_financial_transaction": True,
            },
            "exceeds configured threshold",
        ),
        (
            {
                "task_name": "Dynamic Pricing Spike",
                "workflow_category": "dynamic_pricing",
                "proposed_price_change_pct": 25.0,
            },
            "exceeds configured limit",
        ),
        (
            {
                "task_name": "Suspicious Order Review",
                "workflow_category": "fraud_detection",
                "suspected_fraud_score": 0.88,
                "involves_financial_transaction": True,
            },
            "fraud analyst approval",
        ),
        (
            {
                "task_name": "Bulk Catalog Deletion",
                "workflow_category": "order_processing",
                "is_irreversible_operation": True,
            },
            "irreversible operation",
        ),
    ],
)
def test_chain_enforces_hitl_downgrade_and_approval_gates(
    task_overrides: dict[str, Any],
    expected_trigger_substring: str,
) -> None:
    """High-risk triggers downgrade FULL automation to HUMAN_IN_THE_LOOP and enforce approvals."""
    factory, executor = _make_executor()
    limits = EcommerceTransactionLimits(
        max_autonomous_refund_amount=50.0,
        max_autonomous_price_change_pct=10.0,
        max_autonomous_order_value=250.0,
        fraud_risk_score_threshold=0.70,
    )
    chain = EcommerceAnalysisChain(executor=executor, default_limits=limits)
    chat_model = factory.get_chat_model()

    # Simulate an over-permissive LLM suggesting FULL automation.
    llm_payload = _valid_llm_payload(
        task_name=task_overrides["task_name"],
        automation_level=AutomationLevel.FULL.value,
    )
    mock_generate = MagicMock(return_value=_make_genai_response(llm_payload))

    request_payload = {
        "task_description": "Evaluate whether this e-commerce operation can be automated.",
        **task_overrides,
    }

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        result = chain.analyze(request_payload)

    assert result.automation_level == AutomationLevel.HUMAN_IN_THE_LOOP
    assert result.can_execute_financial_transactions_directly is False
    assert any(
        expected_trigger_substring in req.lower()
        for req in result.human_approval_requirements
    )


def test_chain_rejects_invalid_structured_llm_output() -> None:
    """Structured output failing schema constraints (e.g., <5 advantages) raises validation error."""
    factory, executor = _make_executor()
    chain = EcommerceAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()

    invalid_payload = _valid_llm_payload(advantages_count=3)
    mock_generate = MagicMock(return_value=_make_genai_response(invalid_payload))

    with patch.object(chat_model.client.models, "generate_content", mock_generate):
        with pytest.raises(StructuredOutputValidationError):
            chain.analyze(
                {
                    "task_name": "Customer Support Triage",
                    "workflow_category": "customer_support",
                    "task_description": "Route and draft replies for customer tickets.",
                }
            )


def test_build_chain_returns_lcel_sequence() -> None:
    """build_chain returns a composed LangChain LCEL RunnableSequence."""
    _, executor = _make_executor()
    chain = EcommerceAnalysisChain(executor=executor)
    runnable = chain.build_chain()

    assert runnable is not None
    assert runnable.first == get_ecommerce_prompt()


def test_ecommerce_distinguishes_low_vs_medium_risk_tiers_and_negative_price_drops() -> None:
    """Low-risk recommendations vs. medium-risk payment/price-drop gates are classified accurately."""
    factory, executor = _make_executor()
    chain = EcommerceAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()

    # 1. Low-risk reversible recommendation workflow
    low_payload = _valid_llm_payload(
        task_name="Catalog Product Recommendations",
        automation_level=AutomationLevel.PARTIAL.value,
    )
    with patch.object(
        chat_model.client.models,
        "generate_content",
        MagicMock(return_value=_make_genai_response(low_payload)),
    ):
        low_res = chain.analyze(
            {
                "task_name": "Catalog Product Recommendations",
                "workflow_category": "product_recommendations",
                "task_description": "Recommend related catalog items based on browsing context.",
            }
        )
    assert low_res.operation_risk_tier == "low"
    assert low_res.low_risk_operations_guidance
    assert low_res.risk_based_automation_recommendations

    # 2. Steep negative price drop + payment verification -> medium tier + HITL downgrade
    med_payload = _valid_llm_payload(
        task_name="Steep Markdown & Payment Verification",
        automation_level=AutomationLevel.FULL.value,
    )
    with patch.object(
        chat_model.client.models,
        "generate_content",
        MagicMock(return_value=_make_genai_response(med_payload)),
    ):
        med_res = chain.analyze(
            {
                "task_name": "Steep Markdown & Payment Verification",
                "workflow_category": "payment_verification",
                "task_description": "Verify card AVS/3DS signals and apply -35% clearance pricing.",
                "proposed_price_change_pct": -35.0,
                "involves_financial_transaction": True,
            }
        )
    assert med_res.operation_risk_tier == "medium"
    assert med_res.automation_level == AutomationLevel.HUMAN_IN_THE_LOOP
    assert any("avs/cvv/3ds" in req.lower() for req in med_res.human_approval_requirements)


def test_ecommerce_model_input_inventory_gate_and_invalid_type_handling() -> None:
    """Direct EcommerceTaskInput, inventory gates, invalid types, and blank schema items behave properly."""
    factory, executor = _make_executor()
    chain = EcommerceAnalysisChain(executor=executor)
    chat_model = factory.get_chat_model()

    task_model = EcommerceTaskInput(
        task_name="Warehouse Inventory Sync",
        workflow_category="inventory_management",
        task_description="Reconcile warehouse stock reservations across regional fulfillment centers.",
        transaction_limits=EcommerceTransactionLimits(max_autonomous_order_value=100.0),
    )
    payload = _valid_llm_payload(
        task_name=task_model.task_name,
        automation_level=AutomationLevel.PARTIAL.value,
    )
    with patch.object(
        chat_model.client.models,
        "generate_content",
        MagicMock(return_value=_make_genai_response(payload)),
    ):
        result = chain.analyze(task_model)

    assert result.automation_level == AutomationLevel.PARTIAL
    assert any("inventory management gate" in r.lower() for r in result.human_approval_requirements)

    with pytest.raises(TypeError):
        chain.analyze(["not", "a", "mapping"])  # type: ignore[arg-type]

    bad_blank = _valid_llm_payload()
    bad_blank["real_world_applications"] = ["   "]
    with pytest.raises(ValidationError):
        EcommerceRiskAnalysis.model_validate(bad_blank)

    bad_score = _valid_llm_payload()
    bad_score["feasibility_score"] = 105
    with pytest.raises(ValidationError):
        EcommerceRiskAnalysis.model_validate(bad_score)
