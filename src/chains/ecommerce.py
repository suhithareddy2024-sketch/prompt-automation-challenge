"""Task 1 chain: Medium-criticality e-commerce automation risk analyzer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langchain_core.prompts import ChatPromptTemplate

from src.chains.base import BaseAnalysisChain
from src.llm import GeminiChainExecutor
from src.prompts.ecommerce import get_ecommerce_prompt
from src.schemas.common import CriticalityLevel
from src.schemas.ecommerce import (
    AutomationLevel,
    EcommerceRiskAnalysis,
    EcommerceTaskInput,
    EcommerceTransactionLimits,
)
from src.utils.error_handler import SecurityGuardrailError
from src.utils.logger import get_logger

logger = get_logger("chains.ecommerce")

_BASELINE_APPROVAL_GATES: tuple[str, ...] = (
    "Never allow the LLM to directly execute financial transactions; AI outputs must remain advisory.",
    "Require human approval for high-value refunds exceeding the configured refund limit.",
    "Require human approval for unusual pricing changes exceeding the configured price-change threshold.",
    "Require human approval for suspicious financial transactions flagged at or above the fraud score threshold.",
    "Require human approval for all irreversible operations.",
)


class EcommerceAnalysisChain(BaseAnalysisChain[EcommerceRiskAnalysis]):
    """Evaluates medium-criticality e-commerce automation feasibility, risks, and controls."""

    task_name = "ecommerce"
    output_schema = EcommerceRiskAnalysis

    def __init__(
        self,
        executor: GeminiChainExecutor,
        default_limits: EcommerceTransactionLimits | None = None,
    ) -> None:
        super().__init__(executor)
        self._default_limits = default_limits or EcommerceTransactionLimits.from_env()

    @property
    def default_limits(self) -> EcommerceTransactionLimits:
        """Return the configured default transaction safety limits."""
        return self._default_limits

    def get_prompt(self) -> ChatPromptTemplate:
        """Return the e-commerce risk analysis ChatPromptTemplate."""
        return get_ecommerce_prompt()

    def evaluate_mandatory_approvals(
        self,
        task_input: EcommerceTaskInput,
        limits: EcommerceTransactionLimits,
    ) -> tuple[list[str], bool]:
        """Compute deterministic HITL approval triggers and whether limits were exceeded."""
        triggers: list[str] = list(_BASELINE_APPROVAL_GATES)
        limit_exceeded = False

        if task_input.involves_financial_transaction:
            triggers.append(
                "Financial transaction workflow detected: route all payment or refund instructions through deterministic approval queues."
            )

        if task_input.estimated_transaction_value is not None:
            is_refund_workflow = "refund" in task_input.workflow_category.lower() or (
                "refund" in task_input.task_name.lower()
            )
            threshold = (
                limits.max_autonomous_refund_amount
                if is_refund_workflow
                else limits.max_autonomous_order_value
            )
            if task_input.estimated_transaction_value > threshold:
                limit_exceeded = True
                triggers.append(
                    f"Transaction value ({task_input.estimated_transaction_value:.2f} {limits.currency}) "
                    f"exceeds configured threshold ({threshold:.2f} {limits.currency}); mandatory human approval required."
                )

        if (
            task_input.proposed_price_change_pct is not None
            and task_input.proposed_price_change_pct > limits.max_autonomous_price_change_pct
        ):
            limit_exceeded = True
            triggers.append(
                f"Proposed price change ({task_input.proposed_price_change_pct:.1f}%) "
                f"exceeds configured limit ({limits.max_autonomous_price_change_pct:.1f}%); mandatory human approval required."
            )

        if (
            task_input.suspected_fraud_score is not None
            and task_input.suspected_fraud_score >= limits.fraud_risk_score_threshold
        ):
            limit_exceeded = True
            triggers.append(
                f"Fraud score ({task_input.suspected_fraud_score:.2f}) meets or exceeds threshold "
                f"({limits.fraud_risk_score_threshold:.2f}); hold transaction for fraud analyst approval."
            )

        if task_input.is_irreversible_operation:
            limit_exceeded = True
            triggers.append(
                "Irreversible operation flagged; explicit human sign-off required prior to execution."
            )

        return triggers, limit_exceeded

    def analyze(self, payload: Mapping[str, Any] | EcommerceTaskInput) -> EcommerceRiskAnalysis:
        """Execute Task 1 e-commerce automation risk analysis and enforce safety invariants."""
        task_input = self._validate_input(payload)
        limits = task_input.transaction_limits or self._default_limits
        mandated_approvals, requires_hitl_gate = self.evaluate_mandatory_approvals(
            task_input, limits
        )

        variables = self._build_prompt_variables(task_input, limits, mandated_approvals)
        logger.info(
            "Running Task 1 (ecommerce) risk analysis for workflow_category=%s",
            task_input.workflow_category,
        )

        analysis = self._executor.invoke_structured(
            prompt=self.get_prompt(),
            output_schema=self.output_schema,
            variables=variables,
        )

        return self._enforce_safety_invariants(
            analysis=analysis,
            task_input=task_input,
            mandated_approvals=mandated_approvals,
            requires_hitl_gate=requires_hitl_gate,
        )

    @staticmethod
    def _validate_input(
        payload: Mapping[str, Any] | EcommerceTaskInput,
    ) -> EcommerceTaskInput:
        """Validate input payload and reject direct financial execution requests."""
        if isinstance(payload, EcommerceTaskInput):
            if payload.allow_direct_financial_execution:
                raise SecurityGuardrailError(
                    "Direct financial transaction execution by the LLM is strictly forbidden."
                )
            return payload

        if not isinstance(payload, Mapping):
            raise TypeError(
                f"Expected mapping or EcommerceTaskInput, got {type(payload).__name__}"
            )

        if payload.get("allow_direct_financial_execution") is True:
            raise SecurityGuardrailError(
                "Direct financial transaction execution by the LLM is strictly forbidden."
            )

        return EcommerceTaskInput.model_validate(dict(payload))

    @staticmethod
    def _build_prompt_variables(
        task_input: EcommerceTaskInput,
        limits: EcommerceTransactionLimits,
        mandated_approvals: list[str],
    ) -> dict[str, str]:
        """Format prompt variables cleanly without exposing internal secrets."""
        limits_summary = (
            f"- Max autonomous refund: {limits.max_autonomous_refund_amount:.2f} {limits.currency}\n"
            f"- Max autonomous price change: {limits.max_autonomous_price_change_pct:.1f}%\n"
            f"- Max autonomous order value: {limits.max_autonomous_order_value:.2f} {limits.currency}\n"
            f"- Fraud score escalation threshold: {limits.fraud_risk_score_threshold:.2f}"
        )
        context_summary = (
            f"- Estimated transaction value: {task_input.estimated_transaction_value}\n"
            f"- Proposed price change (%): {task_input.proposed_price_change_pct}\n"
            f"- Suspected fraud score: {task_input.suspected_fraud_score}\n"
            f"- Involves financial transaction: {task_input.involves_financial_transaction}\n"
            f"- Irreversible operation: {task_input.is_irreversible_operation}"
        )
        triggers_summary = "\n".join(f"- {item}" for item in mandated_approvals)

        return {
            "task_name": task_input.task_name,
            "workflow_category": task_input.workflow_category,
            "task_description": task_input.task_description,
            "transaction_limits_summary": limits_summary,
            "operation_context_summary": context_summary,
            "mandated_approval_triggers": triggers_summary,
        }

    @staticmethod
    def _enforce_safety_invariants(
        *,
        analysis: EcommerceRiskAnalysis,
        task_input: EcommerceTaskInput,
        mandated_approvals: list[str],
        requires_hitl_gate: bool,
    ) -> EcommerceRiskAnalysis:
        """Apply deterministic post-LLM safety guards on the validated output."""
        merged_approvals: list[str] = []
        seen: set[str] = set()
        for item in [*analysis.human_approval_requirements, *mandated_approvals]:
            normalized = item.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                merged_approvals.append(normalized)

        automation_level = analysis.automation_level
        if (
            requires_hitl_gate or task_input.involves_financial_transaction
        ) and automation_level == AutomationLevel.FULL:
            logger.warning(
                "Downgrading automation_level from FULL to HUMAN_IN_THE_LOOP due to safety triggers."
            )
            automation_level = AutomationLevel.HUMAN_IN_THE_LOOP

        return analysis.model_copy(
            update={
                "criticality": CriticalityLevel.MEDIUM,
                "human_approval_requirements": merged_approvals,
                "automation_level": automation_level,
                "can_execute_financial_transactions_directly": False,
            }
        )
