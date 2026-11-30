"""Pydantic schemas for Task 1: Medium-criticality e-commerce automation analysis."""

from __future__ import annotations

import os
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas.common import CriticalityLevel


class AutomationLevel(str, Enum):
    """Recommended automation autonomy level for an e-commerce workflow."""

    FULL = "full"
    PARTIAL = "partial"
    HUMAN_IN_THE_LOOP = "human_in_the_loop"
    MANUAL_ONLY = "manual_only"


class RiskSeverity(str, Enum):
    """Severity classification for identified e-commerce automation risks."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EcommerceRiskCategory(str, Enum):
    """Core risk domains evaluated for medium-criticality e-commerce automation."""

    FINANCIAL_LOSS = "financial_loss"
    INCORRECT_REFUND = "incorrect_refund"
    PRICING_ERROR = "pricing_error"
    DATA_PRIVACY_VIOLATION = "data_privacy_violation"
    FRAUDULENT_TRANSACTION = "fraudulent_transaction"
    INCORRECT_INVENTORY_UPDATE = "incorrect_inventory_update"
    CUSTOMER_DISSATISFACTION = "customer_dissatisfaction"
    PROMPT_INJECTION_ATTACK = "prompt_injection_attack"


class EcommerceTransactionLimits(BaseModel):
    """Configurable transaction thresholds enforcing human-in-the-loop safety gates."""

    model_config = ConfigDict(frozen=True)

    max_autonomous_refund_amount: float = Field(
        default=50.0,
        ge=0.0,
        description="Maximum refund amount eligible for recommendation without mandatory escalation.",
    )
    max_autonomous_price_change_pct: float = Field(
        default=10.0,
        ge=0.0,
        le=100.0,
        description="Maximum percentage price adjustment allowed before requiring human approval.",
    )
    max_autonomous_order_value: float = Field(
        default=250.0,
        ge=0.0,
        description="Maximum order value threshold before human review is triggered.",
    )
    fraud_risk_score_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Fraud score at or above which suspicious transactions require human review.",
    )
    currency: str = Field(
        default="USD",
        min_length=3,
        max_length=3,
        description="ISO 4217 currency code for transaction limits.",
    )

    @field_validator("currency", mode="before")
    @classmethod
    def _normalize_currency(cls, value: str) -> str:
        return value.strip().upper() if isinstance(value, str) else value

    @classmethod
    def from_env(cls) -> EcommerceTransactionLimits:
        """Load configurable transaction limits from environment variables with safe defaults."""
        return cls(
            max_autonomous_refund_amount=float(
                os.getenv("ECOMMERCE_MAX_AUTONOMOUS_REFUND", "50.0")
            ),
            max_autonomous_price_change_pct=float(
                os.getenv("ECOMMERCE_MAX_AUTONOMOUS_PRICE_CHANGE_PCT", "10.0")
            ),
            max_autonomous_order_value=float(
                os.getenv("ECOMMERCE_MAX_AUTONOMOUS_ORDER_VALUE", "250.0")
            ),
            fraud_risk_score_threshold=float(
                os.getenv("ECOMMERCE_FRAUD_RISK_THRESHOLD", "0.70")
            ),
            currency=os.getenv("ECOMMERCE_CURRENCY", "USD"),
        )


class EcommerceTaskInput(BaseModel):
    """Validated input payload describing an e-commerce workflow to evaluate."""

    model_config = ConfigDict(extra="forbid")

    task_name: str = Field(..., min_length=3, max_length=200)
    task_description: str = Field(..., min_length=10, max_length=4000)
    workflow_category: str = Field(
        default="general_ecommerce",
        min_length=2,
        max_length=100,
    )
    estimated_transaction_value: float | None = Field(default=None, ge=0.0)
    proposed_price_change_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    suspected_fraud_score: float | None = Field(default=None, ge=0.0, le=1.0)
    involves_financial_transaction: bool = False
    is_irreversible_operation: bool = False
    allow_direct_financial_execution: bool = Field(
        default=False,
        description="Safety invariant: must always remain False.",
    )
    transaction_limits: EcommerceTransactionLimits | None = None

    @field_validator("allow_direct_financial_execution")
    @classmethod
    def _forbid_direct_financial_execution(cls, value: bool) -> bool:
        if value:
            raise ValueError(
                "Safety violation: the LLM is never permitted to directly execute financial transactions."
            )
        return value


class EcommerceRiskItem(BaseModel):
    """Structured evaluation of an individual e-commerce automation risk."""

    risk_name: str = Field(..., min_length=3)
    category: EcommerceRiskCategory
    severity: RiskSeverity
    impact_description: str = Field(..., min_length=10)
    mitigation_strategy: str = Field(..., min_length=10)


class EcommerceRiskAnalysis(BaseModel):
    """Structured Pydantic output schema for Task 1 e-commerce risk evaluation."""

    task_name: str = Field(..., min_length=1)
    criticality: CriticalityLevel = Field(default=CriticalityLevel.MEDIUM)
    feasibility_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Automation feasibility score from 0 (infeasible) to 100 (highly feasible).",
    )
    automation_level: AutomationLevel
    advantages: list[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Exactly five concrete advantages of AI automation for this task.",
    )
    disadvantages: list[str] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="Exactly five concrete disadvantages of AI automation for this task.",
    )
    real_world_applications: list[str] = Field(
        ...,
        min_length=1,
        description="Relevant real-world e-commerce AI automation applications.",
    )
    identified_risks: list[EcommerceRiskItem] = Field(
        ...,
        min_length=1,
        description="Identified operational, financial, privacy, and security risks.",
    )
    risk_severity: RiskSeverity = Field(
        ...,
        description="Aggregate risk severity classification for automating this task.",
    )
    mitigation_strategies: list[str] = Field(
        ...,
        min_length=1,
        description="Actionable technical and governance mitigation strategies.",
    )
    human_approval_requirements: list[str] = Field(
        ...,
        min_length=1,
        description="Mandatory human-in-the-loop approval gates and transaction limit triggers.",
    )
    can_execute_financial_transactions_directly: Literal[False] = Field(
        default=False,
        description="Invariant enforcing that the LLM never directly executes financial transactions.",
    )
    final_recommendation: str = Field(
        ...,
        min_length=10,
        description="Final executive recommendation on whether and how to automate the task.",
    )
