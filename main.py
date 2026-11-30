"""Application entry point for the AI and Quantum Automation Risk Analyzer."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from src.config import AppConfig, load_config
from src.orchestrator import RiskAnalysisOrchestrator
from src.security.secrets import register_secret_for_masking
from src.utils.error_handler import RiskAnalyzerError
from src.utils.logger import setup_logging

_DEFAULT_ECOMMERCE_PAYLOAD = {
    "task_name": "E-commerce Refund & Pricing Automation",
    "workflow_category": "refund_processing",
    "task_description": (
        "Evaluate AI automation for refund triage, customer support, inventory forecasting, "
        "dynamic pricing, and fraud screening under configurable transaction limits."
    ),
    "estimated_transaction_value": 120.0,
    "proposed_price_change_pct": 15.0,
    "involves_financial_transaction": True,
}

_DEFAULT_MEDICAL_PAYLOAD = {
    "task_name": "Clinical Documentation & Monitoring Decision Support",
    "clinical_domain": "general_medicine",
    "task_description": (
        "Evaluate AI decision-support automation for medical record summarization, "
        "medication interaction alerts, and patient monitoring with doctor-in-the-loop oversight."
    ),
    "involves_diagnosis_support": True,
    "involves_medication_workflow": True,
    "involves_emergency_or_critical_monitoring": True,
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for readiness checks or task execution."""
    parser = argparse.ArgumentParser(
        description="Prompt Automation Challenge – Intelligent AI and Quantum Risk Analyzer",
    )
    parser.add_argument(
        "--task",
        choices=("ecommerce", "medical", "quantum", "all"),
        default=None,
        help="Execute a specific task or 'all' tasks sequentially (requires GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--prefix",
        default="run",
        help="Filename prefix for generated JSON and Markdown reports.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Initialize configuration, logging, and orchestrator readiness or run tasks."""
    args = parse_args(argv)

    try:
        config: AppConfig = load_config()
    except (ValidationError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if config.gemini.is_api_key_configured and config.gemini.api_key is not None:
        register_secret_for_masking(config.gemini.api_key.get_secret_value())

    logger = setup_logging(config.logging)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting %s (env=%s)", config.app_name, config.environment)
    logger.info(
        "Gemini configuration loaded (model=%s, temperature=%.2f, max_retries=%d)",
        config.gemini.model,
        config.gemini.temperature,
        config.gemini.max_retries,
    )

    if config.gemini.is_api_key_configured:
        logger.info("Gemini API key detected.")
    else:
        logger.warning(
            "GEMINI_API_KEY is not configured yet. Set it in .env before invoking LLM tasks."
        )

    try:
        orchestrator = RiskAnalysisOrchestrator(config=config)
        registered_tasks = orchestrator.list_registered_tasks()
        logger.info(
            "Application initialized successfully. Task slots registered: %s",
            ", ".join(registered_tasks),
        )

        if args.task is None:
            return 0

        if args.task == "ecommerce":
            orchestrator.run_ecommerce_task(_DEFAULT_ECOMMERCE_PAYLOAD, report_prefix=args.prefix)
        elif args.task == "medical":
            orchestrator.run_medical_task(_DEFAULT_MEDICAL_PAYLOAD, report_prefix=args.prefix)
        elif args.task == "quantum":
            orchestrator.run_quantum_task(run_all_categories=True, report_prefix=args.prefix)
        elif args.task == "all":
            orchestrator.run_all_tasks(
                ecommerce_payload=_DEFAULT_ECOMMERCE_PAYLOAD,
                medical_payload=_DEFAULT_MEDICAL_PAYLOAD,
                report_prefix=args.prefix,
            )
    except (RiskAnalyzerError, ValidationError, ValueError) as exc:
        logger.error("Execution failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
