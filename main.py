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
from src.utils.metrics import TaskStatus

_DEFAULT_ECOMMERCE_PAYLOAD = {
    "task_name": "E-commerce Order, Inventory, Payment & Refund Automation",
    "workflow_category": "refund_processing",
    "task_description": (
        "Evaluate risk-based AI automation across low-risk workflows (product recommendations, "
        "catalog tagging) and medium-risk workflows (order processing, inventory management, "
        "refund processing, fraud detection, payment verification) with human approval mechanisms."
    ),
    "estimated_transaction_value": 120.0,
    "proposed_price_change_pct": 15.0,
    "involves_financial_transaction": True,
}

_DEFAULT_MEDICAL_PAYLOAD = {
    "task_name": "Clinical Decision Support, Scheduling & Emergency Monitoring",
    "clinical_domain": "general_medicine",
    "task_description": (
        "Evaluate AI automation across administrative workflows (appointment scheduling, "
        "patient data management) and clinical decision-support workflows (medical report "
        "summarization, clinical decision support, prescription-related checks, emergency detection) "
        "with doctor-in-the-loop approval and strict patient privacy protection."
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

    try:
        logger = setup_logging(config.logging)
        config.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"Filesystem initialization error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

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
            suite = orchestrator.run_all_tasks(
                ecommerce_payload=_DEFAULT_ECOMMERCE_PAYLOAD,
                medical_payload=_DEFAULT_MEDICAL_PAYLOAD,
                report_prefix=args.prefix,
                continue_on_error=True,
            )
            if suite.status != TaskStatus.SUCCEEDED:
                logger.error(
                    "Suite completed with status=%s | failed_tasks=%s",
                    suite.status.value,
                    ", ".join(suite.errors.keys()) or "unknown",
                )
                return 1
    except KeyboardInterrupt:
        logger.warning("Execution interrupted by user.")
        return 130
    except (RiskAnalyzerError, ValidationError, ValueError, OSError) as exc:
        logger.error("Execution failed | error_type=%s | detail=%s", type(exc).__name__, exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected fatal error | error_type=%s", type(exc).__name__)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
