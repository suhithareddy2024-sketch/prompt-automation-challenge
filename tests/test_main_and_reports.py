"""Tests for main.py CLI and 9-section Markdown/JSON report formatting."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import main as app_main
from src.reports.report_generator import ReportGenerator
from src.utils.error_handler import ConfigurationError

_REQUIRED_MARKDOWN_HEADINGS = (
    "## Executive Summary",
    "## Feasibility Analysis",
    "## Advantages",
    "## Disadvantages",
    "## Risk Assessment",
    "## Mitigation Strategies",
    "## Human Approval Requirements",
    "## Technical Recommendations",
    "## Final Conclusion",
)


def test_main_readiness_check_succeeds(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Running main([]) initializes cleanly and returns exit code 0."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    assert app_main.main([]) == 0


def test_main_returns_nonzero_on_invalid_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid configuration returns exit code 1 cleanly."""
    monkeypatch.setenv("GEMINI_TEMPERATURE", "99.9")
    assert app_main.main([]) == 1


def test_main_task_execution_fails_cleanly_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Executing --task ecommerce without GEMINI_API_KEY fails cleanly with exit code 1."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    assert app_main.main(["--task", "ecommerce"]) == 1


def test_main_dispatches_all_tasks_with_mocked_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--task flags dispatch to the corresponding RiskAnalysisOrchestrator methods."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaMockCliTestKey1234567890")

    mock_orch = MagicMock()
    mock_orch.list_registered_tasks.return_value = ["ecommerce", "medical", "quantum"]
    mock_orch.run_all_tasks.return_value.status = app_main.TaskStatus.SUCCEEDED

    with patch.object(app_main, "RiskAnalysisOrchestrator", return_value=mock_orch):
        assert app_main.main(["--task", "ecommerce", "--prefix", "demo"]) == 0
        assert app_main.main(["--task", "medical", "--prefix", "demo"]) == 0
        assert app_main.main(["--task", "quantum", "--prefix", "demo"]) == 0
        assert app_main.main(["--task", "all", "--prefix", "demo"]) == 0

    mock_orch.run_ecommerce_task.assert_called_once()
    mock_orch.run_medical_task.assert_called_once()
    mock_orch.run_quantum_task.assert_called_once_with(
        run_all_categories=True,
        report_prefix="demo",
    )
    mock_orch.run_all_tasks.assert_called_once()


def test_main_handles_configuration_error_from_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ConfigurationError raised by orchestrator returns exit code 1."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    with patch.object(
        app_main,
        "RiskAnalysisOrchestrator",
        side_effect=ConfigurationError("bad config"),
    ):
        assert app_main.main([]) == 1


def test_main_exits_gracefully_on_partial_failure_oserror_and_unexpected_exception(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """CLI exits with code 1 cleanly on partial suite failure, OSError, and unexpected errors."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaMockCliTestKey1234567890")

    # 1. Partial failure returns exit code 1.
    mock_orch = MagicMock()
    mock_orch.list_registered_tasks.return_value = ["ecommerce", "medical", "quantum"]
    mock_orch.run_all_tasks.return_value.status = app_main.TaskStatus.PARTIAL_FAILURE
    mock_orch.run_all_tasks.return_value.errors = {"medical": "LLMTimeoutError: timed out"}
    with patch.object(app_main, "RiskAnalysisOrchestrator", return_value=mock_orch):
        assert app_main.main(["--task", "all"]) == 1

    # 2. Unexpected exception exits gracefully with code 1.
    with patch.object(
        app_main,
        "RiskAnalysisOrchestrator",
        side_effect=RuntimeError("unexpected failure"),
    ):
        assert app_main.main([]) == 1

    # 3. Unwritable output_dir (file instead of directory) exits gracefully with code 1.
    occupied = tmp_path / "occupied_file"
    occupied.write_text("not a dir", encoding="utf-8")
    monkeypatch.setenv("OUTPUT_DIR", str(occupied))
    assert app_main.main([]) == 1


def test_report_generator_renders_all_nine_sections_for_each_task(tmp_path: Path) -> None:
    """Generated Markdown reports for Tasks 1, 2, and 3 contain all 9 required sections."""
    generator = ReportGenerator(tmp_path)

    ecommerce_analysis = {
        "task_name": "Refund Processing",
        "criticality": "medium",
        "feasibility_score": 82,
        "automation_level": "human_in_the_loop",
        "advantages": [f"Adv {i}" for i in range(5)],
        "disadvantages": [f"Dis {i}" for i in range(5)],
        "real_world_applications": ["Refund processing", "Fraud detection"],
        "identified_risks": [{"risk_name": "Over-refund", "severity": "medium"}],
        "risk_severity": "medium",
        "mitigation_strategies": ["Refund limits"],
        "human_approval_requirements": ["Approve high-value refunds"],
        "can_execute_financial_transactions_directly": False,
        "final_recommendation": "Use advisory AI with human approval.",
    }
    medical_analysis = {
        "task_name": "Clinical Documentation",
        "criticality": "high",
        "feasibility_score": 70,
        "operating_mode": "decision_support_only",
        "advantages": [f"MedAdv {i}" for i in range(5)],
        "disadvantages": [f"MedDis {i}" for i in range(5)],
        "medical_use_cases": ["Clinical documentation"],
        "identified_risks": [{"risk_name": "Hallucination", "severity": "high"}],
        "risk_severity": "high",
        "mitigation_strategies": ["Clinician review"],
        "doctor_approval_requirements": ["Physician sign-off"],
        "emergency_escalation_requirements": ["Immediate bedside escalation"],
        "uncertainty_warning": "Not a confirmed diagnosis.",
        "is_confirmed_medical_diagnosis": False,
        "can_autonomously_prescribe_or_administer": False,
        "audit_logging_enabled": True,
        "final_recommendation": "Doctor-in-the-loop decision support only.",
    }
    quantum_analysis = {
        "low": {
            "criticality_level": "low",
            "task_category": "Low Criticality",
            "classical_ai_feasibility": {"score": 92, "rationale": "Mature classical ML."},
            "quantum_computing_feasibility": {
                "score": 15,
                "maturity_stage": "experimental_nisq",
                "rationale": "Experimental NISQ hardware.",
            },
            "classical_ai_advantages": [f"Classical Adv {i}" for i in range(1, 6)],
            "quantum_computing_advantages": [f"Quantum Adv {i}" for i in range(1, 6)],
            "key_comparison_points": [f"Comparison Point {i}" for i in range(1, 6)],
            "limitations": [f"Limitation {i}" for i in range(1, 6)],
            "risk_analysis": [{"risk_name": "Noise", "mitigation": "Use classical AI"}],
            "hybrid_computing_possibilities": ["Research pilots"],
            "quantum_concepts": {"qubits": "Two-level quantum states."},
            "theoretical_vs_practical_distinction": "Theoretical vs NISQ gap.",
            "why_classical_ai_remains_practical": "Lower cost and higher reliability.",
            "final_recommendation": "Use classical AI.",
        }
    }

    for name, payload in (
        ("ecommerce", ecommerce_analysis),
        ("medical", medical_analysis),
        ("quantum", quantum_analysis),
    ):
        paths = generator.export_task_report(name, payload)
        md_text = paths["markdown"].read_text(encoding="utf-8")
        for heading in _REQUIRED_MARKDOWN_HEADINGS:
            assert heading in md_text, f"Missing {heading} in {name} report"
        parsed_json = json.loads(paths["json"].read_text(encoding="utf-8"))
        assert parsed_json["task_name"] == name
        assert "txt" in paths and paths["txt"].suffix == ".txt"
        txt_text = paths["txt"].read_text(encoding="utf-8")
        assert "EXECUTIVE SUMMARY" in txt_text
        assert "| :---" not in txt_text

    ec_md = (tmp_path / "ecommerce.md").read_text(encoding="utf-8")
    assert "| Metric | Value |" in ec_md
    assert "| Risk | Category | Severity | Impact | Mitigation |" in ec_md
    q_md = (tmp_path / "quantum.md").read_text(encoding="utf-8")
    assert "| Criticality Tier | Task Category | Classical AI Score | Quantum Score |" in q_md

    suite_md = generator.export(
        {
            "generated_at_utc": "2026-12-01T00:00:00+00:00",
            "analysis": {
                "status": "completed",
                "total_duration_ms": 12.5,
                "metrics_summary": {"total_runs": 1, "successful_runs": 1, "failed_runs": 0},
                "tasks": {
                    "ecommerce": {
                        "status": "succeeded",
                        "metrics": {"duration_ms": 12.5, "retry_attempts": 0},
                    }
                },
            },
        },
        "suite_summary.md",
        title="Suite Summary",
    )
    assert "| Task | Status | Duration (ms) | Retries | Error |" in suite_md.read_text(
        encoding="utf-8"
    )
    txt_direct = generator.export_txt({"status": "ok"}, "direct_summary.txt", title="Direct")
    assert txt_direct.exists() and "DIRECT" in txt_direct.read_text(encoding="utf-8")

    sub_path = generator.export_submission_report({"tasks": ["ecommerce", "medical", "quantum"]})
    assert json.loads(sub_path.read_text(encoding="utf-8"))["tasks"] == [
        "ecommerce",
        "medical",
        "quantum",
    ]


def test_report_generator_serializes_enum_keys_cleanly(tmp_path: Path) -> None:
    """CriticalityLevel enum keys serialize as clean tier names without class prefixes."""
    from src.schemas.common import CriticalityLevel

    generator = ReportGenerator(tmp_path)
    quantum_enum_keyed = {
        CriticalityLevel.LOW: {
            "criticality_level": CriticalityLevel.LOW,
            "task_category": "Low Criticality",
            "classical_ai_feasibility": {"score": 90, "rationale": "Mature classical ML."},
            "quantum_computing_feasibility": {
                "score": 15,
                "maturity_stage": "experimental_nisq",
                "rationale": "Experimental NISQ hardware.",
            },
            "classical_ai_advantages": [f"Classical Adv {i}" for i in range(1, 6)],
            "quantum_computing_advantages": [f"Quantum Adv {i}" for i in range(1, 6)],
            "key_comparison_points": [f"Comparison Point {i}" for i in range(1, 6)],
            "limitations": [f"Limitation {i}" for i in range(1, 6)],
            "risk_analysis": [{"risk_name": "Noise", "mitigation": "Use classical AI"}],
            "hybrid_computing_possibilities": ["Research pilots"],
            "quantum_concepts": {"qubits": "Two-level quantum states."},
            "theoretical_vs_practical_distinction": "Theoretical vs NISQ gap.",
            "why_classical_ai_remains_practical": "Lower cost and higher reliability.",
            "final_recommendation": "Use classical AI.",
        }
    }
    paths = generator.export_task_report("quantum", quantum_enum_keyed, prefix="enum")
    md_text = paths["markdown"].read_text(encoding="utf-8")
    json_data = json.loads(paths["json"].read_text(encoding="utf-8"))

    assert "CRITICALITYLEVEL." not in md_text
    assert "### LOW Criticality" in md_text
    assert "low" in json_data["analysis"]


def test_report_generator_generic_markdown_single_quantum_and_nan_rejection(
    tmp_path: Path,
) -> None:
    """Cover generic Markdown rendering, single-tier quantum report, and NaN JSON rejection."""
    generator = ReportGenerator(tmp_path)

    generic_path = generator.export(
        {"metadata": {"env": "test"}, "items": ["alpha", "beta"], "status": "ok"},
        "generic_report.md",
        title="Generic Report",
    )
    generic_md = generic_path.read_text(encoding="utf-8")
    assert "# Generic Report" in generic_md
    assert "## Metadata" in generic_md
    assert "- alpha" in generic_md

    single_quantum = {
        "criticality_level": "medium",
        "task_category": "Medium Optimization",
        "classical_ai_feasibility": {"score": 85, "rationale": "Mature ML."},
        "quantum_computing_feasibility": {"score": 25, "maturity_stage": "experimental_nisq", "rationale": "NISQ."},
        "classical_ai_advantages": [f"Adv {i}" for i in range(5)],
        "quantum_computing_advantages": [f"QAdv {i}" for i in range(5)],
        "key_comparison_points": [f"Comp {i}" for i in range(5)],
        "limitations": [f"Lim {i}" for i in range(5)],
        "risk_analysis": [{"risk_name": "Noise", "mitigation": "Use classical AI"}],
        "hybrid_computing_possibilities": ["Pilot"],
        "quantum_concepts": {"qubits": "Two-level state."},
        "theoretical_vs_practical_distinction": "Theory vs NISQ.",
        "why_classical_ai_remains_practical": "Mature ecosystem.",
        "final_recommendation": "Use classical AI.",
    }
    q_paths = generator.export_task_report("quantum", single_quantum, prefix="single")
    assert "### MEDIUM Criticality" in q_paths["markdown"].read_text(encoding="utf-8")

    from src.utils.error_handler import ReportGenerationError

    with pytest.raises(ReportGenerationError):
        generator.export({"bad": float("nan")}, "nan_report.json")

    # Non-mapping scalar export and atomic write cleanup on os.replace failure.
    scalar_md = generator.export(["item1", "item2"], "scalar_list.md", title="Scalar List")
    assert "## Result" in scalar_md.read_text(encoding="utf-8")

    with patch("src.reports.report_generator.os.replace", side_effect=OSError("replace failed")):
        with pytest.raises(ReportGenerationError, match="replace failed"):
            generator.export({"ok": True}, "atomic_fail.json")
    assert not list(tmp_path.glob(".tmp_report_*"))
