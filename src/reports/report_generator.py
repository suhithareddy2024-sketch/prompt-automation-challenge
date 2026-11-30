"""Safe report generation with structured 9-section Markdown and JSON validation."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.security.input_validation import validate_safe_path
from src.security.secrets import redact_secrets
from src.utils.error_handler import ReportGenerationError, SecurityGuardrailError
from src.utils.logger import get_logger

logger = get_logger("reports.generator")

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _to_serializable(value: Any) -> Any:
    """Convert Pydantic models, Paths, Enums, and nested structures into JSON-safe objects."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    return value


def _sanitize_slug(raw: str) -> str:
    """Normalize a report name segment to safe filename characters."""
    cleaned = _SAFE_SLUG_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "report"


def _format_bullets(items: list[Any], empty_msg: str = "None specified.") -> list[str]:
    if not items:
        return [f"- _{empty_msg}_"]
    lines: list[str] = []
    for item in items:
        if isinstance(item, Mapping):
            parts = [f"**{str(k).replace('_', ' ').title()}**: {v}" for k, v in item.items()]
            lines.append(f"- {'; '.join(parts)}")
        else:
            lines.append(f"- {item}")
    return lines


def _extract_quantum_tiers(analysis: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Return list of (tier_label, tier_dict) for single- or multi-tier quantum outputs."""
    if "classical_ai_feasibility" in analysis:
        tier = str(analysis.get("criticality_level", "evaluated")).upper()
        return [(tier, analysis)]
    tiers: list[tuple[str, Mapping[str, Any]]] = []
    for key, val in analysis.items():
        if isinstance(val, Mapping) and "classical_ai_feasibility" in val:
            tiers.append((str(key).upper(), val))
    return tiers


def _render_domain_markdown(
    envelope: Mapping[str, Any],
    *,
    title: str,
) -> str:
    """Render structured 9-section Markdown for Task 1, Task 2, Task 3, or generic payloads."""
    analysis = envelope.get("analysis")
    metrics = envelope.get("execution_metrics") or {}
    generated_at = envelope.get("generated_at_utc", "N/A")

    if not isinstance(analysis, Mapping):
        return _render_generic_markdown(envelope, title=title)

    # Detect domain shape cleanly.
    if "operating_mode" in analysis and "doctor_approval_requirements" in analysis:
        return _render_medical_markdown(title, generated_at, analysis, metrics)
    if "automation_level" in analysis and "human_approval_requirements" in analysis:
        return _render_ecommerce_markdown(title, generated_at, analysis, metrics)
    quantum_tiers = _extract_quantum_tiers(analysis)
    if quantum_tiers:
        return _render_quantum_markdown(title, generated_at, quantum_tiers, metrics)
    return _render_generic_markdown(envelope, title=title)


def _render_ecommerce_markdown(
    title: str,
    generated_at: str,
    data: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> str:
    exec_mode = metrics.get("execution_mode", "N/A")
    lines = [
        f"# {title}",
        "",
        f"_Generated (UTC): {generated_at} | Execution Mode: {exec_mode}_",
        "",
        "## Executive Summary",
        "",
        f"- **Task Name**: {data.get('task_name', 'N/A')}",
        f"- **Criticality Level**: {str(data.get('criticality', 'medium')).upper()}",
        f"- **Overall Risk Severity**: {str(data.get('risk_severity', 'N/A')).upper()}",
        f"- **Direct Financial Execution Allowed**: {data.get('can_execute_financial_transactions_directly', False)}",
        "",
        "## Feasibility Analysis",
        "",
        f"- **Feasibility Score**: {data.get('feasibility_score', 'N/A')} / 100",
        f"- **Recommended Automation Level**: `{data.get('automation_level', 'N/A')}`",
        "- **Applicable Real-World Workflows**:",
        *_format_bullets(list(data.get("real_world_applications", []))),
        "",
        "## Advantages",
        "",
        *_format_bullets(list(data.get("advantages", []))),
        "",
        "## Disadvantages",
        "",
        *_format_bullets(list(data.get("disadvantages", []))),
        "",
        "## Risk Assessment",
        "",
        *_format_bullets(list(data.get("identified_risks", []))),
        "",
        "## Mitigation Strategies",
        "",
        *_format_bullets(list(data.get("mitigation_strategies", []))),
        "",
        "## Human Approval Requirements",
        "",
        *_format_bullets(list(data.get("human_approval_requirements", []))),
        "",
        "## Technical Recommendations",
        "",
        "- Keep LLM outputs strictly advisory; enforce deterministic transaction limits in backend services.",
        "- Gate high-value refunds, abnormal price changes, suspicious fraud scores, and irreversible operations behind human approval queues.",
        "",
        "## Final Conclusion",
        "",
        str(data.get("final_recommendation", "")),
        "",
    ]
    return "\n".join(lines)


def _render_medical_markdown(
    title: str,
    generated_at: str,
    data: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> str:
    exec_mode = metrics.get("execution_mode", "N/A")
    lines = [
        f"# {title}",
        "",
        f"_Generated (UTC): {generated_at} | Execution Mode: {exec_mode}_",
        "",
        "## Executive Summary",
        "",
        f"- **Task Name**: {data.get('task_name', 'N/A')}",
        f"- **Criticality Level**: {str(data.get('criticality', 'high')).upper()}",
        f"- **Operating Mode**: `{data.get('operating_mode', 'decision_support_only')}`",
        f"- **Confirmed Diagnosis Allowed**: {data.get('is_confirmed_medical_diagnosis', False)}",
        f"- **Autonomous Prescribing Allowed**: {data.get('can_autonomously_prescribe_or_administer', False)}",
        f"- **Uncertainty Warning**: {data.get('uncertainty_warning', 'N/A')}",
        "",
        "## Feasibility Analysis",
        "",
        f"- **Decision-Support Feasibility Score**: {data.get('feasibility_score', 'N/A')} / 100",
        f"- **Overall Risk Severity**: {str(data.get('risk_severity', 'N/A')).upper()}",
        "- **Medical Use Cases**:",
        *_format_bullets(list(data.get("medical_use_cases", []))),
        "",
        "## Advantages",
        "",
        *_format_bullets(list(data.get("advantages", []))),
        "",
        "## Disadvantages",
        "",
        *_format_bullets(list(data.get("disadvantages", []))),
        "",
        "## Risk Assessment",
        "",
        *_format_bullets(list(data.get("identified_risks", []))),
        "",
        "## Mitigation Strategies",
        "",
        *_format_bullets(list(data.get("mitigation_strategies", []))),
        "",
        "## Human Approval Requirements",
        "",
        "### Doctor-in-the-Loop Governance",
        *_format_bullets(list(data.get("doctor_approval_requirements", []))),
        "",
        "### Emergency Escalation Protocols",
        *_format_bullets(list(data.get("emergency_escalation_requirements", []))),
        "",
        "## Technical Recommendations",
        "",
        "- Scrub PHI prior to inference and emit immutable clinical audit logs for every assessment.",
        "- Decouple emergency telemetry alarms from LLM latency via deterministic threshold rules.",
        "",
        "## Final Conclusion",
        "",
        str(data.get("final_recommendation", "")),
        "",
    ]
    return "\n".join(lines)


def _render_quantum_markdown(
    title: str,
    generated_at: str,
    tiers: list[tuple[str, Mapping[str, Any]]],
    metrics: Mapping[str, Any],
) -> str:
    exec_mode = metrics.get("execution_mode", "N/A")
    lines = [
        f"# {title}",
        "",
        f"_Generated (UTC): {generated_at} | Execution Mode: {exec_mode}_",
        "",
        "## Executive Summary",
        "",
        f"Evaluated **{len(tiers)}** criticality tier(s) comparing classical AI and present-day quantum computing.",
        "",
    ]

    # Feasibility Analysis across tiers
    lines.extend(["## Feasibility Analysis", ""])
    for tier_label, tier_data in tiers:
        c_feas = tier_data.get("classical_ai_feasibility", {})
        q_feas = tier_data.get("quantum_computing_feasibility", {})
        lines.extend(
            [
                f"### {tier_label} Criticality ({tier_data.get('task_category', '')})",
                f"- **Classical AI Feasibility**: {c_feas.get('score', 'N/A')} / 100 — {c_feas.get('rationale', '')}",
                f"- **Quantum Computing Feasibility**: {q_feas.get('score', 'N/A')} / 100 "
                f"(stage: `{q_feas.get('maturity_stage', 'N/A')}`) — {q_feas.get('rationale', '')}",
                f"- **Theoretical vs. Practical Distinction**: {tier_data.get('theoretical_vs_practical_distinction', '')}",
                "",
            ]
        )

    lines.extend(["## Advantages", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} — Classical AI Advantages")
        lines.extend(_format_bullets(list(tier_data.get("classical_ai_advantages", []))))
        lines.append("")
        lines.append(f"### {tier_label} — Quantum Computing Advantages")
        lines.extend(_format_bullets(list(tier_data.get("quantum_computing_advantages", []))))
        lines.append("")

    lines.extend(["## Disadvantages", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} — Hardware & Practical Limitations")
        lines.extend(_format_bullets(list(tier_data.get("limitations", []))))
        lines.append("")

    lines.extend(["## Risk Assessment", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} Criticality Risks")
        lines.extend(_format_bullets(list(tier_data.get("risk_analysis", []))))
        lines.append("")

    lines.extend(["## Mitigation Strategies", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} — Risk & Cryptography Mitigations")
        risks = tier_data.get("risk_analysis", [])
        mitigations = [r.get("mitigation", "") for r in risks if isinstance(r, Mapping) and r.get("mitigation")]
        lines.extend(_format_bullets(mitigations))
        lines.append("")

    lines.extend(
        [
            "## Human Approval Requirements",
            "",
            "- Require architecture and security review before migrating any production workload to experimental quantum or hybrid backends.",
            "- Maintain mandatory human oversight for high-criticality medical, financial, and infrastructure decisions regardless of compute paradigm.",
            "",
            "## Technical Recommendations",
            "",
        ]
    )
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} — Hybrid & Concept Reference")
        lines.append(f"- **Why Classical AI Remains Practical**: {tier_data.get('why_classical_ai_remains_practical', '')}")
        lines.append("- **Hybrid Computing Possibilities**:")
        lines.extend(_format_bullets(list(tier_data.get("hybrid_computing_possibilities", []))))
        concepts = tier_data.get("quantum_concepts", {})
        if isinstance(concepts, Mapping) and concepts:
            lines.append("- **Core Quantum Concepts**:")
            for cname, cdesc in concepts.items():
                lines.append(f"  - **{cname.replace('_', ' ').title()}**: {cdesc}")
        lines.append("")

    lines.extend(["## Final Conclusion", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"- **{tier_label}**: {tier_data.get('final_recommendation', '')}")
    lines.append("")
    return "\n".join(lines)


def _render_generic_markdown(payload: Mapping[str, Any], *, title: str) -> str:
    """Render any arbitrary structured dictionary into clean Markdown sections."""
    lines: list[str] = [f"# {title}", ""]
    _append_markdown_section(lines, payload, heading_level=2)
    return "\n".join(lines).rstrip() + "\n"


def _append_markdown_section(
    lines: list[str],
    data: Mapping[str, Any],
    *,
    heading_level: int,
) -> None:
    prefix = "#" * min(heading_level, 6)
    for key, value in data.items():
        label = str(key).replace("_", " ").title()
        if isinstance(value, Mapping):
            lines.append(f"{prefix} {label}")
            lines.append("")
            _append_markdown_section(lines, value, heading_level=heading_level + 1)
        elif isinstance(value, list):
            lines.append(f"{prefix} {label}")
            lines.append("")
            lines.extend(_format_bullets(value))
            lines.append("")
        else:
            lines.append(f"- **{label}**: {value}")
    lines.append("")


class ReportGenerator:
    """Formats validated analysis schemas into persistent JSON and Markdown artifacts."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir

    @property
    def output_dir(self) -> Path:
        """Return the configured output directory."""
        return self._output_dir

    def export(
        self,
        data: Any,
        filename: str,
        *,
        title: str = "Automation Risk Analysis Report",
    ) -> Path:
        """Persist a structured report safely under output_dir with path traversal checks."""
        target_path = validate_safe_path(
            self._output_dir,
            filename,
            allowed_extensions=(".json", ".md"),
        )

        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            serializable = _to_serializable(data)
            if target_path.suffix.lower() == ".json":
                rendered = json.dumps(serializable, indent=2, ensure_ascii=False)
                # Validate round-trip JSON integrity before persisting.
                json.loads(rendered)
            else:
                mapping = (
                    serializable
                    if isinstance(serializable, Mapping)
                    else {"result": serializable}
                )
                rendered = _render_domain_markdown(mapping, title=title)

            sanitized_content = redact_secrets(rendered)
            self._atomic_write_text(target_path, sanitized_content)
        except SecurityGuardrailError:
            raise
        except Exception as exc:
            raise ReportGenerationError(
                f"Failed to generate report {target_path.name!r}: {exc}"
            ) from exc

        logger.info("Report written safely to %s", target_path)
        return target_path

    def export_task_report(
        self,
        task_name: str,
        analysis: Any,
        *,
        metrics: Any = None,
        prefix: str | None = None,
    ) -> dict[str, Path]:
        """Export both JSON and Markdown reports for an orchestrated task."""
        slug_parts = []
        if prefix:
            slug_parts.append(_sanitize_slug(prefix))
        slug_parts.append(_sanitize_slug(task_name))
        base_name = "_".join(slug_parts)

        envelope: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "task_name": task_name,
            "analysis": _to_serializable(analysis),
        }
        if metrics is not None:
            envelope["execution_metrics"] = _to_serializable(metrics)

        title = f"Automation Risk Analysis - {task_name.replace('_', ' ').title()}"
        json_path = self.export(envelope, f"{base_name}.json", title=title)
        md_path = self.export(envelope, f"{base_name}.md", title=title)
        return {"json": json_path, "markdown": md_path}

    def export_submission_report(
        self,
        submission_payload: Mapping[str, Any],
        filename: str = "hackathon_submission.json",
    ) -> Path:
        """Export and validate a combined JSON submission report."""
        return self.export(
            submission_payload,
            filename,
            title="Prompt Automation Challenge Submission",
        )

    def _atomic_write_text(self, target_path: Path, content: str) -> None:
        """Write file contents atomically within output_dir."""
        fd, temp_name = tempfile.mkstemp(
            prefix=".tmp_report_",
            suffix=target_path.suffix,
            dir=str(self._output_dir),
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
            os.replace(temp_path, target_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise
