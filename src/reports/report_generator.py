"""Safe report generation with structured 9-section Markdown and JSON validation."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.security.input_validation import validate_safe_path
from src.security.secrets import redact_phi, redact_secrets
from src.utils.error_handler import ReportGenerationError, SecurityGuardrailError
from src.utils.logger import get_logger

logger = get_logger("reports.generator")

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _to_serializable(value: Any) -> Any:
    """Convert Pydantic models, Paths, Enums, and nested structures into JSON-safe objects."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            (str(k.value) if isinstance(k, Enum) else str(k)): _to_serializable(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    return value


def _sanitize_slug(raw: str) -> str:
    """Normalize a report name segment to safe filename characters."""
    cleaned = _SAFE_SLUG_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "report"


def _escape_cell(value: Any) -> str:
    """Escape Markdown table pipe characters and collapse newlines."""
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ").strip()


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


def _format_numbered(items: list[Any], empty_msg: str = "None specified.") -> list[str]:
    if not items:
        return [f"1. _{empty_msg}_"]
    return [f"{idx}. {item}" for idx, item in enumerate(items, start=1)]


def _format_risk_table(items: list[Any], impact_key: str) -> list[str]:
    """Render a Markdown table for risk items, falling back to bullets if non-mapping."""
    if not items:
        return ["- _None specified._"]
    if not all(isinstance(item, Mapping) for item in items):
        return _format_bullets(items)
    lines = [
        "| Risk | Category | Severity | Impact | Mitigation |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for item in items:
        impact = item.get(impact_key) or item.get("impact_description") or item.get("clinical_impact") or item.get("description") or "N/A"
        mitigation = item.get("mitigation_strategy") or item.get("mitigation") or "N/A"
        category = item.get("category") or item.get("applies_to") or "N/A"
        lines.append(
            f"| {_escape_cell(item.get('risk_name', 'N/A'))} "
            f"| `{_escape_cell(category)}` "
            f"| **{str(item.get('severity', 'N/A')).upper()}** "
            f"| {_escape_cell(impact)} "
            f"| {_escape_cell(mitigation)} |"
        )
    return lines


def _render_plain_text(markdown_text: str) -> str:
    """Convert structured Markdown report text into clean plain-text (.txt) formatting."""
    out_lines: list[str] = []
    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if line.startswith("# "):
            heading = line[2:].strip().upper()
            out_lines.extend([heading, "=" * len(heading)])
        elif line.startswith("## "):
            heading = line[3:].strip().upper()
            out_lines.extend([heading, "-" * len(heading)])
        elif line.startswith("### "):
            heading = line[4:].strip()
            out_lines.extend([f"[{heading}]"])
        elif line.startswith("| :---"):
            continue
        elif line.startswith("|") and line.endswith("|"):
            cells = [c.strip().replace("**", "").replace("`", "") for c in line.strip("|").split("|")]
            out_lines.append(" | ".join(cells))
        else:
            cleaned = line.replace("**", "").replace("`", "")
            if cleaned.startswith("_") and cleaned.endswith("_") and len(cleaned) >= 2:
                cleaned = cleaned[1:-1]
            out_lines.append(cleaned)
    return "\n".join(out_lines).rstrip() + "\n"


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
    """Render structured 9-section Markdown for Task 1, Task 2, Task 3, suite, or generic payloads."""
    analysis = envelope.get("analysis")
    metrics = envelope.get("execution_metrics") or {}
    generated_at = envelope.get("generated_at_utc", "N/A")

    if not isinstance(analysis, Mapping):
        return _render_generic_markdown(envelope, title=title)

    if "tasks" in analysis and "metrics_summary" in analysis:
        return _render_suite_summary_markdown(title, generated_at, analysis)
    if "operating_mode" in analysis and "doctor_approval_requirements" in analysis:
        return _render_medical_markdown(title, generated_at, analysis, metrics)
    if "automation_level" in analysis and "human_approval_requirements" in analysis:
        return _render_ecommerce_markdown(title, generated_at, analysis, metrics)
    quantum_tiers = _extract_quantum_tiers(analysis)
    if quantum_tiers:
        return _render_quantum_markdown(title, generated_at, quantum_tiers, metrics)
    return _render_generic_markdown(envelope, title=title)


def _render_markdown_header(title: str, generated_at: str, exec_mode: Any) -> list[str]:
    """Render standard title and metadata header lines for domain reports."""
    return [
        f"# {title}",
        "",
        f"_Generated (UTC): {generated_at} | Execution Mode: {exec_mode}_",
        "",
    ]


def _render_common_sections(
    *,
    advantages: list[Any],
    disadvantages: list[Any],
    identified_risks: list[Any],
    mitigation_strategies: list[Any],
    approval_lines: list[str],
    technical_recommendations: list[str],
    conclusion: str,
    impact_key: str = "impact_description",
) -> list[str]:
    """Render the shared Advantages through Final Conclusion sections."""
    return [
        "## Advantages",
        "",
        *_format_numbered(advantages),
        "",
        "## Disadvantages",
        "",
        *_format_numbered(disadvantages),
        "",
        "## Risk Assessment",
        "",
        *_format_risk_table(identified_risks, impact_key),
        "",
        "## Mitigation Strategies",
        "",
        *_format_bullets(mitigation_strategies),
        "",
        "## Human Approval Requirements",
        "",
        *approval_lines,
        "",
        "## Technical Recommendations",
        "",
        *technical_recommendations,
        "",
        "## Final Conclusion",
        "",
        conclusion,
        "",
    ]


def _render_suite_summary_markdown(
    title: str,
    generated_at: str,
    data: Mapping[str, Any],
) -> str:
    """Render an executive summary Markdown report for run_all_tasks."""
    summary = data.get("metrics_summary") or {}
    exec_mode = summary.get("last_execution_mode", "N/A")
    lines = _render_markdown_header(title, generated_at, exec_mode)
    lines.extend(
        [
            "## Executive Summary",
            "",
            f"- **Suite Status**: `{data.get('status', 'N/A')}`",
            f"- **Total Duration (ms)**: {data.get('total_duration_ms', 'N/A')}",
            f"- **Total LLM Runs**: {summary.get('total_runs', 0)} (succeeded: {summary.get('successful_runs', 0)}, failed: {summary.get('failed_runs', 0)})",
            "",
            "## Task Results",
            "",
            "| Task | Status | Duration (ms) | Retries | Error |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    tasks = data.get("tasks") or {}
    for task_key, task_entry in tasks.items():
        if isinstance(task_entry, Mapping):
            t_metrics = task_entry.get("metrics") or {}
            err_info = (
                f"{task_entry.get('error_type')}: {task_entry.get('error_message')}"
                if task_entry.get("error_type")
                else "None"
            )
            lines.append(
                f"| {_escape_cell(task_key)} | {_escape_cell(task_entry.get('status', 'N/A'))} "
                f"| {_escape_cell(t_metrics.get('duration_ms', 'N/A'))} "
                f"| {_escape_cell(t_metrics.get('retry_attempts', 0))} "
                f"| {_escape_cell(err_info)} |"
            )
    lines.append("")
    return "\n".join(lines)


def _render_ecommerce_markdown(
    title: str,
    generated_at: str,
    data: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> str:
    lines = _render_markdown_header(title, generated_at, metrics.get("execution_mode", "N/A"))
    lines.extend(
        [
            "## Executive Summary",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Task Name | {_escape_cell(data.get('task_name', 'N/A'))} |",
            f"| Criticality Level | {str(data.get('criticality', 'medium')).upper()} |",
            f"| Operation Risk Tier | {str(data.get('operation_risk_tier', 'medium')).upper()} |",
            f"| Overall Risk Severity | {str(data.get('risk_severity', 'N/A')).upper()} |",
            f"| Feasibility Score | {data.get('feasibility_score', 'N/A')} / 100 |",
            f"| Recommended Automation Level | `{data.get('automation_level', 'N/A')}` |",
            f"| Direct Financial Execution Allowed | {data.get('can_execute_financial_transactions_directly', False)} |",
            "",
            "## Feasibility Analysis",
            "",
            f"- **Feasibility Score**: {data.get('feasibility_score', 'N/A')} / 100",
            f"- **Recommended Automation Level**: `{data.get('automation_level', 'N/A')}`",
            "- **Applicable Real-World Workflows**:",
            *_format_bullets(list(data.get("real_world_applications", []))),
            "",
        ]
    )
    low_guidance = list(data.get("low_risk_operations_guidance", []))
    medium_guidance = list(data.get("medium_risk_operations_guidance", []))
    risk_recs = list(data.get("risk_based_automation_recommendations", []))
    tech_recs = [
        "- Keep LLM outputs strictly advisory; enforce deterministic transaction limits in backend services.",
        "- Gate high-value refunds, abnormal price changes, suspicious fraud scores, payment verification anomalies, and irreversible operations behind human approval queues.",
        *(f"- **Low-Risk Tier**: {item}" for item in low_guidance),
        *(f"- **Medium-Risk Tier**: {item}" for item in medium_guidance),
        *(f"- **Policy Recommendation**: {item}" for item in risk_recs),
    ]
    lines.extend(
        _render_common_sections(
            advantages=list(data.get("advantages", [])),
            disadvantages=list(data.get("disadvantages", [])),
            identified_risks=list(data.get("identified_risks", [])),
            mitigation_strategies=list(data.get("mitigation_strategies", [])),
            approval_lines=_format_bullets(list(data.get("human_approval_requirements", []))),
            technical_recommendations=tech_recs,
            conclusion=str(data.get("final_recommendation", "")),
        )
    )
    return "\n".join(lines)


def _render_medical_markdown(
    title: str,
    generated_at: str,
    data: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> str:
    lines = _render_markdown_header(title, generated_at, metrics.get("execution_mode", "N/A"))
    lines.extend(
        [
            "## Executive Summary",
            "",
            "| Safety Control / Metric | Value |",
            "| :--- | :--- |",
            f"| Task Name | {_escape_cell(data.get('task_name', 'N/A'))} |",
            f"| Criticality Level | {str(data.get('criticality', 'high')).upper()} |",
            f"| Operating Mode | `{data.get('operating_mode', 'decision_support_only')}` |",
            f"| Decision-Support Feasibility Score | {data.get('feasibility_score', 'N/A')} / 100 |",
            f"| Overall Risk Severity | {str(data.get('risk_severity', 'N/A')).upper()} |",
            f"| Autonomous High-Risk Decisions Prohibited | {data.get('autonomous_high_risk_decisions_prohibited', True)} |",
            f"| Confirmed Diagnosis Allowed | {data.get('is_confirmed_medical_diagnosis', False)} |",
            f"| Autonomous Prescribing Allowed | {data.get('can_autonomously_prescribe_or_administer', False)} |",
            "",
            f"- **Uncertainty Warning**: {data.get('uncertainty_warning', 'N/A')}",
            "",
            "## Feasibility Analysis",
            "",
            f"- **Decision-Support Feasibility Score**: {data.get('feasibility_score', 'N/A')} / 100",
            f"- **Overall Risk Severity**: {str(data.get('risk_severity', 'N/A')).upper()}",
            "- **Medical Use Cases**:",
            *_format_bullets(list(data.get("medical_use_cases", []))),
            "",
        ]
    )
    approval_lines = [
        "### Doctor-in-the-Loop Governance",
        *_format_bullets(list(data.get("doctor_approval_requirements", []))),
        "",
        "### Emergency Escalation Protocols",
        *_format_bullets(list(data.get("emergency_escalation_requirements", []))),
    ]
    admin_scope = list(data.get("administrative_automation_scope", []))
    clinical_bounds = list(data.get("clinical_decision_making_boundaries", []))
    privacy_protections = list(data.get("patient_privacy_protections", []))
    tech_recs = [
        "- Scrub PHI prior to inference and emit immutable clinical audit logs for every assessment.",
        "- Decouple emergency telemetry alarms from LLM latency via deterministic threshold rules.",
        *(f"- **Administrative Scope**: {item}" for item in admin_scope),
        *(f"- **Clinical Boundary**: {item}" for item in clinical_bounds),
        *(f"- **Privacy Protection**: {item}" for item in privacy_protections),
    ]
    lines.extend(
        _render_common_sections(
            advantages=list(data.get("advantages", [])),
            disadvantages=list(data.get("disadvantages", [])),
            identified_risks=list(data.get("identified_risks", [])),
            mitigation_strategies=list(data.get("mitigation_strategies", [])),
            approval_lines=approval_lines,
            technical_recommendations=tech_recs,
            conclusion=str(data.get("final_recommendation", "")),
        )
    )
    return "\n".join(lines)


def _render_quantum_markdown(
    title: str,
    generated_at: str,
    tiers: list[tuple[str, Mapping[str, Any]]],
    metrics: Mapping[str, Any],
) -> str:
    lines = _render_markdown_header(title, generated_at, metrics.get("execution_mode", "N/A"))
    lines.extend(
        [
            "## Executive Summary",
            "",
            f"Evaluated **{len(tiers)}** criticality tier(s) comparing classical AI and present-day quantum computing (quantum replacement of classical AI currently rejected across all tiers).",
            "",
            "| Criticality Tier | Task Category | Classical AI Score | Quantum Score | Quantum Maturity Stage |",
            "| :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    for tier_label, tier_data in tiers:
        c_feas = tier_data.get("classical_ai_feasibility", {})
        q_feas = tier_data.get("quantum_computing_feasibility", {})
        lines.append(
            f"| {tier_label} | {_escape_cell(tier_data.get('task_category', ''))} "
            f"| {c_feas.get('score', 'N/A')} / 100 | {q_feas.get('score', 'N/A')} / 100 "
            f"| `{q_feas.get('maturity_stage', 'N/A')}` |"
        )
    lines.append("")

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
            ]
        )
        key_points = list(tier_data.get("key_comparison_points", []))
        if key_points:
            lines.append("- **Key Comparison Points**:")
            lines.extend(_format_numbered(key_points))
        matrix = tier_data.get("comparison_matrix", {})
        if isinstance(matrix, Mapping) and matrix:
            lines.append("")
            lines.append("| Comparison Dimension | Classical AI vs. Quantum Computing |")
            lines.append("| :--- | :--- |")
            for dim_name, dim_desc in matrix.items():
                lines.append(
                    f"| {str(dim_name).replace('_', ' ').title()} | {_escape_cell(dim_desc)} |"
                )
        lines.append("")

    lines.extend(["## Advantages", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} — Classical AI Advantages")
        lines.extend(_format_numbered(list(tier_data.get("classical_ai_advantages", []))))
        lines.append("")
        lines.append(f"### {tier_label} — Quantum Computing Advantages")
        lines.extend(_format_numbered(list(tier_data.get("quantum_computing_advantages", []))))
        lines.append("")

    lines.extend(["## Disadvantages", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} — Hardware & Practical Limitations")
        lines.extend(_format_numbered(list(tier_data.get("limitations", []))))
        lines.append("")

    lines.extend(["## Risk Assessment", ""])
    for tier_label, tier_data in tiers:
        lines.append(f"### {tier_label} Criticality Risks")
        lines.extend(_format_risk_table(list(tier_data.get("risk_analysis", [])), "description"))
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
        """Persist a structured JSON or Markdown report safely under output_dir."""
        serializable = _to_serializable(data)
        return self._export_serialized(serializable, filename, title=title)

    def export_txt(
        self,
        data: Any,
        filename: str,
        *,
        title: str = "Automation Risk Analysis Report",
    ) -> Path:
        """Persist a plain-text (.txt) report safely under output_dir."""
        serializable = _to_serializable(data)
        return self._export_serialized(
            serializable,
            filename,
            title=title,
            allowed_extensions=(".txt",),
        )

    def _export_serialized(
        self,
        serializable: Any,
        filename: str,
        *,
        title: str = "Automation Risk Analysis Report",
        allowed_extensions: tuple[str, ...] = (".json", ".md"),
    ) -> Path:
        """Validate target path, render serialized data, scrub secrets/PHI, and write atomically."""
        target_path = validate_safe_path(
            self._output_dir,
            filename,
            allowed_extensions=allowed_extensions,
        )

        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            suffix = target_path.suffix.lower()
            if suffix == ".json":
                rendered = json.dumps(
                    serializable,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            else:
                mapping = (
                    serializable
                    if isinstance(serializable, Mapping)
                    else {"result": serializable}
                )
                md_rendered = _render_domain_markdown(mapping, title=title)
                rendered = _render_plain_text(md_rendered) if suffix == ".txt" else md_rendered

            sanitized_content = redact_secrets(rendered)
            if self._contains_medical_payload(serializable):
                sanitized_content = redact_phi(sanitized_content)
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
        include_txt: bool = True,
    ) -> dict[str, Path]:
        """Export JSON, Markdown, and optional TXT reports for an orchestrated task."""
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
        json_path = self._export_serialized(envelope, f"{base_name}.json", title=title)
        md_path = self._export_serialized(envelope, f"{base_name}.md", title=title)
        paths: dict[str, Path] = {"json": json_path, "markdown": md_path}
        if include_txt:
            paths["txt"] = self._export_serialized(
                envelope,
                f"{base_name}.txt",
                title=title,
                allowed_extensions=(".txt",),
            )
        return paths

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

    @staticmethod
    def _contains_medical_payload(serializable: Any) -> bool:
        """Detect medical analysis payloads so PHI is always scrubbed before persistence."""
        if isinstance(serializable, Mapping):
            if serializable.get("task_name") == "medical":
                return True
            analysis = serializable.get("analysis")
            if isinstance(analysis, Mapping) and "doctor_approval_requirements" in analysis:
                return True
            tasks = serializable.get("tasks")
            if isinstance(tasks, Mapping) and "medical" in tasks:
                return True
        return False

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
