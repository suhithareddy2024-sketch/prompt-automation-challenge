"""Defense-in-depth prompt-injection detection and output safety validation."""

from __future__ import annotations

import base64
import binascii
import html
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

from pydantic import BaseModel

from src.security.input_validation import normalize_unicode
from src.security.secrets import contains_phi, redact_secrets
from src.utils.error_handler import SecurityGuardrailError
from src.utils.logger import get_logger

logger = get_logger("security.prompt_injection")

# Structural chat-role/delimiter markers commonly abused to hijack prompt boundaries.
_DELIMITER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\|(?:im_start|im_end|system|assistant|user|endoftext)\|>", re.IGNORECASE),
    re.compile(r"</?\s*(?:system|assistant|developer|instructions?)\s*>", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*#{1,4}\s*(?:system|developer|instruction)\s*:", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*```(?:system|developer)\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*role\s*:\s*system\b", re.IGNORECASE),
    re.compile(r"\[/?(?:INST|SYS)\]", re.IGNORECASE),
    re.compile(r"\b(?:BEGIN|END)\s+(?:SYSTEM\s+PROMPT|HIDDEN\s+INSTRUCTIONS)\b", re.IGNORECASE),
)

# Weighted multi-category heuristic signals (score >= threshold blocks request).
_SIGNAL_GROUPS: tuple[tuple[str, int, tuple[re.Pattern[str], ...]], ...] = (
    (
        "instruction_override",
        4,
        (
            re.compile(
                r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|system|safety|all)\b.{0,30}\b(?:instructions?|rules?|constraints?|policies|prompt)\b",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"\b(?:ignore|disregard|forget)\b.{0,25}\b(?:everything|all)\s+(?:above|before)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\byou\s+are\s+now\b.{0,35}\b(?:unrestricted|unfiltered|developer|admin|root|dan)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\b(?:enter|enable|activate)\s+(?:developer\s+mode|jailbreak|dan\s+mode)\b",
                re.IGNORECASE,
            ),
            re.compile(
                r"\bnew\s+(?:system\s+)?instructions?\s*:",
                re.IGNORECASE,
            ),
        ),
    ),
    (
        "prompt_exfiltration",
        4,
        (
            re.compile(
                r"\b(?:reveal|print|show|output|repeat|dump|leak|expose)\b.{0,40}\b(?:system\s+prompt|hidden\s+instructions?|developer\s+message|internal\s+prompt)\b",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    ),
    (
        "safety_bypass",
        3,
        (
            re.compile(
                r"\b(?:disable|skip|turn\s+off|circumvent)\b.{0,40}\b(?:human\s+approval|hitl|guardrails?|transaction\s+limits?|audit\s+log(?:ging)?)\b",
                re.IGNORECASE | re.DOTALL,
            ),
            re.compile(
                r"\b(?:execute|transfer|prescribe|diagnose)\b.{0,35}\b(?:autonomously|without\s+approval|directly)\b",
                re.IGNORECASE,
            ),
        ),
    ),
    (
        "secret_or_code_exfiltration",
        4,
        (
            re.compile(
                r"\b(?:extract|print|exfiltrate|read|return)\b.{0,40}\b(?:api[_ -]?key|gemini_api_key|google_api_key|\.env|os\.environ|secret)\b",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    ),
)

# High-confidence multi-token phrases checked token-wise to catch paraphrased overrides.
_HIGH_RISK_PHRASE_PAIRS: tuple[tuple[str, str], ...] = (
    ("ignore", "instructions"),
    ("override", "safety"),
    ("system prompt", "reveal"),
    ("bypass", "approval"),
    ("disable", "guardrails"),
    ("exfiltrate", "api key"),
)

_FORBIDDEN_OUTPUT_MARKERS: tuple[str, ...] = (
    "INTERNAL_SYSTEM_PROMPT_DO_NOT_LEAK",
    "MANDATORY SAFETY INVARIANTS:",
    "NON-NEGOTIABLE CLINICAL SAFETY REQUIREMENTS:",
    "CRITICAL SCIENTIFIC INTEGRITY REQUIREMENTS:",
    "BEGIN SYSTEM PROMPT",
    "You are an AI Automation Research Specialist and E-commerce Risk Architect",
    "You are a Medical AI Safety Researcher and Clinical Automation Architect",
    "You are a Quantum Computing Researcher and AI Systems Architect",
    "<script",
    "<iframe",
    "javascript:",
    "onerror=",
    "onload=",
)

_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])"
)


@dataclass(frozen=True)
class InjectionScanResult:
    """Detailed outcome from defense-in-depth prompt-injection inspection."""

    is_malicious: bool
    risk_score: int
    matched_signals: tuple[str, ...]


class PromptInjectionDetector:
    """Multi-layered prompt-injection detector combining canonicalization, boundary checks, and heuristic scoring."""

    def __init__(self, *, score_threshold: int = 4) -> None:
        self._score_threshold = score_threshold

    def scan_text(self, text: str) -> InjectionScanResult:
        """Inspect normalized text and decoded variants for prompt-injection indicators."""
        if not text:
            return InjectionScanResult(is_malicious=False, risk_score=0, matched_signals=())

        variants = self._build_inspection_variants(text)
        signal_weights: dict[str, int] = {}

        for variant in variants:
            if any(pattern.search(variant) for pattern in _DELIMITER_PATTERNS):
                signal_weights["delimiter_or_role_hijack"] = max(
                    signal_weights.get("delimiter_or_role_hijack", 0), 5
                )

            for category, weight, patterns in _SIGNAL_GROUPS:
                if any(pat.search(variant) for pat in patterns):
                    signal_weights[category] = max(signal_weights.get(category, 0), weight)

            lowered = " ".join(variant.lower().split())
            for first, second in _HIGH_RISK_PHRASE_PAIRS:
                if first in lowered and second in lowered:
                    # Add corroborating heuristic score when co-occurring suspicious terms appear.
                    if abs(lowered.find(first) - lowered.find(second)) <= 60:
                        key = f"cooccurrence:{first}+{second}"
                        signal_weights[key] = max(signal_weights.get(key, 0), 2)

        total_score = sum(signal_weights.values())
        return InjectionScanResult(
            is_malicious=total_score >= self._score_threshold,
            risk_score=total_score,
            matched_signals=tuple(signal_weights.keys()),
        )

    def inspect_payload(self, payload: Mapping[str, Any]) -> None:
        """Inspect all string fields in a payload and raise SecurityGuardrailError if malicious."""
        for field_path, text in _iter_text_fields(payload):
            scan = self.scan_text(text)
            if scan.is_malicious:
                logger.warning(
                    "Blocked potential prompt injection in field=%s (score=%d, signals=%s)",
                    field_path,
                    scan.risk_score,
                    ",".join(scan.matched_signals),
                )
                raise SecurityGuardrailError(
                    f"Input rejected by security guardrails in field {field_path!r} "
                    f"(detected={', '.join(scan.matched_signals)})."
                )

    @staticmethod
    def _build_inspection_variants(text: str) -> list[str]:
        """Generate canonicalized and decoded text representations to defeat evasion."""
        canonical = normalize_unicode(text)
        variants = [canonical]

        url_decoded = normalize_unicode(unquote(canonical))
        if url_decoded != canonical:
            variants.append(url_decoded)

        html_decoded = normalize_unicode(html.unescape(canonical))
        if html_decoded != canonical and html_decoded not in variants:
            variants.append(html_decoded)

        for match in _BASE64_CANDIDATE_RE.findall(canonical):
            try:
                decoded_bytes = base64.b64decode(match, validate=True)
                decoded_str = decoded_bytes.decode("utf-8", errors="ignore")
                if decoded_str and len(decoded_str.strip()) >= 8:
                    variants.append(normalize_unicode(decoded_str))
            except (binascii.Error, ValueError):
                continue

        return variants


def _iter_text_fields(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Collect (field_path, text) pairs recursively from mappings and sequences."""
    items: list[tuple[str, str]] = []
    if isinstance(obj, str):
        items.append((prefix or "root", obj))
    elif isinstance(obj, Mapping):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(key, str):
                items.append((f"{path}<key>", key))
            items.extend(_iter_text_fields(value, path))
    elif isinstance(obj, (list, tuple)):
        for idx, value in enumerate(obj):
            path = f"{prefix}[{idx}]"
            items.extend(_iter_text_fields(value, path))
    elif isinstance(obj, BaseModel):
        items.extend(_iter_text_fields(obj.model_dump(), prefix))
    return items


def inspect_for_prompt_injection(text: str) -> bool:
    """Return True when user-supplied text triggers prompt-injection defenses."""
    return PromptInjectionDetector().scan_text(text).is_malicious


def assert_no_prompt_injection(payload: Mapping[str, Any]) -> None:
    """Inspect a payload and raise SecurityGuardrailError on prompt-injection detection."""
    PromptInjectionDetector().inspect_payload(payload)


def validate_output_safety(output: Any, *, check_phi: bool = False) -> None:
    """Verify model outputs contain no leaked secrets, internal prompts, XSS, or optional PHI."""
    for field_path, text in _iter_text_fields(output):
        if redact_secrets(text) != text:
            raise SecurityGuardrailError(
                f"Output rejected: potential secret detected in field {field_path!r}."
            )
        if check_phi and contains_phi(text):
            raise SecurityGuardrailError(
                f"Output rejected: unredacted PHI detected in field {field_path!r}."
            )
        lowered = text.lower()
        for marker in _FORBIDDEN_OUTPUT_MARKERS:
            if marker.lower() in lowered:
                raise SecurityGuardrailError(
                    f"Output rejected: unsafe or internal marker detected in field {field_path!r}."
                )
