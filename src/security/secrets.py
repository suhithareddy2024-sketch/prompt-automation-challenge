"""Secret redaction, log filtering, and credential hygiene helpers."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Iterable

_REDACTED = "***REDACTED***"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google API keys (e.g., AIza...)
    re.compile(r"AIza[0-9A-Za-z_\-]{12,}"),
    # Generic key/token query or header values
    re.compile(
        r"(?i)(api[_-]?key|google_api_key|gemini_api_key|authorization|bearer|x-goog-api-key)"
        r"(\s*[:=]\s*(?:Bearer\s+)?)"
        r"([^\s,;'\"]+)"
    ),
)

_PHI_PATTERNS: tuple[re.Pattern[str], ...] = (
    # US SSN pattern (dashed or labeled)
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"(?i)\bSSN\s*[:#-]?\s*\d{9}\b"),
    # Email addresses
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # Phone numbers (optional country code and parenthesized area code)
    re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"),
    # Medical Record Numbers (MRN)
    re.compile(r"(?i)\bMRN\s*[:#-]?\s*[A-Za-z0-9-]{4,}\b"),
    # Date of birth markers
    re.compile(r"(?i)\b(?:DOB|date\s+of\s+birth)\s*[:=-]\s*\S+"),
    # Labeled patient names / street addresses
    re.compile(r"(?i)\bpatient\s*(?:name)?\s*[:=-]\s*[A-Za-z][A-Za-z .'-]{1,60}"),
)

_SECRET_LOCK = threading.Lock()
_REGISTERED_SECRETS: set[str] = set()


def register_secret_for_masking(secret: str | None) -> None:
    """Register a runtime secret value so logs and errors always redact it."""
    if not secret:
        return
    cleaned = secret.strip()
    if len(cleaned) >= 4:
        with _SECRET_LOCK:
            _REGISTERED_SECRETS.add(cleaned)


def clear_registered_secrets() -> None:
    """Clear registered runtime secrets (intended for test isolation)."""
    with _SECRET_LOCK:
        _REGISTERED_SECRETS.clear()


def mask_secret(value: str, visible_chars: int = 4) -> str:
    """Return a masked representation of a secret string safe for diagnostics."""
    if not value:
        return ""
    if len(value) <= visible_chars * 2:
        return "*" * len(value)
    return f"{value[:visible_chars]}...{value[-visible_chars:]}"


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact known secret values and API key patterns from arbitrary text."""
    if not text:
        return text

    sanitized = text
    with _SECRET_LOCK:
        known_secrets = set(_REGISTERED_SECRETS)
    for item in extra_secrets:
        if item and len(item.strip()) >= 4:
            known_secrets.add(item.strip())

    # Replace longest secrets first to prevent partial-prefix leaks.
    for secret in sorted(known_secrets, key=len, reverse=True):
        if secret in sanitized:
            sanitized = sanitized.replace(secret, _REDACTED)

    sanitized = _SECRET_PATTERNS[0].sub(_REDACTED, sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(rf"\1\2{_REDACTED}", sanitized)
    return sanitized


def redact_phi(text: str) -> str:
    """Redact common patient-identifiable information (PHI) from text."""
    if not text:
        return text
    sanitized = text
    for pattern in _PHI_PATTERNS:
        sanitized = pattern.sub("[REDACTED_PHI]", sanitized)
    return sanitized


def contains_phi(text: str) -> bool:
    """Return True if text matches any known PHI identifier pattern."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PHI_PATTERNS)


class SecretMaskingFilter(logging.Filter):
    """Logging filter that redacts secrets from formatted log messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize record message, arguments, and exception text in-place."""
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


class RedactingFormatter(logging.Formatter):
    """Logging formatter that redacts secrets (and optional PHI) from records and tracebacks."""

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        *,
        redact_patient_data: bool = False,
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._redact_patient_data = redact_patient_data

    def format(self, record: logging.LogRecord) -> str:
        """Format the log record and redact secrets including exception tracebacks."""
        formatted = redact_secrets(super().format(record))
        if self._redact_patient_data:
            formatted = redact_phi(formatted)
        return formatted
