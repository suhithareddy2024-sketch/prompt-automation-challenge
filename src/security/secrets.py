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
        r"(?i)(api[_-]?key|google_api_key|gemini_api_key|authorization|bearer)"
        r"(\s*[:=]\s*(?:Bearer\s+)?)"
        r"([^\s,;'\"]+)"
    ),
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
