"""Input validation, Unicode normalization, length limits, and path traversal guards."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from src.utils.error_handler import SecurityGuardrailError

DEFAULT_MAX_STRING_LENGTH = 4000
DEFAULT_MAX_LIST_ITEMS = 25
DEFAULT_MAX_DICT_KEYS = 30
DEFAULT_MAX_NESTING_DEPTH = 4

# Zero-width, directional override, and invisible format characters used in evasion attacks.
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]"
)
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def normalize_unicode(text: str) -> str:
    """Normalize text to NFKC and strip invisible/control characters."""
    if "\x00" in text:
        raise SecurityGuardrailError("Input rejected: null bytes are not permitted.")

    normalized = unicodedata.normalize("NFKC", text)
    normalized = _INVISIBLE_CHARS_RE.sub("", normalized)

    cleaned_chars: list[str] = []
    for ch in normalized:
        category = unicodedata.category(ch)
        # Keep standard whitespace (\n, \r, \t) and reject other control/format chars.
        if category.startswith("C") and ch not in ("\n", "\r", "\t"):
            continue
        cleaned_chars.append(ch)

    return "".join(cleaned_chars).strip()


def sanitize_and_validate_payload(
    payload: Mapping[str, Any],
    *,
    max_string_length: int = DEFAULT_MAX_STRING_LENGTH,
    max_list_items: int = DEFAULT_MAX_LIST_ITEMS,
    max_dict_keys: int = DEFAULT_MAX_DICT_KEYS,
    max_nesting_depth: int = DEFAULT_MAX_NESTING_DEPTH,
) -> dict[str, Any]:
    """Recursively validate, normalize, and bound-check an untrusted input payload."""
    if not isinstance(payload, Mapping) or not payload:
        raise SecurityGuardrailError("Task input payload must be a non-empty mapping.")

    sanitized = _sanitize_mapping(
        payload,
        depth=0,
        max_string_length=max_string_length,
        max_list_items=max_list_items,
        max_dict_keys=max_dict_keys,
        max_nesting_depth=max_nesting_depth,
    )
    return sanitized


def _sanitize_mapping(
    mapping: Mapping[str, Any],
    *,
    depth: int,
    max_string_length: int,
    max_list_items: int,
    max_dict_keys: int,
    max_nesting_depth: int,
) -> dict[str, Any]:
    if depth > max_nesting_depth:
        raise SecurityGuardrailError(
            f"Input payload exceeds maximum nesting depth ({max_nesting_depth})."
        )
    if len(mapping) > max_dict_keys:
        raise SecurityGuardrailError(
            f"Input mapping exceeds maximum key count ({max_dict_keys})."
        )

    result: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise SecurityGuardrailError("All input payload keys must be strings.")
        clean_key = normalize_unicode(key)
        if not clean_key or len(clean_key) > 128:
            raise SecurityGuardrailError("Input payload contains an invalid field name.")
        result[clean_key] = _sanitize_value(
            value,
            depth=depth + 1,
            max_string_length=max_string_length,
            max_list_items=max_list_items,
            max_dict_keys=max_dict_keys,
            max_nesting_depth=max_nesting_depth,
        )
    return result


def _sanitize_value(
    value: Any,
    *,
    depth: int,
    max_string_length: int,
    max_list_items: int,
    max_dict_keys: int,
    max_nesting_depth: int,
) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        normalized = normalize_unicode(value)
        if len(normalized) > max_string_length:
            raise SecurityGuardrailError(
                f"Input text exceeds maximum allowed length ({max_string_length} characters)."
            )
        return normalized

    if isinstance(value, Mapping):
        return _sanitize_mapping(
            value,
            depth=depth,
            max_string_length=max_string_length,
            max_list_items=max_list_items,
            max_dict_keys=max_dict_keys,
            max_nesting_depth=max_nesting_depth,
        )

    if isinstance(value, (list, tuple)):
        if depth > max_nesting_depth:
            raise SecurityGuardrailError(
                f"Input list exceeds maximum nesting depth ({max_nesting_depth})."
            )
        if len(value) > max_list_items:
            raise SecurityGuardrailError(
                f"Input list exceeds maximum item count ({max_list_items})."
            )
        return [
            _sanitize_value(
                item,
                depth=depth + 1,
                max_string_length=max_string_length,
                max_list_items=max_list_items,
                max_dict_keys=max_dict_keys,
                max_nesting_depth=max_nesting_depth,
            )
            for item in value
        ]

    raise SecurityGuardrailError(
        f"Unsupported input value type: {type(value).__name__}"
    )


def validate_task_input(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize untrusted input payloads before prompt assembly."""
    return sanitize_and_validate_payload(payload)


def validate_safe_path(
    base_dir: Path,
    target_name: str,
    *,
    allowed_extensions: tuple[str, ...] = (".json", ".md"),
) -> Path:
    """Resolve target_name safely inside base_dir, rejecting any path traversal attempt."""
    if not isinstance(target_name, str) or not target_name.strip():
        raise SecurityGuardrailError("Report filename must be a non-empty string.")
    if target_name != target_name.rstrip(". "):
        raise SecurityGuardrailError(
            "Invalid report filename: trailing dots or whitespace are not permitted."
        )

    cleaned = normalize_unicode(target_name)
    decoded = unquote(cleaned)
    if len(cleaned) > 200:
        raise SecurityGuardrailError("Invalid report filename: exceeds maximum length (200).")
    if any(
        token in check
        for check in (cleaned, decoded)
        for token in ("\x00", "/", "\\", "..", ":")
    ) or "%" in cleaned or cleaned.startswith("."):
        raise SecurityGuardrailError(
            "Invalid report filename: path separators, traversal sequences, or drive prefixes are forbidden."
        )

    candidate = Path(cleaned)
    if candidate.is_absolute() or len(candidate.parts) != 1:
        raise SecurityGuardrailError(
            "Invalid report filename: must be a single relative filename."
        )

    stem_upper = candidate.stem.upper()
    leading_part_upper = cleaned.split(".", 1)[0].upper()
    if stem_upper in _WINDOWS_RESERVED_NAMES or leading_part_upper in _WINDOWS_RESERVED_NAMES:
        raise SecurityGuardrailError(
            f"Invalid report filename: {candidate.stem!r} is a reserved system name."
        )

    if allowed_extensions and candidate.suffix.lower() not in allowed_extensions:
        raise SecurityGuardrailError(
            f"Unsupported report extension {candidate.suffix!r}; allowed: {allowed_extensions}"
        )

    if base_dir.is_symlink():
        raise SecurityGuardrailError("Output base directory cannot be a symbolic link.")

    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / candidate.name).resolve()

    if not resolved_target.is_relative_to(resolved_base):
        raise SecurityGuardrailError("Path traversal attempt blocked.")

    # Reject pre-existing symlinks pointing outside or inside base_dir.
    raw_target = resolved_base / candidate.name
    if raw_target.is_symlink() or (
        os.path.lexists(raw_target) and raw_target.resolve() != resolved_target
    ):
        raise SecurityGuardrailError("Symbolic link targets are not permitted for reports.")

    return resolved_target
