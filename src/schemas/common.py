"""Shared Pydantic schema types, enumerations, and validation helpers."""

from __future__ import annotations

from enum import StrEnum


class CriticalityLevel(StrEnum):
    """Automation task criticality tiers."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RiskSeverity(StrEnum):
    """Shared severity classification for identified automation risks."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


def validate_non_empty_list_items(items: list[str], field_label: str) -> list[str]:
    """Strip whitespace and ensure every item in a string list is non-empty."""
    cleaned: list[str] = []
    for item in items:
        text = item.strip()
        if not text:
            raise ValueError(f"{field_label} cannot contain empty entries.")
        cleaned.append(text)
    return cleaned
