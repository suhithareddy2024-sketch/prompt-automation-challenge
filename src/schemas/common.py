"""Shared Pydantic schema types and domain enumerations."""

from __future__ import annotations

from enum import Enum


class CriticalityLevel(str, Enum):
    """Automation task criticality tiers."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
