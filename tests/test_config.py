"""Unit tests for centralized configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import clear_config_cache, get_config, load_config


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear Gemini/App env vars and config cache before each test."""
    for var in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_TEMPERATURE",
        "GEMINI_MAX_OUTPUT_TOKENS",
        "GEMINI_TIMEOUT_SECONDS",
        "GEMINI_MAX_RETRIES",
        "APP_NAME",
        "APP_ENV",
        "LOG_LEVEL",
        "LOG_TO_FILE",
        "OUTPUT_DIR",
        "LOG_DIR",
    ):
        monkeypatch.delenv(var, raising=False)
    clear_config_cache()


def test_load_config_defaults_without_env_file(tmp_path: Path) -> None:
    """load_config returns validated defaults when no .env file exists."""
    config = load_config(env_file=tmp_path / "missing.env")

    assert config.app_name == "Prompt Automation Risk Analyzer"
    assert config.environment == "development"
    assert config.gemini.model == "gemini-2.5-flash"
    assert config.gemini.temperature == 0.2
    assert config.gemini.max_output_tokens == 4096
    assert config.gemini.timeout_seconds == 60
    assert config.gemini.max_retries == 3
    assert config.gemini.is_api_key_configured is False
    assert config.logging.level == "INFO"


def test_load_config_from_env_file(tmp_path: Path) -> None:
    """load_config reads values from an explicit .env file."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GEMINI_API_KEY=AIzaFakeTestKey1234567890",
                "GEMINI_MODEL=gemini-2.5-pro",
                "GEMINI_TEMPERATURE=0.45",
                "GEMINI_MAX_OUTPUT_TOKENS=2048",
                "GEMINI_TIMEOUT_SECONDS=30",
                "GEMINI_MAX_RETRIES=2",
                "APP_ENV=production",
                "LOG_LEVEL=debug",
                "LOG_TO_FILE=true",
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(env_file=env_file)

    assert config.environment == "production"
    assert config.gemini.model == "gemini-2.5-pro"
    assert config.gemini.temperature == 0.45
    assert config.gemini.max_output_tokens == 2048
    assert config.gemini.timeout_seconds == 30
    assert config.gemini.max_retries == 2
    assert config.gemini.is_api_key_configured is True
    assert config.gemini.require_api_key() == "AIzaFakeTestKey1234567890"
    assert config.logging.level == "DEBUG"
    assert config.logging.log_to_file is True


def test_google_api_key_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GOOGLE_API_KEY is accepted when GEMINI_API_KEY is not provided."""
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaFallbackKey1234567890")
    config = load_config(env_file=tmp_path / "missing.env")

    assert config.gemini.is_api_key_configured is True
    assert config.gemini.require_api_key() == "AIzaFallbackKey1234567890"


@pytest.mark.parametrize(
    "raw_key",
    ["", "   ", "your_gemini_api_key_here", "your_actual_api_key_here", "changeme"],
)
def test_missing_or_placeholder_api_key_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    raw_key: str,
) -> None:
    """Missing or placeholder API keys fail require_api_key()."""
    if raw_key:
        monkeypatch.setenv("GEMINI_API_KEY", raw_key)
    config = load_config(env_file=tmp_path / "missing.env")

    assert config.gemini.is_api_key_configured is False
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        config.gemini.require_api_key()


def test_invalid_temperature_raises_validation_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Out-of-range temperature values are rejected by Pydantic validation."""
    monkeypatch.setenv("GEMINI_TEMPERATURE", "3.5")
    with pytest.raises(ValidationError):
        load_config(env_file=tmp_path / "missing.env")


def test_get_config_caches_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_config caches configuration until clear_config_cache is invoked."""
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    first = get_config()
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    second = get_config()

    assert first is second

    clear_config_cache()
    third = get_config()
    assert third.gemini.model == "gemini-2.5-pro"
