"""Centralized environment-based configuration for the Risk Analyzer application."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from src.schemas.ecommerce import EcommerceTransactionLimits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_gemini_api_key_here",
        "your_actual_api_key_here",
        "your_actual_gemini_api_key",
        "changeme",
    }
)


class GeminiConfig(BaseModel):
    """Configuration settings for the Google Gemini LLM integration."""

    model_config = ConfigDict(frozen=True)

    api_key: SecretStr | None = Field(
        default=None,
        description="Google Gemini API key loaded from environment variables.",
    )
    model: str = Field(
        default="gemini-2.5-flash",
        min_length=1,
        description="Gemini model identifier.",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for LLM generation.",
    )
    max_output_tokens: int = Field(
        default=4096,
        gt=0,
        description="Maximum number of tokens generated per response.",
    )
    timeout_seconds: int = Field(
        default=60,
        gt=0,
        description="Request timeout in seconds for Gemini API calls.",
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum retry attempts on transient API failures.",
    )

    @field_validator("api_key")
    @classmethod
    def _validate_api_key_format(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if raw in _PLACEHOLDER_KEYS:
            return value
        if any(ch.isspace() or ord(ch) < 32 for ch in raw):
            raise ValueError("GEMINI_API_KEY must not contain whitespace or control characters.")
        return value

    @property
    def is_api_key_configured(self) -> bool:
        """Return True when a non-placeholder API key is present."""
        if self.api_key is None:
            return False
        raw_value = self.api_key.get_secret_value().strip()
        return raw_value not in _PLACEHOLDER_KEYS and len(raw_value) >= 10

    def require_api_key(self) -> str:
        """Return the raw API key or raise ValueError if missing/placeholder/invalid."""
        if not self.is_api_key_configured or self.api_key is None:
            raise ValueError(
                "GEMINI_API_KEY is not configured or invalid. Set a valid key in your .env file."
            )
        return self.api_key.get_secret_value().strip()


class LoggingConfig(BaseModel):
    """Configuration settings for application logging."""

    model_config = ConfigDict(frozen=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Minimum severity level captured by application loggers.",
    )
    log_to_file: bool = Field(
        default=False,
        description="Whether to also write logs to a rotating file.",
    )
    log_dir: Path = Field(
        default=PROJECT_ROOT / "output" / "logs",
        description="Directory where log files are stored when file logging is enabled.",
    )

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, value: str) -> str:
        return value.strip().upper() if isinstance(value, str) else value


class AppConfig(BaseModel):
    """Top-level application configuration container."""

    model_config = ConfigDict(frozen=True)

    app_name: str = Field(
        default="Prompt Automation Risk Analyzer",
        min_length=1,
    )
    environment: Literal["development", "staging", "production", "test"] = Field(
        default="development",
    )
    output_dir: Path = Field(
        default=PROJECT_ROOT / "output",
        description="Directory where generated analysis reports are written.",
    )
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    ecommerce_limits: EcommerceTransactionLimits = Field(
        default_factory=EcommerceTransactionLimits
    )

    @field_validator("environment", mode="before")
    @classmethod
    def _normalize_environment(cls, value: str) -> str:
        return value.strip().lower() if isinstance(value, str) else value


def _parse_bool(raw_value: str | None, default: bool = False) -> bool:
    """Parse common environment string representations of booleans."""
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_path(raw_value: str | None, default: Path) -> Path:
    """Resolve relative paths against PROJECT_ROOT for deterministic behavior."""
    if not raw_value or not raw_value.strip():
        return default
    cleaned = raw_value.strip()
    if "\x00" in cleaned:
        raise ValueError("Configured path must not contain null bytes.")
    candidate = Path(cleaned)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _parse_int(name: str, default: str) -> int:
    raw = os.getenv(name, default).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


def _parse_float(name: str, default: str) -> float:
    raw = os.getenv(name, default).strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def load_config(env_file: Path | None = None) -> AppConfig:
    """Load and validate application configuration from environment variables."""
    target_env = env_file if env_file is not None else PROJECT_ROOT / ".env"
    if target_env.exists():
        if target_env.is_symlink() or target_env.is_dir():
            raise ValueError(f"Invalid .env path: {target_env}")
        load_dotenv(dotenv_path=target_env, override=False)

    raw_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    api_key = SecretStr(raw_api_key) if raw_api_key else None

    output_dir = _resolve_path(os.getenv("OUTPUT_DIR"), PROJECT_ROOT / "output")
    log_dir = _resolve_path(os.getenv("LOG_DIR"), output_dir / "logs")

    gemini_config = GeminiConfig(
        api_key=api_key,
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=_parse_float("GEMINI_TEMPERATURE", "0.2"),
        max_output_tokens=_parse_int("GEMINI_MAX_OUTPUT_TOKENS", "4096"),
        timeout_seconds=_parse_int("GEMINI_TIMEOUT_SECONDS", "60"),
        max_retries=_parse_int("GEMINI_MAX_RETRIES", "3"),
    )
    if gemini_config.is_api_key_configured and gemini_config.api_key is not None:
        from src.security.secrets import register_secret_for_masking

        register_secret_for_masking(gemini_config.api_key.get_secret_value())

    logging_config = LoggingConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        log_to_file=_parse_bool(os.getenv("LOG_TO_FILE"), default=False),
        log_dir=log_dir,
    )

    return AppConfig(
        app_name=os.getenv("APP_NAME", "Prompt Automation Risk Analyzer"),
        environment=os.getenv("APP_ENV", "development"),
        output_dir=output_dir,
        gemini=gemini_config,
        logging=logging_config,
        ecommerce_limits=EcommerceTransactionLimits.from_env(),
    )


def validate_environment(config: AppConfig, *, require_api_key: bool = False) -> None:
    """Validate runtime environment paths and credentials prior to task execution."""
    if config.output_dir.is_symlink():
        raise ValueError(f"Configured output_dir cannot be a symbolic link: {config.output_dir}")
    if config.output_dir.exists() and not config.output_dir.is_dir():
        raise ValueError(
            f"Configured output_dir exists and is not a directory: {config.output_dir}"
        )
    if config.logging.log_dir.is_symlink():
        raise ValueError(
            f"Configured log_dir cannot be a symbolic link: {config.logging.log_dir}"
        )
    if require_api_key:
        config.gemini.require_api_key()


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return a cached AppConfig instance for runtime reuse."""
    return load_config()


def clear_config_cache() -> None:
    """Clear the cached AppConfig instance (useful in tests)."""
    get_config.cache_clear()
