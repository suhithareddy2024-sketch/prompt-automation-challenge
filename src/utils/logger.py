"""Centralized logging configuration and logger factory."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING

from src.security.secrets import RedactingFormatter, SecretMaskingFilter

if TYPE_CHECKING:
    from src.config import LoggingConfig

_DEFAULT_LOGGER_NAME = "risk_analyzer"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MAX_LOG_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 3


def setup_logging(
    config: LoggingConfig,
    logger_name: str = _DEFAULT_LOGGER_NAME,
) -> logging.Logger:
    """Configure application logging with console, file, and secret-masking filters."""
    logger = logging.getLogger(logger_name)
    level = getattr(logging, config.level, logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    # Reset existing handlers to avoid duplicate log lines across re-initializations.
    for existing_handler in list(logger.handlers):
        logger.removeHandler(existing_handler)
        existing_handler.close()

    formatter = RedactingFormatter(
        fmt=_LOG_FORMAT,
        datefmt=_DATE_FORMAT,
        redact_patient_data=True,
    )
    secret_filter = SecretMaskingFilter()

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(secret_filter)
    logger.addHandler(console_handler)

    if config.log_to_file:
        config.log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=config.log_dir / "app.log",
            maxBytes=_MAX_LOG_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(secret_filter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a namespaced child logger under the application root logger."""
    if not name:
        return logging.getLogger(_DEFAULT_LOGGER_NAME)
    if name.startswith(f"{_DEFAULT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_DEFAULT_LOGGER_NAME}.{name}")
