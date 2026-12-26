"""Structured JSON logging."""

import logging
import sys
from typing import Any

import structlog

_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structlog to write one JSON object per line to stderr."""
    global _configured
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )
    _configured = True


def get_logger() -> Any:
    """Return the structured logger, configuring it on first use."""
    if not _configured:
        configure_logging()
    return structlog.get_logger()
