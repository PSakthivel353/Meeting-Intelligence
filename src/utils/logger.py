# src/utils/logger.py
"""Centralized logger using Rich for pretty console output + file handler."""

import logging
from pathlib import Path
from rich.logging import RichHandler
from src.utils.config import CONFIG

_LOG_PATH = Path(__file__).parent.parent.parent / CONFIG["logging"]["file"]
_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

_level = getattr(logging, CONFIG["logging"]["level"].upper(), logging.INFO)

logging.basicConfig(
    level=_level,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[
        RichHandler(rich_tracebacks=True, markup=True),
        logging.FileHandler(_LOG_PATH),
    ],
)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Use: logger = get_logger(__name__)"""
    return logging.getLogger(name)
