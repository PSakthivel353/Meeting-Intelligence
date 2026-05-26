# src/utils/config.py
"""Loads and validates project configuration from settings.yaml."""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
_EXAMPLE_PATH = Path(__file__).parent.parent.parent / "config" / "settings.example.yaml"


def load_config() -> dict:
    """
    Load config from settings.yaml. Falls back to settings.example.yaml
    if the real config doesn't exist yet. Environment variables override
    GROQ_API_KEY and SLACK_WEBHOOK_URL when set.
    """
    path = _CONFIG_PATH if _CONFIG_PATH.exists() else _EXAMPLE_PATH
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    # Allow env-var overrides for secrets
    if os.getenv("GROQ_API_KEY"):
        config["groq"]["api_key"] = os.getenv("GROQ_API_KEY")
    if os.getenv("SLACK_WEBHOOK_URL"):
        config["slack"]["webhook_url"] = os.getenv("SLACK_WEBHOOK_URL")
    if os.getenv("HF_TOKEN"):
        config["diarization"]["hf_token"] = os.getenv("HF_TOKEN")

    return config


# Module-level singleton
CONFIG = load_config()
