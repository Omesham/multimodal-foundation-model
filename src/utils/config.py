"""Utilities for loading project YAML configuration files."""

from pathlib import Path
from typing import Any

import yaml

from src.utils.logger import get_logger

logger = get_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(filename: str) -> dict[str, Any]:
    """Load a YAML configuration file from the configs directory."""
    config_path = PROJECT_ROOT / "configs" / filename

    try:
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)

        # Ensure the configuration contains key-value pairs.
        if not isinstance(config, dict):
            raise ValueError(f"Invalid configuration: {config_path}")

        logger.info("Loaded configuration from %s", config_path)
        return config

    except (OSError, yaml.YAMLError, ValueError):
        logger.exception("Failed to load configuration from %s", config_path)
        raise
