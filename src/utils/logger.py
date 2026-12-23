"""Centralized logging configuration for single and multi-GPU execution."""

import logging
import logging.config
import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def setup_logging() -> None:
    """Configure console and rotating file logging based on process rank."""
    config_path = PROJECT_ROOT / "configs" / "logging.yaml"

    try:
        # Load logging configuration.
        with config_path.open(encoding="utf-8") as file:
            config = yaml.safe_load(file)

        rank = int(os.getenv("RANK", "0"))

        # Restrict file logging to the primary process.
        if rank == 0:
            log_path = PROJECT_ROOT / config["handlers"]["file"]["filename"]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            config["handlers"]["file"]["filename"] = str(log_path)
        else:
            del config["handlers"]["file"]
            config["root"]["handlers"] = ["console"]
            config["root"]["level"] = "WARNING"
            config["handlers"]["console"]["level"] = "WARNING"

        logging.config.dictConfig(config)

    except (OSError, yaml.YAMLError, ValueError, KeyError, TypeError):
        logging.exception("Failed to configure logging from %s", config_path)
        raise


def get_logger(name: str) -> logging.Logger:
    """Return a named logger for the calling module."""
    return logging.getLogger(name)
