"""API settings, read from environment variables (never written in the code)."""

import os
from dataclasses import dataclass
from pathlib import Path

from src import config

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


@dataclass(frozen=True)
class ApiSettings:
    tracking_uri: str
    model_name: str
    model_alias: str
    log_level: str
    log_dir: Path


def get_settings(env=None):
    """Read the settings from ``env`` (default: the real environment variables)."""
    env = os.environ if env is None else env
    level = env.get("LOG_LEVEL", "INFO").upper()
    if level not in LOG_LEVELS:
        raise ValueError(f"LOG_LEVEL must be one of {LOG_LEVELS}, got '{level}'.")
    return ApiSettings(
        tracking_uri=env.get("MLFLOW_TRACKING_URI", config.MLFLOW_TRACKING_URI),
        model_name=env.get("MODEL_NAME", "HousePricesRegression"),
        model_alias=env.get("MODEL_ALIAS", "champion"),
        log_level=level,
        log_dir=Path(env.get("LOG_DIR", str(config.PROJECT_ROOT / "logs"))),
    )
