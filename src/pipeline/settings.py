"""Pipeline settings, read from configs/pipeline.toml and checked."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from src import config
from src.models.candidates import CANDIDATE_NAMES

DEFAULT_PATH = config.PROJECT_ROOT / "configs" / "pipeline.toml"


@dataclass(frozen=True)
class PipelineSettings:
    raw_train: Path
    processed_dir: Path
    model_name: str
    model_path: Path
    metrics_path: Path
    max_rmse_log: float
    max_mae: float
    max_degradation: float
    stage: str
    register: bool
    registered_model_name: str

    def as_log_dict(self):
        """Settings for MLflow: paths are relative, never personal."""
        return {
            key: _relative(value) if isinstance(value, Path) else value
            for key, value in self.__dict__.items()
        }


def _relative(path):
    try:
        return path.relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _resolve(value):
    path = Path(value)
    return path if path.is_absolute() else config.PROJECT_ROOT / path


def _get(raw, section, key):
    try:
        return raw[section][key]
    except KeyError:
        raise ValueError(f"Missing key '{key}' in section [{section}].") from None


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"'{name}' must be a positive number, got {value!r}.")
    return float(value)


def load_settings(path=DEFAULT_PATH):
    """Read and validate the pipeline configuration file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline configuration not found: {path}")

    with open(path, "rb") as handle:
        raw = tomllib.load(handle)

    model_name = _get(raw, "model", "name")
    if model_name not in CANDIDATE_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from {CANDIDATE_NAMES}."
        )

    degradation = _get(raw, "thresholds", "max_degradation")
    if isinstance(degradation, bool) or not isinstance(degradation, (int, float)):
        raise ValueError("'max_degradation' must be a number.")
    if degradation < 0:
        raise ValueError("'max_degradation' must not be negative.")

    register = _get(raw, "mlflow", "register")
    if not isinstance(register, bool):
        raise ValueError("'register' must be true or false.")

    stage = _get(raw, "mlflow", "stage")
    if not stage:
        raise ValueError("'stage' must not be empty.")

    return PipelineSettings(
        raw_train=_resolve(_get(raw, "data", "raw_train")),
        processed_dir=_resolve(_get(raw, "data", "processed_dir")),
        model_name=model_name,
        model_path=_resolve(_get(raw, "model", "path")),
        metrics_path=_resolve(_get(raw, "model", "metrics_path")),
        max_rmse_log=_positive(_get(raw, "thresholds", "max_rmse_log"), "max_rmse_log"),
        max_mae=_positive(_get(raw, "thresholds", "max_mae"), "max_mae"),
        max_degradation=float(degradation),
        stage=stage,
        register=register,
        registered_model_name=_get(raw, "mlflow", "registered_model_name"),
    )
