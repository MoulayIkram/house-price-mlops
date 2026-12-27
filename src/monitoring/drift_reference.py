"""The drift reference: the training inputs, stored with the model.

The pipeline logs ``reference/reference.csv`` in the MLflow run that produced
the model. Whatever version is the champion, its reference is found through
the run of that version.
"""

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src import config

REFERENCE_ARTIFACT = "reference/reference.csv"


class ReferenceUnavailable(RuntimeError):
    """No drift reference could be found. The message is safe to show."""


def monitored_columns():
    return config.DRIFT_NUMERIC_FEATURES + config.DRIFT_CATEGORICAL_FEATURES


def build_reference(features):
    """The monitored columns of the training inputs."""
    missing = [c for c in monitored_columns() if c not in features.columns]
    if missing:
        raise ValueError(f"Cannot build the reference: missing columns {missing}.")
    return features[monitored_columns()].reset_index(drop=True)


def log_reference(features):
    """Store the reference in the active MLflow run (next to the model)."""
    mlflow.log_text(build_reference(features).to_csv(index=False), REFERENCE_ARTIFACT)


def read_reference_file(path):
    """Read a reference CSV (for example ``data/processed/train_prepared.csv``)."""
    frame = pd.read_csv(path, keep_default_na=False)
    return build_reference(frame)


def load_reference(run_id):
    """The reference stored in an MLflow run."""
    try:
        path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=REFERENCE_ARTIFACT
        )
    except Exception as exc:
        raise ReferenceUnavailable(
            f"No drift reference stored with run {run_id}. Register the model "
            "again with the pipeline, or give a reference file."
        ) from exc
    return read_reference_file(path)


def load_reference_from_registry(settings):
    """The reference of the champion. Returns ``(reference, version)``."""
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_registry_uri(settings.tracking_uri)
    try:
        champion = MlflowClient().get_model_version_by_alias(
            settings.model_name, settings.model_alias
        )
    except Exception as exc:
        raise ReferenceUnavailable(
            f"No model '{settings.model_name}' with alias '{settings.model_alias}' "
            "in the registry."
        ) from exc
    return load_reference(champion.run_id), str(champion.version)
