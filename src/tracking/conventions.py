"""MLflow conventions of the project.

* One experiment for the whole project (``config.MLFLOW_EXPERIMENT``).
* Run name: ``<model>__<stage>`` (for example ``ridge__baseline-replay``).
* Three mandatory tags on every run: ``author``, ``data_version``, ``stage``.
* No absolute path and no personal information is ever logged.
"""

import hashlib
from pathlib import Path

import mlflow

from src import config

REQUIRED_TAGS = ("author", "data_version", "stage")

# Names of the artifacts of every run (the "artifact schema").
ARTIFACT_MODEL = "model"
ARTIFACT_CONFIG = "config/run_config.json"
ARTIFACT_COLUMNS = "data/feature_columns.json"
ARTIFACT_FINGERPRINT = "data/dataset_fingerprint.json"
ARTIFACT_RESIDUALS = "plots/residuals.png"
ARTIFACT_IMPORTANCE = "plots/permutation_importance.png"


def configure_mlflow(tracking_uri=None, experiment=None, artifact_root=None):
    """Point MLflow to the project database and select (or create) the experiment."""
    tracking_uri = tracking_uri or config.MLFLOW_TRACKING_URI
    experiment = experiment or config.MLFLOW_EXPERIMENT
    artifact_root = artifact_root or config.PROJECT_ROOT / "mlruns"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    if mlflow.get_experiment_by_name(experiment) is None:
        if tracking_uri.startswith(("http://", "https://")):
            # A tracking server stores the artifacts itself (proxied upload).
            mlflow.create_experiment(experiment)
        else:
            mlflow.create_experiment(
                experiment, artifact_location=Path(artifact_root).as_uri()
            )
    return mlflow.set_experiment(experiment)


def run_name(model_name, stage):
    return f"{model_name}__{stage}"


def file_sha256(path):
    """SHA-256 of a file: two people with the same fingerprint have the same data."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def data_version(path):
    """Short data version used as a tag: the first 12 characters of the SHA-256."""
    return file_sha256(path)[:12]


def build_tags(author, stage, version):
    """The mandatory tags. Raises if one of them is empty."""
    tags = {"author": author, "data_version": version, "stage": stage}
    empty = [name for name in REQUIRED_TAGS if not tags[name]]
    if empty:
        raise ValueError(f"Mandatory tags are empty: {empty}")
    return tags
