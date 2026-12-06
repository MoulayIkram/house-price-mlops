"""Load the production model from the MLflow registry, with explicit failures."""

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.registry import lifecycle


class ModelUnavailable(RuntimeError):
    """The model cannot be served. The message is safe to show to a client."""


def _use_registry(settings):
    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_registry_uri(settings.tracking_uri)


def load_champion(settings):
    """Return ``(model, version)`` of the model behind the configured alias."""
    _use_registry(settings)
    name, alias = settings.model_name, settings.model_alias

    try:
        version = str(MlflowClient().get_model_version_by_alias(name, alias).version)
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            raise ModelUnavailable(
                f"No model '{name}' with alias '{alias}' in the registry."
            ) from exc
        raise ModelUnavailable("The model registry is not reachable.") from exc
    except Exception as exc:
        raise ModelUnavailable("The model registry is not reachable.") from exc

    try:
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    except Exception as exc:
        raise ModelUnavailable(
            f"Version {version} of '{name}' cannot be loaded."
        ) from exc
    return model, version


def describe(settings, version):
    """Information about the served version (best effort: never raises)."""
    info = {
        "model_name": settings.model_name,
        "alias": settings.model_alias,
        "version": version,
    }
    try:
        _use_registry(settings)
        client = MlflowClient()
        info["run_id"] = client.get_model_version(settings.model_name, version).run_id
        info["status"] = lifecycle.get_status(client, settings.model_name, version)
        info["validation_metrics"] = lifecycle.version_metrics(
            client, settings.model_name, version
        )
    except Exception:
        pass
    return info
