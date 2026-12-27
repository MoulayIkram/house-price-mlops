"""The pipeline steps: prepare the data, train, evaluate, and run them all."""

import json

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

from src import config
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.evaluation.cv import _predict_prices
from src.evaluation.metrics import evaluate
from src.models.candidates import build_candidate
from src.models.pipeline import load_pipeline, save_pipeline
from src.monitoring import drift_reference
from src.tracking import artifacts, conventions

TRAIN_FILE = "train_prepared.csv"
VALIDATION_FILE = "validation_prepared.csv"


def _read_split(path):
    """Read a prepared file with the project CSV rules, split into X and y."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the 'prepare' step first.")
    df = pd.read_csv(path, **config.READ_CSV_KWARGS)
    return df.drop(columns=[config.TARGET]), df[config.TARGET]


def prepare_data(settings):
    """Validate the raw file, drop the outliers, split, and save both parts."""
    df = remove_outliers(load_data(settings.raw_train))
    X_train, X_val, y_train, y_val = split_data(df)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": settings.processed_dir / TRAIN_FILE,
        "validation": settings.processed_dir / VALIDATION_FILE,
    }
    for key, X, y in [("train", X_train, y_train), ("validation", X_val, y_val)]:
        X.assign(**{config.TARGET: y}).to_csv(paths[key], index=False, na_rep="NA")
    return paths


def train_model(settings):
    """Fit the configured model on the prepared training part and save it."""
    X_train, y_train = _read_split(settings.processed_dir / TRAIN_FILE)
    model = build_candidate(settings.model_name).fit(X_train, y_train)
    save_pipeline(model, settings.model_path)
    return model


def check_thresholds(metrics, max_rmse_log, max_mae):
    """Return the list of broken thresholds (empty list = the model is accepted)."""
    failures = []
    if metrics["rmse_log"] > max_rmse_log:
        failures.append(f"rmse_log {metrics['rmse_log']:.4f} > {max_rmse_log}")
    if metrics["mae"] > max_mae:
        failures.append(f"mae {metrics['mae']:.0f} > {max_mae:.0f}")
    return failures


def evaluate_model(settings, model=None):
    """Score the model on the validation part and compare with the thresholds."""
    X_val, y_val = _read_split(settings.processed_dir / VALIDATION_FILE)
    model = model if model is not None else load_pipeline(settings.model_path)

    metrics = evaluate(y_val, _predict_prices(model, X_val))
    failures = check_thresholds(metrics, settings.max_rmse_log, settings.max_mae)
    report = {
        "model": settings.model_name,
        "metrics": metrics,
        "failures": failures,
        "passed": not failures,
    }

    settings.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    settings.metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _track(settings, author, model, report):
    """Log one pipeline run in MLflow; returns (run_id, registered version)."""
    X_train, _ = _read_split(settings.processed_dir / TRAIN_FILE)
    tags = conventions.build_tags(
        author, settings.stage, conventions.data_version(settings.raw_train)
    )
    example = X_train.head(5)

    with mlflow.start_run(
        run_name=conventions.run_name(settings.model_name, settings.stage)
    ) as run:
        mlflow.set_tags(tags)
        mlflow.log_param("model_name", settings.model_name)
        mlflow.log_param("target_transform", "log1p")
        mlflow.log_params(artifacts.simple_params(artifacts.final_estimator(model)))
        for name, value in report["metrics"].items():
            mlflow.log_metric(f"validation_{name}", value)
        mlflow.log_metric("thresholds_passed", float(report["passed"]))
        mlflow.log_dict(settings.as_log_dict(), "config/pipeline_settings.json")
        mlflow.log_dict(report, "evaluation/report.json")
        drift_reference.log_reference(X_train)

        extra = {}
        if settings.register:
            extra["registered_model_name"] = settings.registered_model_name
        info = mlflow.sklearn.log_model(
            sk_model=model,
            name=conventions.ARTIFACT_MODEL,
            signature=infer_signature(example, model.predict(example)),
            input_example=example,
            serialization_format="cloudpickle",
            **extra,
        )
    return run.info.run_id, getattr(info, "registered_model_version", None)


def run_all(settings, author="pipeline", track=True):
    """Prepare, train and evaluate; track in MLflow unless ``track`` is False.

    MLflow must be configured by the caller (see ``conventions.configure_mlflow``).
    """
    prepare_data(settings)
    model = train_model(settings)
    report = evaluate_model(settings, model)
    if track:
        report["run_id"], report["registered_version"] = _track(
            settings, author, model, report
        )
    return report
