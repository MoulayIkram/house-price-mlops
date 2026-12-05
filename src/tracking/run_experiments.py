"""Train, evaluate and track the candidate models with MLflow (Lot 8).

Usage (from the repository root):

    python -m src.tracking.run_experiments --models ridge random_forest \\
        --author wissal --stage baseline-replay
"""

import argparse
import time

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.base import clone

from src import config
from src.analysis.importance import permutation_importance_raw
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.evaluation.cv import _predict_prices, cross_validate_model
from src.evaluation.metrics import evaluate
from src.models.candidates import CANDIDATE_NAMES, DISPLAY_NAMES, build_candidate
from src.tracking import artifacts, conventions


def track_model(name, author, stage, importance_repeats=5):
    """Run one candidate under MLflow and return the run id.

    Logged: tags, parameters, metrics (per fold, means, validation, duration),
    the model with its signature and input example, and the artifacts listed
    in ``conventions.py``.
    """
    csv_path = config.TRAIN_PATH
    df = remove_outliers(load_data(csv_path))
    X_train, X_val, y_train, y_val = split_data(df)

    model = build_candidate(name)
    tags = conventions.build_tags(author, stage, conventions.data_version(csv_path))

    with mlflow.start_run(run_name=conventions.run_name(name, stage)) as run:
        mlflow.set_tags(tags)

        # Cross-validation on the training set (same folds for every model)
        folds = cross_validate_model(model, X_train, y_train)
        for step, row in folds.iterrows():
            mlflow.log_metric("fold_rmse_log", float(row["rmse_log"]), step=step)
        for metric, value in folds.mean().items():
            mlflow.log_metric(f"cv_{metric}", float(value))
        mlflow.log_metric("cv_rmse_log_std", float(folds["rmse_log"].std()))

        # Final fit on the training set, scored once on the validation set
        start = time.perf_counter()
        fitted = clone(model).fit(X_train, y_train)
        mlflow.log_metric("fit_seconds", time.perf_counter() - start)

        predictions = _predict_prices(fitted, X_val)
        for metric, value in evaluate(y_val, predictions).items():
            mlflow.log_metric(f"validation_{metric}", float(value))

        # Parameters
        estimator = artifacts.final_estimator(fitted)
        mlflow.log_param("model_name", name)
        mlflow.log_param("display_name", DISPLAY_NAMES[name])
        mlflow.log_param("target_transform", "log1p")
        mlflow.log_param("random_state", config.RANDOM_STATE)
        mlflow.log_params(artifacts.simple_params(estimator))

        # Artifacts
        artifacts.log_run_config(name, estimator, stage)
        artifacts.log_feature_columns(fitted, X_train)
        artifacts.log_dataset_fingerprint(csv_path, len(df), len(X_train), len(X_val))
        artifacts.log_residual_plot(y_val, predictions)
        permutation = permutation_importance_raw(
            fitted, X_val, y_val, n_repeats=importance_repeats
        )
        artifacts.log_importance_plot(permutation)

        # Model with signature and input example
        input_example = X_train.head(5)
        signature = infer_signature(input_example, fitted.predict(input_example))
        mlflow.sklearn.log_model(
            sk_model=fitted,
            name=conventions.ARTIFACT_MODEL,
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle",
        )
        return run.info.run_id


def main():  # pragma: no cover (command line entry point)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=list(CANDIDATE_NAMES))
    parser.add_argument("--author", required=True, help="for example: wissal")
    parser.add_argument("--stage", default="baseline-replay")
    args = parser.parse_args()

    unknown = [m for m in args.models if m not in CANDIDATE_NAMES]
    if unknown:
        parser.error(f"unknown models {unknown}; choose from {list(CANDIDATE_NAMES)}")

    conventions.configure_mlflow()
    for name in args.models:
        run_id = track_model(name, args.author, args.stage)
        print(f"{name}: run {run_id}")


if __name__ == "__main__":
    main()
