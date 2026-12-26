"""Artifacts logged with every run (Lot 8). Names are in ``conventions.py``."""

import numpy as np
from matplotlib.figure import Figure
from mlflow import log_dict, log_figure
from scipy import stats

from src import config
from src.tracking import conventions


def final_estimator(model):
    """The last estimator of a fitted candidate (the Ridge, the forest, ...)."""
    last = model.regressor_[-1]
    return last[-1] if hasattr(last, "steps") else last


def simple_params(estimator):
    """Hyperparameters that are plain numbers, strings or booleans."""
    return {
        key: value
        for key, value in estimator.get_params(deep=False).items()
        if isinstance(value, (str, int, float, bool))
    }


def log_run_config(model_name, estimator, stage):
    """Configuration of the run: everything needed to replay it."""
    log_dict(
        {
            "model_name": model_name,
            "stage": stage,
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "cv_folds": config.CV_FOLDS,
            "target_transform": "log1p",
            "outlier_rule": {
                "GrLivArea_above": config.OUTLIER_MIN_AREA,
                "SalePrice_below": config.OUTLIER_MAX_PRICE,
            },
            "estimator": type(estimator).__name__,
            "estimator_params": simple_params(estimator),
        },
        conventions.ARTIFACT_CONFIG,
    )


def log_feature_columns(model, X_sample):
    """Input columns (raw) and model columns (after preprocessing)."""
    encoded = list(model.regressor_[:-1].transform(X_sample.head(5)).columns)
    log_dict(
        {
            "input_columns": list(X_sample.columns),
            "n_input_columns": X_sample.shape[1],
            "model_columns": encoded,
            "n_model_columns": len(encoded),
        },
        conventions.ARTIFACT_COLUMNS,
    )


def log_dataset_fingerprint(csv_path, n_rows, n_train, n_val):
    """Fingerprint of the data: lets anyone check that the same data was used."""
    log_dict(
        {
            "file": f"data/raw/{csv_path.name}",
            "sha256": conventions.file_sha256(csv_path),
            "rows_after_outlier_removal": n_rows,
            "rows_train": n_train,
            "rows_validation": n_val,
        },
        conventions.ARTIFACT_FINGERPRINT,
    )


def log_residual_plot(y_true, y_pred):
    """Residuals on the log scale: against the prediction, and a Q-Q plot."""
    residuals = np.log(np.asarray(y_true, float)) - np.log(np.asarray(y_pred, float))

    fig = Figure(figsize=(10, 4))
    left, right = fig.subplots(1, 2)
    left.scatter(np.log(y_pred), residuals, s=10, alpha=0.6)
    left.axhline(0, color="black", linewidth=1)
    left.set_xlabel("log(prix prédit)")
    left.set_ylabel("log(prix réel) - log(prix prédit)")
    left.set_title("Résidus selon la prédiction")
    stats.probplot(residuals, dist="norm", plot=right)
    right.set_title("Diagramme Q-Q des résidus")
    fig.tight_layout()
    log_figure(fig, conventions.ARTIFACT_RESIDUALS)


def log_importance_plot(permutation, top=15):
    """Bar chart of the permutation importance (output of importance.py)."""
    values = permutation["importance_mean"].head(top)[::-1]
    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    ax.barh(values.index, values.values)
    ax.set_title("Importance par permutation (hausse du RMSE-log)")
    fig.tight_layout()
    log_figure(fig, conventions.ARTIFACT_IMPORTANCE)
