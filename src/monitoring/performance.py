"""Performance monitoring based on logged predictions and actual prices."""

from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REFERENCE_RMSE = 20933.8939
RMSE_DEGRADATION_THRESHOLD = 0.10
DEFAULT_WINDOW_SIZE = 100


def load_matched_records(log_dir: str | Path) -> list[dict]:
    """Join prediction and actual-price logs using prediction_id."""
    log_dir = Path(log_dir)
    predictions_path = log_dir / "predictions.jsonl"
    actuals_path = log_dir / "actuals.jsonl"

    if not predictions_path.exists() or not actuals_path.exists():
        return []

    predictions = {}
    with predictions_path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = __import__("json").loads(line)
                predictions[record["prediction_id"]] = record

    matched = []
    with actuals_path.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            actual = __import__("json").loads(line)
            prediction = predictions.get(actual["prediction_id"])
            if prediction is not None:
                matched.append(
                    {
                        "prediction_id": actual["prediction_id"],
                        "estimated_price": float(prediction["estimated_price"]),
                        "actual_price": float(actual["actual_price"]),
                        "model_version": prediction.get("model_version"),
                        "timestamp": prediction.get("timestamp"),
                    }
                )

    return matched


def calculate_metrics(records: list[dict]) -> dict:
    """Calculate MAE, RMSE and R² from matched records."""
    if not records:
        raise ValueError("At least one matched record is required.")

    y_true = np.array([r["actual_price"] for r in records], dtype=float)
    y_pred = np.array([r["estimated_price"] for r in records], dtype=float)

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Prices must contain only finite values.")

    return {
        "count": len(records),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)) if len(records) >= 2 else None,
    }


def monitor_performance(
    log_dir: str | Path,
    window_size: int = DEFAULT_WINDOW_SIZE,
    reference_rmse: float = REFERENCE_RMSE,
    degradation_threshold: float = RMSE_DEGRADATION_THRESHOLD,
) -> dict:
    """Evaluate the latest matched predictions and detect RMSE degradation."""
    if window_size <= 0:
        raise ValueError("window_size must be positive.")
    if reference_rmse <= 0:
        raise ValueError("reference_rmse must be positive.")
    if degradation_threshold < 0:
        raise ValueError("degradation_threshold cannot be negative.")

    records = load_matched_records(log_dir)
    recent_records = records[-window_size:]

    if not recent_records:
        return {
            "status": "insufficient_data",
            "count": 0,
            "metrics": None,
            "reference_rmse": reference_rmse,
            "alert": False,
        }

    metrics = calculate_metrics(recent_records)
    degradation = metrics["rmse"] / reference_rmse - 1
    alert = degradation > degradation_threshold

    return {
        "status": "alert" if alert else "healthy",
        "count": metrics["count"],
        "metrics": metrics,
        "reference_rmse": reference_rmse,
        "rmse_degradation": float(degradation),
        "threshold": degradation_threshold,
        "alert": alert,
    }
