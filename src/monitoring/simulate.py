"""Simulate production performance monitoring on the validation dataset."""

import json
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src import config
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.monitoring.performance import monitor_performance


def load_champion_model():
    """Load the registered champion model and its version."""
    mlflow_uri = f"sqlite:///{config.PROJECT_ROOT / 'mlflow.db'}"

    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_registry_uri(mlflow_uri)

    client = MlflowClient()
    version = client.get_model_version_by_alias(
        "HousePricesRegression", "champion"
    ).version

    model = mlflow.sklearn.load_model("models:/HousePricesRegression@champion")

    return model, str(version)


def simulate():
    """Generate validation predictions and evaluate monitoring metrics."""
    df = load_data(config.TRAIN_PATH)
    df = remove_outliers(df)

    X_train, X_val, y_train, y_val = split_data(df)

    model, model_version = load_champion_model()

    X_val = X_val.reindex(columns=model.feature_names_in_)
    predictions = model.predict(X_val)

    log_dir = config.PROJECT_ROOT / "logs" / "monitoring_simulation"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat()

    predictions_path = log_dir / "predictions.jsonl"
    actuals_path = log_dir / "actuals.jsonl"

    with (
        predictions_path.open("w", encoding="utf-8") as pred_file,
        actuals_path.open("w", encoding="utf-8") as actual_file,
    ):
        for index, (predicted, actual) in enumerate(
            zip(predictions, y_val, strict=True)
        ):
            prediction_id = f"validation-{index}"

            pred_file.write(
                json.dumps(
                    {
                        "prediction_id": prediction_id,
                        "timestamp": timestamp,
                        "model_version": model_version,
                        "estimated_price": float(predicted),
                    }
                )
                + "\n"
            )

            actual_file.write(
                json.dumps(
                    {
                        "prediction_id": prediction_id,
                        "actual_price": float(actual),
                    }
                )
                + "\n"
            )

    result = monitor_performance(log_dir, window_size=len(y_val))

    print(f"Champion model version: {model_version}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Monitoring status: {result['status']}")
    print(f"Metrics: {result['metrics']}")
    print(f"RMSE degradation: {result.get('rmse_degradation')}")
    print(f"Alert triggered: {result['alert']}")

    return result


if __name__ == "__main__":
    simulate()
