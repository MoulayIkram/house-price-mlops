
from datetime import datetime, timezone
from functools import lru_cache

import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient

from src.api.schemas import HouseInput

from pathlib import Path
from src.config import PROJECT_ROOT

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"

MODEL_NAME = "HousePricesRegression"
MODEL_ALIAS = "champion"

app = FastAPI(title="House Prices Prediction API")


@lru_cache(maxsize=1)
def get_model():
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_registry_uri(MLFLOW_URI)

    client = MlflowClient()
    model_version = client.get_model_version_by_alias(
        MODEL_NAME, MODEL_ALIAS
    ).version

    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    )

    return model, str(model_version)


@app.post("/predict")
def predict(house: HouseInput):
    try:
        model, model_version = get_model()

        features = house.to_dataframe()

        # Match the exact feature order used during model training
        features = features.reindex(columns=model.feature_names_in_)
        prediction = float(model.predict(features)[0])

        return {
            "estimated_price": round(prediction, 2),
            "currency": "USD",
            "model_version": model_version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    except Exception as exc:
        raise HTTPException(
           status_code=503,
           detail="Prediction model is unavailable."
        ) from exc
