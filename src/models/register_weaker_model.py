import mlflow
import mlflow.sklearn
import numpy as np

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src import config
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.models.pipeline import build_pipeline

# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")
mlflow.set_experiment("House Prices Regression")

client = MlflowClient()
model_name = "HousePricesRegression"

# Remember the current champion version
champion_before = client.get_model_version_by_alias(
    model_name, "champion"
).version

# Load and prepare data
df = remove_outliers(load_data(config.TRAIN_PATH))
X_train, X_val, y_train, y_val = split_data(df)

# Train deliberately weaker model
model = build_pipeline(
    estimator=DummyRegressor(strategy="mean")
)
model.fit(X_train, y_train)

predictions = model.predict(X_val)

# Calculate real validation metrics
metrics = {
    "validation_mae": mean_absolute_error(y_val, predictions),
    "validation_rmse": np.sqrt(mean_squared_error(y_val, predictions)),
    "validation_r2": r2_score(y_val, predictions),
    "validation_rmse_log": np.sqrt(
        mean_squared_error(np.log1p(y_val), np.log1p(predictions))
    ),
}

input_example = X_train.head(5)
signature = infer_signature(input_example, model.predict(input_example))

# Register second version
with mlflow.start_run(run_name="Dummy Regressor - Weaker Version") as run:
    mlflow.log_param("model_name", "Dummy Regressor")
    mlflow.log_param("strategy", "mean")
    mlflow.log_metrics(metrics)

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature,
        input_example=input_example,
        registered_model_name=model_name,
        serialization_format="cloudpickle",
    )

    version = model_info.registered_model_version

# Add version description
client.update_model_version(
    name=model_name,
    version=version,
    description="Deliberately weaker DummyRegressor baseline for registry testing.",
)

# Verify champion alias was not changed
champion_after = client.get_model_version_by_alias(
    model_name, "champion"
).version

print("Registered weaker version:", version)
print("Run ID:", run.info.run_id)
print("Validation metrics:", metrics)
print("Champion before:", champion_before)
print("Champion after:", champion_after)
print("Champion unchanged:", champion_before == champion_after)
