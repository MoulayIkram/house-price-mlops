import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src import config
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.models.pipeline import build_pipeline

# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")
mlflow.set_experiment("House Prices Regression")

client = MlflowClient()

# Load and prepare data
df = remove_outliers(load_data(config.TRAIN_PATH))
X_train, X_val, y_train, y_val = split_data(df)

# Train champion pipeline
model = build_pipeline()
model.fit(X_train, y_train)

# Signature and example
input_example = X_train.head(5)
predictions = model.predict(input_example)
signature = infer_signature(input_example, predictions)

with mlflow.start_run(run_name="Linear Regression Champion Registration") as run:
    mlflow.log_params(
        {
            "model_name": "Linear Regression",
            "target_transform": "log1p",
            "source_run_id": "7e6036d43eb34c01bb9d67e82e6ad636",
        }
    )

    mlflow.log_metrics(
        {
            "validation_rmse": 20933.8939,
            "validation_mae": 14572.4388,
            "validation_r2": 0.92066,
            "validation_rmse_log": 0.12816,
        }
    )

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature,
        input_example=input_example,
        registered_model_name="HousePricesRegression",
        serialization_format="cloudpickle",
    )

    print("Registered model:", model_info.model_uri)
    print("Run ID:", run.info.run_id)

# Set champion alias
client.set_registered_model_alias(
    "HousePricesRegression",
    "champion",
    "1",
)

print("Champion registered successfully!")
