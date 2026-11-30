import mlflow.sklearn
import numpy as np

from mlflow.tracking import MlflowClient
from src import config
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

model_name = "HousePricesRegression"

# Load models
champion = mlflow.sklearn.load_model(
    f"models:/{model_name}@champion"
)
weaker = mlflow.sklearn.load_model(
    f"models:/{model_name}/2"
)

# Load validation data
df = remove_outliers(load_data(config.TRAIN_PATH))
_, X_val, _, _ = split_data(df)

# Compare predictions
champion_predictions = champion.predict(X_val)
weaker_predictions = weaker.predict(X_val)

print("Champion loaded:", champion is not None)
print("Weaker model loaded:", weaker is not None)
print("Champion predictions:", champion_predictions[:5])
print("Weaker predictions:", weaker_predictions[:5])
print(
    "Predictions differ:",
    not np.allclose(champion_predictions, weaker_predictions)
)

# Verify alias
client = MlflowClient()
champion_version = client.get_model_version_by_alias(
    model_name, "champion"
).version

print("Champion alias points to version:", champion_version)
