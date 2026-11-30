import mlflow.sklearn
import pandas as pd

model = mlflow.sklearn.load_model(
    "models:/HousePricesRegression@champion"
)

print("Champion loaded successfully!")