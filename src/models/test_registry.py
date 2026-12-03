import mlflow.sklearn

model = mlflow.sklearn.load_model("models:/HousePricesRegression@champion")

print("Champion loaded successfully!")
