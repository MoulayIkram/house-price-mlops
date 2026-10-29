# House Prices — MLOps Project

## Overview
This project aims to develop and deploy a machine learning solution to predict house sale prices using the Kaggle *House Prices — Advanced Regression Techniques* dataset.

The project covers the end-to-end MLOps lifecycle, including data preparation, exploratory data analysis, feature engineering, model training and evaluation, experiment tracking, model registry, API development, containerization, CI/CD, and monitoring.

## Objective
Predict the sale price of residential properties (`SalePrice`) using the available housing features.

## Dataset
- **Source:** Kaggle — House Prices: Advanced Regression Techniques
- **Target variable:** `SalePrice`
- **Data directory:** `data/raw/`
- **Dataset link:** [Kaggle Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

## Project Structure
```text
data/
  raw/
  processed/
notebooks/
src/
tests/
models/
requirements.txt
README.md
```

## Technology Stack
- Python
- pandas and NumPy
- scikit-learn
- MLflow
- FastAPI
- Docker
- GitHub Actions

*Additional tools and versions will be documented as the project evolves.*

## Evaluation
Models will be evaluated using regression metrics, including MAE, RMSE, and $R^2$. Cross-validation and a separate validation set will be used to support model selection and reduce overfitting.

## Reproducibility
The project will use a controlled Python environment, version control, automated tests, and documented experiment configurations.
