# House Prices -- MLOps Project

[![CI](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/ci.yml)
[![Build and publish
image](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/build-image.yml/badge.svg?branch=main)](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/build-image.yml)

## 1. Project Overview

This project implements an end-to-end MLOps solution for predicting
residential house sale prices using the Kaggle **House Prices --
Advanced Regression Techniques** dataset.

The project covers the main stages of the machine learning lifecycle:

-   Data understanding and exploratory data analysis.
-   Data preprocessing and feature engineering.
-   Model training and evaluation.
-   Experiment tracking and model management with MLflow.
-   API development with FastAPI.
-   Containerization and deployment with Docker Compose.
-   CI/CD automation with GitHub Actions.
-   Prediction performance monitoring and data drift detection.

## 2. Objective

Predict the sale price of residential properties using housing
characteristics.

-   **Target variable:** `SalePrice`
-   **Dataset:** House Prices -- Advanced Regression Techniques
-   **Platform:** Kaggle

Dataset:
https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

## 3. Repository Structure

``` text
house-price-mlops/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── configs/
├── reports/
├── src/
│   ├── analysis/
│   ├── api/
│   ├── data/
│   ├── deploy/
│   ├── evaluation/
│   ├── models/
│   ├── monitoring/
│   ├── pipeline/
│   ├── preprocessing/
│   ├── registry/
│   └── tracking/
├── tests/
├── models/
├── requirements.txt
├── requirements-docker.txt
├── pytest.ini
├── ruff.toml
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### Main directories

-   `data/raw/`: Original Kaggle datasets.
-   `data/processed/`: Processed datasets and intermediate outputs.
-   `docs/`: Project documentation, deployment procedures, architecture
    and operational guidance.
-   `notebooks/`: Exploratory analysis, preprocessing and modeling
    experiments.
-   `src/`: Reusable Python modules for data processing, modeling, API,
    registry and monitoring.
-   `src/monitoring/`: Prediction performance monitoring and drift
    monitoring.
-   `tests/`: Automated unit and integration tests.
-   `models/`: Saved model artifacts.
-   `reports/`: Generated analysis tables, figures and run comparisons.

## 4. Installation and Environment Setup

### Prerequisites

-   Python compatible with the pinned dependencies.
-   Git.
-   Jupyter Notebook or JupyterLab.
-   Docker Desktop with Docker Compose (for container deployment).

### Clone the repository

``` bash
git clone https://github.com/MoulayIkram/house-price-mlops.git
cd house-price-mlops
```

### Create a virtual environment

Windows:

``` powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Dataset Setup

Download the competition datasets from Kaggle:

-   `train.csv`
-   `test.csv`
-   `data_description.txt`

Place them in:

``` text
data/raw/
```

The raw datasets are excluded from Git through `.gitignore`.

The project centralizes dataset paths and CSV-reading rules in
`src/config.py`.

In particular, only the literal `NA` is interpreted as a missing value.
The category `None` must be preserved because it represents a valid
category in this dataset.

## 6. Running the Project

### Launch Jupyter

``` bash
jupyter notebook
```

The notebooks are organized around data understanding, EDA,
preprocessing and modeling.

### Run automated tests

From the repository root:

``` bash
python -m pytest -v
```

To run tests with coverage:

``` bash
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=75
```

### Run Ruff checks

``` bash
ruff check .
ruff format --check .
```

To automatically format Python files:

``` bash
ruff format .
```

## 7. Reproducibility

The project uses centralized configuration in `src/config.py`.

Important settings include:

-   Random seed: `42`.
-   Training/validation split: 80/20.
-   Cross-validation: 5 folds.
-   Dataset paths and CSV-reading configuration.

Preprocessing statistics are learned from training data and reused
during validation and prediction to avoid data leakage.

Model comparisons use a shared evaluation protocol.

See `docs/reproducibility.md` for instructions to reproduce the workflow
from a clean clone.

## 8. Evaluation

The project uses regression metrics including:

-   Mean Absolute Error (MAE).
-   Root Mean Squared Error (RMSE).
-   Coefficient of determination (R²).
-   RMSE on logarithmic house prices.

The logarithmic RMSE is an important evaluation metric because the
competition evaluates predictions using RMSLE.

### Champion model validation baseline

The registered champion model is `HousePricesRegression`, with the
`champion` alias.

The validation baseline used by performance monitoring is:

  Metric       Validation result
  ---------- -------------------
  MAE              14,572.44 USD
  RMSE             20,933.89 USD
  R²                     0.92066
  Log RMSE               0.12816

These values are the reference metrics for the champion model's
validation evaluation.

## 9. Analysis and experiment tracking

### Model analysis

Model analysis (errors, feature importance and seed stability) is
written in `reports/model_analysis/`:

``` bash
python -m src.analysis.run_analysis
```

### Experiment tracking

Replay candidate models under MLflow, compare runs and open the
interface:

``` bash
python -m src.tracking.run_experiments --models linear ridge random_forest --author <firstname>
python -m src.tracking.compare
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

See `docs/mlflow_procedure.md` for the conventions, the artifacts of
each run and how to reproduce a run.

### Machine learning pipeline

The pipeline prepares data, trains and evaluates models, checks
thresholds and tracks results:

``` bash
python -m src.pipeline all --author <firstname>
```

Settings are in `configs/pipeline.toml`.

### API

Start the API locally:

``` bash
uvicorn src.api.main:app --port 8000
```

The API provides health, model information, prediction and
prediction-journal functionality. Open the interactive API documentation
at:

``` text
http://localhost:8000/docs
```

See `docs/api.md` for endpoints, error codes and environment variables.

### Docker deployment

The Docker Compose deployment runs an MLflow registry service and the
FastAPI service:

``` bash
docker compose up -d --build
```

Check service status and logs:

``` bash
docker compose ps
docker compose logs --tail=40 api
```

The API documentation is available at `http://localhost:8000/docs`, and
the health endpoint is at `http://localhost:8000/health`.

The MLflow registry uses a persistent Docker named volume. On a new
deployment, the registry must be initialized with the registered model
and the `champion` alias before the API can serve predictions. Follow
the first-start and model-registration procedure in
`docs/deployment.md`.

To stop the services without deleting their persisted volumes:

``` bash
docker compose down
```

Do not add `-v` if the MLflow registry and API log volumes need to be
retained.

See `docs/deployment.md` for first start, model initialization, model
updates and restart procedures.

### CI/CD

The GitHub Actions workflows provide:

-   Pull-request CI checks for code quality, formatting, tests and
    coverage.
-   A build-and-publish workflow for the Docker image.

See `docs/ci_cd.md` for workflow triggers and deployment scope.

### Prediction performance monitoring

The performance monitoring module evaluates predictions for which actual
sale prices have subsequently been recorded.

It joins prediction and actual-price records using `prediction_id`, then
calculates:

-   MAE.
-   RMSE.
-   R² (when at least two matched observations are available).

The monitor evaluates a configurable recent window of matched
observations. Its default window is 100 records.

The alert is based on relative RMSE degradation against the champion
validation baseline:

-   **Reference RMSE:** 20,933.89 USD.
-   **Alert threshold:** 10% degradation above the reference RMSE.

The monitor can report `insufficient_data`, `healthy` or `alert`. This
is a prediction-performance check and is distinct from feature/data
drift detection.

Run the validation-dataset simulation:

``` bash
python -m src.monitoring.simulate
```

The simulation loads the champion model, generates predictions for the
validation split, writes temporary prediction/actual records under
`logs/monitoring_simulation/`, and evaluates them with the performance
monitor. Generated logs are local runtime data and should not be
committed.

**Recorded validation simulation result:**

  Metric                        Result
  -------------------- ---------------
  Validation samples               292
  MAE                    14,572.44 USD
  RMSE                   20,933.89 USD
  R²                           0.92066
  Monitoring status            healthy
  Alert triggered                   No

This simulation reproduces the validation baseline; it does not by
itself demonstrate degradation on live production data.

### Data drift monitoring

The project also includes data drift monitoring for recent API
predictions. For example:

``` bash
docker compose exec api python -m src.monitoring.drift_report --last 200
```

See `docs/monitoring.md` for drift metrics, thresholds and the reaction
procedure, as well as `docs/architecture.md` and
`docs/operations_guide.md`.

Monitoring (data drift on the recent predictions of the API):

```bash
docker compose exec api python -m src.monitoring.drift_report --last 200
```

See `docs/monitoring.md` (thresholds, reaction procedure), `docs/architecture.md` and `docs/operations_guide.md`.

## 10. Technology Stack

-   Python
-   pandas and NumPy
-   scikit-learn
-   Matplotlib and Seaborn
-   Jupyter
-   pytest and pytest-cov
-   Ruff
-   MLflow
-   FastAPI
-   Docker and Docker Compose
-   GitHub Actions

## 11. Project Contributors

This project is developed collaboratively as part of a software
engineering and MLOps academic project.

All significant implementation decisions, preprocessing choices,
evaluation results and operational procedures are documented in `docs/`.

------------------------------------------------------------------------

**Project status:** The project includes the model development and
evaluation workflow, MLflow experiment tracking and model registry,
FastAPI prediction service, Docker Compose deployment, GitHub Actions
CI/CD, and monitoring components for prediction performance and data
drift. The champion model has been loaded into the Docker MLflow
registry and an end-to-end API prediction has returned HTTP 200.
