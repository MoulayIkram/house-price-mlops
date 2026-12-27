# House Prices – MLOps Project

[![CI](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/ci.yml)
[![Build and publish image](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/build-image.yml/badge.svg?branch=main)](https://github.com/MoulayIkram/house-price-mlops/actions/workflows/build-image.yml)

## 1. Project Overview

This project aims to develop an end-to-end MLOps solution for predicting residential house sale prices using the Kaggle **House Prices – Advanced Regression Techniques** dataset.

The project covers the main stages of the machine learning lifecycle:

- Data understanding and exploratory data analysis.
- Data preprocessing and feature engineering.
- Model training and evaluation.
- Experiment tracking and model management.
- API development and deployment.
- Containerization and CI/CD.
- Model monitoring and drift detection.

## 2. Objective

Predict the sale price of residential properties using housing characteristics.

- **Target variable:** `SalePrice`
- **Dataset:** House Prices – Advanced Regression Techniques
- **Platform:** Kaggle

Dataset: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

## 3. Repository Structure

```text
house-price-mlops/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
├── configs/
├── reports/
├── src/
│   ├── config.py
│   ├── analysis/
│   ├── api/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── pipeline/
│   ├── preprocessing/
│   ├── registry/
│   └── tracking/
├── tests/
├── models/
├── requirements.txt
├── pytest.ini
├── ruff.toml
├── Dockerfile
├── docker-compose.yml
└── README.md
```
### Main directories

- `data/raw/`: Original Kaggle datasets.
- `data/processed/`: Processed datasets and intermediate outputs.
- `docs/`: Project documentation, data-quality decisions and experiment results.
- `notebooks/`: Exploratory analysis, preprocessing and modeling experiments.
- `src/`: Reusable Python modules.
- `tests/`: Automated unit and integration tests.
- `models/`: Saved model artifacts.
- `reports/`: Generated analysis tables and figures (`model_analysis/`) and run comparisons (`tracking/`).

## 4. Installation and Environment Setup

### Prerequisites

- Python compatible with the pinned dependencies.
- Git.
- Jupyter Notebook or JupyterLab.

### Clone the repository

```bash
git clone https://github.com/MoulayIkram/house-price-mlops.git
cd house-price-mlops
```

### Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Dataset Setup

Download the competition datasets from Kaggle:

- `train.csv`
- `test.csv`
- `data_description.txt`

Place them in:

```text
data/raw/
```

The raw datasets are excluded from Git through `.gitignore`.

The project centralizes dataset paths and CSV-reading rules in `src/config.py`.

In particular, only the literal `NA` is interpreted as a missing value. The category `None` must be preserved because it represents a valid category in this dataset.

## 6. Running the Project

### Launch Jupyter

```bash
jupyter notebook
```

The notebooks are organized around data understanding, EDA, preprocessing and modeling.

### Run automated tests

From the repository root:

```bash
python -m pytest -v
```

### Run Ruff checks

```bash
ruff check .
ruff format --check .
```

To automatically format Python files:

```bash
ruff format .
```

## 7. Reproducibility

The project uses centralized configuration in `src/config.py`.

Important settings include:

- Random seed: `42`.
- Training/validation split: 80/20.
- Cross-validation: 5 folds.
- Dataset paths and CSV-reading configuration.

Preprocessing statistics are learned from training data and reused during validation and prediction to avoid data leakage.

Model comparisons use a shared evaluation protocol.

## 8. Evaluation

The project uses regression metrics including:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Coefficient of determination (R²).
- RMSE on logarithmic house prices.

The logarithmic RMSE is an important evaluation metric because the competition evaluates predictions using RMSLE.

## 9. Analysis and experiment tracking

Model analysis (errors, feature importance, seed stability), written in `reports/model_analysis/`:

```bash
python -m src.analysis.run_analysis
```

Experiment tracking: replay the candidate models under MLflow, compare the runs, open the interface:

```bash
python -m src.tracking.run_experiments --models linear ridge random_forest --author <firstname>
python -m src.tracking.compare
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

See `docs/mlflow_procedure.md` for the conventions, the artifacts of each run and how to reproduce a run.

Pipeline (prepare, train, evaluate, check thresholds, track):

```bash
python -m src.pipeline all --author <firstname>
```

Settings are in `configs/pipeline.toml`. See `docs/reproducibility.md` to run it from a clean clone.

API (health, model info, prediction, prediction journal):

```bash
uvicorn src.api.main:app --port 8000
```

See `docs/api.md` for the endpoints, the error codes and the environment variables.

Docker deployment (MLflow registry and API):

```bash
docker compose up -d --build
python -m src.deploy.smoke_test
```

See `docs/deployment.md` for the first start, the model update and the restart procedures.

CI/CD: `ci.yml` checks the code on every pull request; `build-image.yml` builds the Docker image, runs the smoke test and publishes the image to `ghcr.io` when a pull request is merged into `main`. See `docs/ci_cd.md`.

Monitoring (data drift on the recent predictions of the API):

```bash
docker compose exec api python -m src.monitoring.drift_report --last 200
```

See `docs/monitoring.md` (thresholds, reaction procedure), `docs/architecture.md` and `docs/operations_guide.md`.

## 10. Technology Stack

- Python
- pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- Jupyter
- pytest
- Ruff
- MLflow
- FastAPI
- Docker
- GitHub Actions

## 11. Project Contributors

This project is developed collaboratively as part of a software engineering and MLOps academic project.

All significant implementation decisions, preprocessing choices and evaluation results are documented in `docs/`.

---

**Project status:** Model development and evaluation are in progress. Deployment and operational MLOps components are planned in subsequent stages.