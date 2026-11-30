
from pathlib import Path

import joblib
import numpy as np

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from src.preprocessing.numerical import NumericalPreprocessor
from src.preprocessing.derived import DerivedFeatures
from src.preprocessing.categorical import CategoricalPreprocessor


def build_pipeline(estimator=None):
    """Build the complete preprocessing and regression pipeline."""

    if estimator is None:
        estimator = LinearRegression()

    regressor = make_pipeline(
        NumericalPreprocessor(),
        DerivedFeatures(),
        CategoricalPreprocessor(),
        estimator,
    )

    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def save_pipeline(model, path):
    """Serialize a fitted pipeline using joblib."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)

    return path


def load_pipeline(path):
    """Load a previously serialized pipeline."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    return joblib.load(path)
