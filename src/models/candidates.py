"""The three candidate models, defined in one place (Lot 7).

Every notebook and script builds the models here, so that the hyperparameters
(``config.RIDGE_ALPHA``, ``config.RF_PARAMS``) and the seed are never copied.
"""

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src import config
from src.models.pipeline import build_pipeline
from src.preprocessing.categorical import CategoricalPreprocessor
from src.preprocessing.derived import DerivedFeatures
from src.preprocessing.numerical import NumericalPreprocessor

CANDIDATE_NAMES = ("linear", "ridge", "random_forest")

DISPLAY_NAMES = {
    "linear": "Régression linéaire",
    "ridge": "Ridge",
    "random_forest": "Random Forest",
}


def build_candidate(name, random_state=config.RANDOM_STATE):
    """Return an unfitted full pipeline (preprocessing + model, log1p target)."""
    if name == "linear":
        return build_pipeline(LinearRegression())
    if name == "ridge":
        # Same order as notebook 05b: the scaler comes after the encoders.
        scaled_ridge = make_pipeline(StandardScaler(), Ridge(alpha=config.RIDGE_ALPHA))
        return build_pipeline(scaled_ridge)
    if name == "random_forest":
        forest = RandomForestRegressor(random_state=random_state, **config.RF_PARAMS)
        return build_pipeline(forest)
    raise ValueError(f"Unknown model '{name}'. Choose from {CANDIDATE_NAMES}.")


def _drop_provisional(X):
    return X.drop(columns=config.PROVISIONAL_FEATURES)


def build_ridge_without_provisional():
    """Ridge without the provisional derived features (decision D-17 check)."""
    regressor = make_pipeline(
        NumericalPreprocessor(),
        DerivedFeatures(),
        FunctionTransformer(_drop_provisional),
        CategoricalPreprocessor(),
        StandardScaler(),
        Ridge(alpha=config.RIDGE_ALPHA),
    )
    return TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1
    )
