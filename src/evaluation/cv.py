"""Cross-validation helpers shared by every model.

All models are compared with the same folds (``src.data.split.get_cv``) and the
same metrics (``src.evaluation.metrics.evaluate``), computed on real prices.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data.split import get_cv
from src.evaluation.metrics import evaluate


def _predict_prices(model, X):
    """Predict real prices; negative predictions are clipped to 1 dollar."""
    return np.clip(model.predict(X), 1, None)


def cross_validate_model(model, X, y):
    """Return one row of metrics per fold. ``model`` is cloned for each fold."""
    rows = []
    for train_index, val_index in get_cv().split(X):
        fold_model = clone(model).fit(X.iloc[train_index], y.iloc[train_index])
        predictions = _predict_prices(fold_model, X.iloc[val_index])
        rows.append(evaluate(y.iloc[val_index], predictions))
    return pd.DataFrame(rows)


def evaluate_on_validation(model, X_train, y_train, X_val, y_val):
    """Fit a clone of ``model`` on the training set and score the validation set."""
    fitted = clone(model).fit(X_train, y_train)
    return evaluate(y_val, _predict_prices(fitted, X_val))


def summarize(folds):
    """Mean of every metric over the folds, plus the spread of the log RMSE."""
    summary = {f"cv_{name}_mean": float(folds[name].mean()) for name in folds}
    summary["cv_rmse_log_std"] = float(folds["rmse_log"].std())
    return summary
