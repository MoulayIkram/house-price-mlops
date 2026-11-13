import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(y_true, y_pred):
    """Return the standard metrics. Both inputs are in real prices (dollars)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    if len(y_true) == 0:
        raise ValueError("Inputs must not be empty.")
    if (y_true <= 0).any() or (y_pred <= 0).any():
        raise ValueError("Prices must be strictly positive to compute the log RMSE.")

    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "rmse_log": float(
            np.sqrt(mean_squared_error(np.log(y_true), np.log(y_pred)))
        ),
    }