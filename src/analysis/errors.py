"""Error analysis of the candidate models on the validation set (Lot 7).

Every error is computed on real prices. The *log error* is
``log(prediction) - log(price)``: positive = the house is over-estimated,
negative = under-estimated. Its absolute value is what the RMSE-log measures.
"""

import numpy as np
import pandas as pd

from src.evaluation.cv import _predict_prices

QUALITY_BINS = [0, 4, 6, 8, 10]
QUALITY_LABELS = ["1-4", "5-6", "7-8", "9-10"]
PRICE_LABELS = ["Q1 (moins chers)", "Q2", "Q3", "Q4 (plus chers)"]


def collect_predictions(models, X_train, y_train, X_val, y_val):
    """Fit every model on the training set and return one row per validation house.

    ``models`` maps a name to an unfitted pipeline. The result has the columns
    ``Neighborhood``, ``OverallQual``, ``y_true`` and, for each model name,
    ``pred_<name>``, ``log_err_<name>`` and ``abs_err_<name>``.
    """
    table = X_val[["Neighborhood", "OverallQual"]].copy()
    table["y_true"] = np.asarray(y_val, dtype=float)

    for name, model in models.items():
        fitted = model.fit(X_train, y_train)
        prediction = _predict_prices(fitted, X_val)
        table[f"pred_{name}"] = prediction
        table[f"log_err_{name}"] = np.log(prediction) - np.log(table["y_true"])
        table[f"abs_err_{name}"] = (prediction - table["y_true"]).abs()
    return table


def add_groups(table):
    """Add the price bracket (quartiles of the real price) and the quality group."""
    table = table.copy()
    table["price_bracket"] = pd.qcut(table["y_true"], 4, labels=PRICE_LABELS)
    table["quality_group"] = pd.cut(
        table["OverallQual"], QUALITY_BINS, labels=QUALITY_LABELS
    )
    return table


def error_by_group(table, group_column, names, min_count=1):
    """MAE, RMSE-log and mean log error (bias) of each model, per group."""
    rows = []
    for group, part in table.groupby(group_column, observed=True):
        if len(part) < min_count:
            continue
        for name in names:
            rows.append(
                {
                    group_column: group,
                    "model": name,
                    "n": len(part),
                    "mae": part[f"abs_err_{name}"].mean(),
                    "rmse_log": float(np.sqrt((part[f"log_err_{name}"] ** 2).mean())),
                    "bias_log": part[f"log_err_{name}"].mean(),
                }
            )
    return pd.DataFrame(rows)


def top_errors(table, name, n=20):
    """The ``n`` houses with the largest absolute log error for one model."""
    ranked = table.assign(abs_log_err=table[f"log_err_{name}"].abs())
    ranked = ranked.sort_values("abs_log_err", ascending=False).head(n)
    columns = [
        "Neighborhood",
        "OverallQual",
        "y_true",
        f"pred_{name}",
        f"log_err_{name}",
        f"abs_err_{name}",
    ]
    return ranked[columns]


def common_top_errors(table, names, n=20):
    """Index of the houses that are in the top ``n`` errors of every model."""
    sets = [set(top_errors(table, name, n).index) for name in names]
    return sorted(set.intersection(*sets))
