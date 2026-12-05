"""Targeted adjustments suggested by the error analysis (Lot 7).

Two ideas are tested over several seeds (never on one split only):

* blend: the Random Forest makes different errors from Ridge (it over-estimates
  the cheapest houses less than a linear model under-estimates them), so a
  weighted geometric mean of the two predictions may be more stable;
* drop the two provisional derived features (decision D-17).

Nothing is adopted here: the decision is taken with Ikram in the decision log.
"""

import numpy as np
import pandas as pd

from src.data.split import split_data
from src.evaluation.cv import _predict_prices
from src.evaluation.metrics import evaluate
from src.models.candidates import build_candidate, build_ridge_without_provisional


def blend_prices(pred_a, pred_b, weight_a):
    """Weighted geometric mean of two price predictions (= average in log space)."""
    if not 0 <= weight_a <= 1:
        raise ValueError("weight_a must be between 0 and 1.")
    log_blend = weight_a * np.log(pred_a) + (1 - weight_a) * np.log(pred_b)
    return np.exp(log_blend)


def adjustment_study(df, seeds, weights=(0.7, 0.85)):
    """Validation RMSE-log of each variant, one row per seed."""
    rows = []
    for seed in seeds:
        X_train, X_val, y_train, y_val = split_data(df, random_state=seed)
        ridge = _predict_prices(build_candidate("ridge").fit(X_train, y_train), X_val)
        forest = _predict_prices(
            build_candidate("random_forest", seed).fit(X_train, y_train), X_val
        )
        reduced = _predict_prices(
            build_ridge_without_provisional().fit(X_train, y_train), X_val
        )

        row = {
            "seed": seed,
            "ridge": evaluate(y_val, ridge)["rmse_log"],
            "ridge_without_provisional": evaluate(y_val, reduced)["rmse_log"],
        }
        for weight in weights:
            blend = blend_prices(ridge, forest, weight)
            row[f"blend_ridge_{weight}"] = evaluate(y_val, blend)["rmse_log"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("seed")


def compare_to_reference(study, reference="ridge"):
    """Mean difference to Ridge and number of seeds where the variant is better."""
    rows = []
    for column in study.columns.drop(reference):
        diff = study[column] - study[reference]
        rows.append(
            {
                "variant": column,
                "mean_rmse_log": study[column].mean(),
                "mean_diff_vs_ridge": diff.mean(),
                "seeds_better": int((diff < 0).sum()),
                "n_seeds": len(diff),
            }
        )
    return pd.DataFrame(rows)
