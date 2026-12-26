"""Feature importance (Lot 7): impurity and permutation, compared with the EDA."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src import config
from src.evaluation.cv import _predict_prices
from src.evaluation.metrics import evaluate


def impurity_importance(fitted_model, X_sample):
    """Impurity-based importance of a fitted forest, one value per encoded column.

    ``fitted_model`` is a fitted ``build_candidate("random_forest")``. The names
    are the columns produced by the preprocessing steps (about 200 columns).
    """
    pipeline = fitted_model.regressor_
    names = list(pipeline[:-1].transform(X_sample.head(5)).columns)
    values = pipeline[-1].feature_importances_
    if len(names) != len(values):
        raise ValueError("Column names and importances have different lengths.")
    return pd.Series(values, index=names).sort_values(ascending=False)


def _neg_rmse_log(estimator, X, y):
    """Scorer: the higher the better, so the RMSE-log is negated."""
    return -evaluate(y, _predict_prices(estimator, X))["rmse_log"]


def permutation_importance_raw(
    fitted_model, X_val, y_val, n_repeats=5, random_state=config.RANDOM_STATE
):
    """Increase of the validation RMSE-log when one *raw* column is shuffled.

    The columns shuffled are the 79 original ones, so a categorical variable
    is one line (not one line per one-hot column). Computed on the validation
    set, with the whole pipeline.
    """
    result = permutation_importance(
        fitted_model,
        X_val,
        y_val,
        scoring=_neg_rmse_log,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        },
        index=X_val.columns,
    ).sort_values("importance_mean", ascending=False)


def compare_with_eda(permutation, df):
    """Rank of each variable by permutation vs by EDA (Spearman with the price).

    The EDA rank only exists for numeric columns (categorical columns have no
    Spearman correlation; their association is the eta-squared of notebook 03b).
    """
    numeric = df.drop(columns=[config.ID_COLUMN, config.TARGET]).select_dtypes("number")
    spearman = numeric.corrwith(df[config.TARGET], method="spearman").abs()

    table = permutation.copy()
    table["permutation_rank"] = np.arange(1, len(table) + 1)
    table["abs_spearman"] = spearman.reindex(table.index)
    table["eda_rank"] = table["abs_spearman"].rank(ascending=False)
    return table
