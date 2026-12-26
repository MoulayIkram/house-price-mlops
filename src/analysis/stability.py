"""Stability of the validation scores when the split seed changes (Lot 7)."""

import pandas as pd

from src.data.split import split_data
from src.evaluation.cv import evaluate_on_validation


def seed_stability(df, builders, seeds):
    """One row per (seed, model) with the validation metrics.

    ``builders`` maps a name to a function ``seed -> unfitted pipeline``. The
    seed changes both the train/validation split and the model randomness.
    """
    rows = []
    for seed in seeds:
        X_train, X_val, y_train, y_val = split_data(df, random_state=seed)
        for name, build in builders.items():
            scores = evaluate_on_validation(build(seed), X_train, y_train, X_val, y_val)
            rows.append({"seed": seed, "model": name, **scores})
    return pd.DataFrame(rows)


def summarize_seeds(results):
    """Mean and standard deviation of each metric over the seeds, per model."""
    metrics = ["mae", "rmse", "r2", "rmse_log"]
    summary = results.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary
