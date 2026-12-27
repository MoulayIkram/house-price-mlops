"""Simulate unchanged and drifted data to check the drift thresholds.

    python -m src.monitoring.drift_simulate

For each scenario, many windows of recent inputs are compared with a reference
taken from the same dataset (80 % of the houses). Unchanged windows must almost
never raise an alert; drifted windows must raise one.
"""

import numpy as np
import pandas as pd

from src import config
from src.data.loader import load_data, remove_outliers
from src.monitoring.drift import ALERT, OK, drift_report

REFERENCE_SHARE = 0.8
WINDOW_SIZES = (100, 200)


def _larger_houses(window, rng):
    window["GrLivArea"] = (window["GrLivArea"] * 1.20).round()
    return window


def _newer_houses(window, rng):
    window["YearBuilt"] = (window["YearBuilt"] + 10).clip(upper=2010)
    return window


def _better_quality(window, rng):
    window["OverallQual"] = (window["OverallQual"] + 1).clip(upper=10)
    return window


def _neighborhood_mix(window, rng):
    moved = rng.random(len(window)) < 0.4
    window.loc[moved, "Neighborhood"] = "NridgHt"
    return window


def _unit_error(window, rng):
    """A client sends square meters instead of square feet."""
    window["GrLivArea"] = (window["GrLivArea"] * 0.0929).round()
    return window


SCENARIOS = {
    "unchanged": lambda window, rng: window,
    "larger_houses": _larger_houses,
    "newer_houses": _newer_houses,
    "better_quality": _better_quality,
    "neighborhood_mix": _neighborhood_mix,
    "unit_error": _unit_error,
}


def load_monitoring_data():
    """The training dataset, limited to the monitored columns."""
    df = remove_outliers(load_data(config.TRAIN_PATH))
    columns = config.DRIFT_NUMERIC_FEATURES + config.DRIFT_CATEGORICAL_FEATURES
    return df[columns].reset_index(drop=True)


def simulate(data, scenario, window_size, repeats=200, seed=config.RANDOM_STATE):
    """Share of windows with an alert, and with a warning or worse."""
    transform = SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    n_reference = int(len(data) * REFERENCE_SHARE)

    alerts = warnings = 0
    for _ in range(repeats):
        order = rng.permutation(len(data))
        reference = data.iloc[order[:n_reference]]
        window = data.iloc[order[n_reference : n_reference + window_size]].copy()
        status = drift_report(reference, transform(window, rng))["status"]
        alerts += status == ALERT
        warnings += status != OK
    return {"alert_rate": alerts / repeats, "warning_or_worse_rate": warnings / repeats}


def calibration_table(data, repeats=200, seed=config.RANDOM_STATE):
    rows = []
    for scenario in SCENARIOS:
        for size in WINDOW_SIZES:
            rates = simulate(data, scenario, size, repeats, seed)
            rows.append({"scenario": scenario, "window": size, **rates})
    return pd.DataFrame(rows)


def main():  # pragma: no cover (command line entry point)
    table = calibration_table(load_monitoring_data())
    table["alert_rate"] = (table["alert_rate"] * 100).round(1).astype(str) + " %"
    table["warning_or_worse_rate"] = (table["warning_or_worse_rate"] * 100).round(
        1
    ).astype(str) + " %"
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
