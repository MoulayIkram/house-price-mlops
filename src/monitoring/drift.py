"""Data drift measures and their verdicts.

Numeric variables: Population Stability Index (PSI) and Kolmogorov-Smirnov test.
Categorical variables: chi-square goodness-of-fit test.
The thresholds are in ``src/config.py`` (``DRIFT_*``).
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config

OK, WARNING, ALERT, INSUFFICIENT = "ok", "warning", "alert", "insufficient_data"
_SEVERITY = {OK: 0, WARNING: 1, ALERT: 2}
PSI_BINS = 5
EPSILON = 1e-4  # an empty bin must not give log(0)
MIN_EXPECTED_COUNT = 5  # chi-square rule of thumb


def worst(statuses):
    """The most severe of several verdicts."""
    return max(statuses, key=_SEVERITY.__getitem__, default=OK)


def status_from_psi(value):
    if value >= config.DRIFT_PSI_ALERT:
        return ALERT
    return WARNING if value >= config.DRIFT_PSI_WARNING else OK


def status_from_p_value(p_value):
    if p_value < config.DRIFT_P_ALERT:
        return ALERT
    return WARNING if p_value < config.DRIFT_P_WARNING else OK


def psi_from_proportions(reference, current):
    """PSI = sum((current - reference) * ln(current / reference)) over the bins."""
    ref = np.clip(np.asarray(reference, dtype=float), EPSILON, None)
    cur = np.clip(np.asarray(current, dtype=float), EPSILON, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(reference, current, bins=PSI_BINS):
    """PSI of a numeric variable. Bins are quantiles of the reference."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    ref_counts = np.bincount(
        np.searchsorted(inner, ref, side="right"), minlength=len(inner) + 1
    )
    cur_counts = np.bincount(
        np.searchsorted(inner, cur, side="right"), minlength=len(inner) + 1
    )
    return psi_from_proportions(ref_counts / len(ref), cur_counts / len(cur))


def ks_numeric(reference, current):
    """Two-sample Kolmogorov-Smirnov test: (statistic, p-value)."""
    result = stats.ks_2samp(np.asarray(reference, float), np.asarray(current, float))
    return float(result.statistic), float(result.pvalue)


def chi_square_categorical(reference, current):
    """Chi-square test of the current counts against the reference proportions.

    Levels too rare to be tested, and levels never seen in the reference, are
    grouped in one "other" level. A small constant keeps its expected count
    above zero, so that a brand new level is detected instead of crashing.
    """
    ref = pd.Series(reference).astype(str)
    cur = pd.Series(current).astype(str)
    ref_counts, cur_counts = ref.value_counts(), cur.value_counts()

    keep = [
        level
        for level, count in ref_counts.items()
        if count / len(ref) * len(cur) >= MIN_EXPECTED_COUNT
    ]
    observed = [int(cur_counts.get(level, 0)) for level in keep]
    smoothed = [ref_counts[level] + 0.5 for level in keep]
    observed.append(len(cur) - sum(observed))
    smoothed.append(len(ref) - sum(ref_counts[level] for level in keep) + 0.5)

    if len(observed) < 2:
        return 0.0, 1.0
    expected = np.array(smoothed) / sum(smoothed) * len(cur)
    result = stats.chisquare(observed, expected)
    return float(result.statistic), float(result.pvalue)


def numeric_feature_report(name, reference, current):
    psi = psi_numeric(reference, current)
    ks_statistic, ks_p = ks_numeric(reference, current)
    return {
        "feature": name,
        "kind": "numeric",
        "psi": round(psi, 4),
        "ks_statistic": round(ks_statistic, 4),
        "ks_p_value": ks_p,
        "status": worst([status_from_psi(psi), status_from_p_value(ks_p)]),
    }


def categorical_feature_report(name, reference, current):
    statistic, p_value = chi_square_categorical(reference, current)
    return {
        "feature": name,
        "kind": "categorical",
        "chi2_statistic": round(statistic, 4),
        "chi2_p_value": p_value,
        "status": status_from_p_value(p_value),
    }


def drift_report(reference, current):
    """Compare the recent inputs with the reference, variable by variable.

    ``reference`` and ``current`` are DataFrames with the monitored columns.
    Below ``DRIFT_MIN_WINDOW`` rows there is no verdict.
    """
    numeric = config.DRIFT_NUMERIC_FEATURES
    categorical = config.DRIFT_CATEGORICAL_FEATURES
    for label, frame in (("reference", reference), ("current data", current)):
        missing = [c for c in numeric + categorical if c not in frame.columns]
        if missing:
            raise ValueError(f"The {label} has no column {missing}.")

    report = {
        "n_reference": len(reference),
        "n_current": len(current),
        "thresholds": {
            "min_window": config.DRIFT_MIN_WINDOW,
            "psi_warning": config.DRIFT_PSI_WARNING,
            "psi_alert": config.DRIFT_PSI_ALERT,
            "p_warning": config.DRIFT_P_WARNING,
            "p_alert": config.DRIFT_P_ALERT,
        },
        "features": [],
    }
    if len(current) < config.DRIFT_MIN_WINDOW:
        report["status"] = INSUFFICIENT
        return report

    for name in numeric:
        report["features"].append(
            numeric_feature_report(name, reference[name], current[name].astype(float))
        )
    for name in categorical:
        report["features"].append(
            categorical_feature_report(name, reference[name], current[name])
        )
    report["status"] = worst([f["status"] for f in report["features"]])
    return report
