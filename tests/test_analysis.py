import numpy as np
import pandas as pd
import pytest

from src import config
from src.analysis.adjustments import (
    adjustment_study,
    blend_prices,
    compare_to_reference,
)
from src.analysis.errors import (
    add_groups,
    collect_predictions,
    common_top_errors,
    error_by_group,
    top_errors,
)
from src.analysis.importance import (
    compare_with_eda,
    impurity_importance,
    permutation_importance_raw,
)
from src.analysis.stability import seed_stability, summarize_seeds
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.models.candidates import CANDIDATE_NAMES, build_candidate


@pytest.fixture
def table():
    """Four houses, one model "m" with errors computed by hand."""
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    pred = np.array([110.0, 200.0, 270.0, 400.0])
    return pd.DataFrame(
        {
            "Neighborhood": ["A", "A", "B", "B"],
            "OverallQual": [3, 5, 7, 10],
            "y_true": y_true,
            "pred_m": pred,
            "log_err_m": np.log(pred) - np.log(y_true),
            "abs_err_m": np.abs(pred - y_true),
        }
    )


def test_error_by_group_mae_by_hand(table):
    result = error_by_group(table, "Neighborhood", ["m"]).set_index("Neighborhood")

    assert result.loc["A", "n"] == 2
    assert result.loc["A", "mae"] == pytest.approx(5.0)  # (10 + 0) / 2
    assert result.loc["B", "mae"] == pytest.approx(15.0)  # (30 + 0) / 2


def test_error_by_group_bias_sign(table):
    result = error_by_group(table, "Neighborhood", ["m"]).set_index("Neighborhood")

    assert result.loc["A", "bias_log"] > 0  # over-estimated on average
    assert result.loc["B", "bias_log"] < 0  # under-estimated on average


def test_error_by_group_min_count_hides_small_groups(table):
    result = error_by_group(table, "Neighborhood", ["m"], min_count=3)

    assert result.empty


def test_add_groups_makes_four_equal_price_brackets(table):
    grouped = add_groups(table)

    assert grouped["price_bracket"].value_counts().tolist() == [1, 1, 1, 1]
    assert list(grouped["quality_group"].astype(str)) == ["1-4", "5-6", "7-8", "9-10"]


def test_top_errors_sorted_by_absolute_log_error(table):
    top = top_errors(table, "m", n=2)

    assert list(top.index) == [2, 0]  # 300 -> 270 (-10 %) then 100 -> 110 (+10 %)
    assert len(top) == 2


def test_common_top_errors_is_the_intersection():
    table = pd.DataFrame(
        {
            "Neighborhood": list("ABCD"),
            "OverallQual": [5, 5, 5, 5],
            "y_true": [100.0] * 4,
            "pred_a": [150.0, 140.0, 100.0, 100.0],
            "pred_b": [150.0, 100.0, 140.0, 100.0],
        }
    )
    for name in ("a", "b"):
        table[f"log_err_{name}"] = np.log(table[f"pred_{name}"]) - np.log(100.0)
        table[f"abs_err_{name}"] = (table[f"pred_{name}"] - 100.0).abs()

    assert common_top_errors(table, ["a", "b"], n=2) == [0]


def test_blend_prices_by_hand():
    blend = blend_prices(np.array([100.0]), np.array([400.0]), 0.5)

    assert blend[0] == pytest.approx(200.0)  # geometric mean


def test_blend_prices_weight_one_returns_first():
    a, b = np.array([123.0, 456.0]), np.array([1.0, 2.0])

    np.testing.assert_allclose(blend_prices(a, b, 1.0), a)


def test_blend_prices_rejects_invalid_weight():
    with pytest.raises(ValueError):
        blend_prices(np.array([1.0]), np.array([1.0]), 1.5)


def test_build_candidate_unknown_name():
    with pytest.raises(ValueError):
        build_candidate("xgboost")


def test_candidates_are_unfitted_and_distinct():
    models = [build_candidate(name) for name in CANDIDATE_NAMES]

    assert len({id(model) for model in models}) == 3
    assert not hasattr(models[0], "regressor_")


# --- Tests with the real (fixture) data ---


@pytest.fixture(scope="module")
def real_data():
    df = remove_outliers(load_data(config.TRAIN_PATH))
    return df, *split_data(df)


@pytest.fixture(scope="module")
def fitted_forest(real_data):
    _, X_train, _, y_train, _ = real_data
    return build_candidate("random_forest").fit(X_train, y_train)


def test_collect_predictions_columns_and_positive_prices(real_data):
    _, X_train, X_val, y_train, y_val = real_data
    models = {"linear": build_candidate("linear")}

    table = collect_predictions(models, X_train, y_train, X_val, y_val)

    assert len(table) == len(X_val)
    for column in ("y_true", "pred_linear", "log_err_linear", "abs_err_linear"):
        assert column in table.columns
    assert (table["pred_linear"] > 0).all()


def test_impurity_importance_sums_to_one_and_is_sorted(real_data, fitted_forest):
    _, X_train, _, _, _ = real_data

    importance = impurity_importance(fitted_forest, X_train)

    assert importance.sum() == pytest.approx(1.0)
    assert importance.is_monotonic_decreasing
    assert "OverallQual" in importance.index[:3]


def test_permutation_importance_covers_every_raw_column(real_data):
    _, X_train, X_val, y_train, y_val = real_data
    model = build_candidate("linear").fit(X_train, y_train)

    result = permutation_importance_raw(model, X_val, y_val, n_repeats=1)

    assert set(result.index) == set(X_val.columns)
    assert result["importance_mean"].is_monotonic_decreasing
    assert "OverallQual" in result.index[:5]


def test_compare_with_eda_ranks(real_data):
    df, _, X_val, _, _ = real_data
    permutation = pd.DataFrame(
        {"importance_mean": [0.3, 0.2, 0.1], "importance_std": [0.0, 0.0, 0.0]},
        index=["OverallQual", "GrLivArea", "Neighborhood"],
    )

    table = compare_with_eda(permutation, df)

    assert list(table["permutation_rank"]) == [1, 2, 3]
    assert table.loc["OverallQual", "eda_rank"] < table.loc["GrLivArea", "eda_rank"]
    assert np.isnan(table.loc["Neighborhood", "eda_rank"])  # categorical


def test_seed_stability_is_reproducible(real_data):
    df, *_ = real_data
    builders = {"linear": lambda seed: build_candidate("linear", seed)}

    first = seed_stability(df, builders, [1, 2])
    second = seed_stability(df, builders, [1, 2])

    assert len(first) == 2
    pd.testing.assert_frame_equal(first, second)
    assert first["rmse_log"].nunique() == 2  # a different split gives another score


def test_summarize_seeds_mean_and_std_by_hand():
    results = pd.DataFrame(
        {
            "seed": [1, 2],
            "model": ["m", "m"],
            "mae": [10.0, 20.0],
            "rmse": [1.0, 3.0],
            "r2": [0.9, 0.9],
            "rmse_log": [0.1, 0.2],
        }
    )

    summary = summarize_seeds(results)

    assert summary.loc["m", "mae_mean"] == pytest.approx(15.0)
    assert summary.loc["m", "rmse_log_std"] == pytest.approx(np.std([0.1, 0.2], ddof=1))


def test_adjustment_study_and_summary(real_data):
    df, *_ = real_data

    study = adjustment_study(df, [42], weights=(0.85,))
    summary = compare_to_reference(study)

    assert list(study.columns) == [
        "ridge",
        "ridge_without_provisional",
        "blend_ridge_0.85",
    ]
    assert set(summary["variant"]) == {"ridge_without_provisional", "blend_ridge_0.85"}
    assert (summary["n_seeds"] == 1).all()
