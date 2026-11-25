import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from src import config
from src.evaluation.cv import cross_validate_model, evaluate_on_validation, summarize


class ConstantModel(BaseEstimator, RegressorMixin):
    """Predicts the same price for every house."""

    def __init__(self, value=100.0):
        self.value = value

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


@pytest.fixture
def data():
    X = pd.DataFrame({"feature": np.arange(50)})
    y = pd.Series(np.full(50, 200.0))
    return X, y


def test_one_row_of_metrics_per_fold(data):
    X, y = data

    folds = cross_validate_model(ConstantModel(), X, y)

    assert len(folds) == config.CV_FOLDS
    assert list(folds.columns) == ["mae", "rmse", "r2", "rmse_log"]


def test_metrics_by_hand(data):
    # Every price is 200 and every prediction is 100 (calculated by hand):
    # MAE = 100, RMSE = 100, log RMSE = ln(200) - ln(100) = ln(2).
    X, y = data

    folds = cross_validate_model(ConstantModel(100.0), X, y)

    assert folds["mae"].tolist() == pytest.approx([100.0] * config.CV_FOLDS)
    assert folds["rmse"].tolist() == pytest.approx([100.0] * config.CV_FOLDS)
    assert folds["rmse_log"].tolist() == pytest.approx([np.log(2)] * config.CV_FOLDS)


def test_negative_predictions_are_clipped_to_one_dollar(data):
    # Prediction -5 becomes 1, so MAE = |200 - 1| = 199.
    X, y = data

    folds = cross_validate_model(ConstantModel(-5.0), X, y)

    assert folds["mae"].tolist() == pytest.approx([199.0] * config.CV_FOLDS)


def test_original_model_is_not_fitted(data):
    X, y = data
    model = ConstantModel()

    cross_validate_model(model, X, y)

    assert not hasattr(model, "fitted_")


def test_same_folds_for_every_call(data):
    X, y = data
    y = pd.Series(np.arange(1, 51, dtype=float))

    first = cross_validate_model(ConstantModel(25.0), X, y)
    second = cross_validate_model(ConstantModel(25.0), X, y)

    pd.testing.assert_frame_equal(first, second)


def test_evaluate_on_validation_by_hand(data):
    X, y = data

    scores = evaluate_on_validation(ConstantModel(100.0), X, y, X, y)

    assert scores["mae"] == pytest.approx(100.0)
    assert scores["rmse_log"] == pytest.approx(np.log(2))


def test_summarize_means_and_spread():
    folds = pd.DataFrame(
        {
            "mae": [1.0, 3.0],
            "rmse": [2.0, 4.0],
            "r2": [0.5, 0.7],
            "rmse_log": [0.1, 0.3],
        }
    )

    summary = summarize(folds)

    assert summary["cv_mae_mean"] == pytest.approx(2.0)
    assert summary["cv_rmse_log_mean"] == pytest.approx(0.2)
    assert summary["cv_rmse_log_std"] == pytest.approx(np.std([0.1, 0.3], ddof=1))
