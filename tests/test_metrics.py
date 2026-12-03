import numpy as np
import pytest

from src.evaluation.metrics import evaluate

Y_TRUE = [100, 200, 300]
Y_PRED = [110, 190, 330]


def test_mae_by_hand():
    assert evaluate(Y_TRUE, Y_PRED)["mae"] == pytest.approx(50 / 3)


def test_rmse_by_hand():
    assert evaluate(Y_TRUE, Y_PRED)["rmse"] == pytest.approx(np.sqrt(1100 / 3))


def test_r2_by_hand():
    # SS_res = 100 + 100 + 900 = 1100 ; SS_tot = 10000 + 0 + 10000 = 20000
    assert evaluate(Y_TRUE, Y_PRED)["r2"] == pytest.approx(1 - 1100 / 20000)


def test_rmse_log_by_hand():
    errors = np.log([110, 190, 330]) - np.log([100, 200, 300])
    expected = np.sqrt(np.mean(errors**2))
    assert evaluate(Y_TRUE, Y_PRED)["rmse_log"] == pytest.approx(expected)


def test_perfect_prediction():
    result = evaluate(Y_TRUE, Y_TRUE)
    assert result["mae"] == 0
    assert result["rmse"] == 0
    assert result["r2"] == 1
    assert result["rmse_log"] == 0


def test_output_keys():
    assert set(evaluate(Y_TRUE, Y_PRED)) == {"mae", "rmse", "r2", "rmse_log"}


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="same shape"):
        evaluate([1, 2, 3], [1, 2])


def test_empty_input_raises():
    with pytest.raises(ValueError, match="empty"):
        evaluate([], [])


def test_non_positive_price_raises():
    with pytest.raises(ValueError, match="positive"):
        evaluate([100, 0], [100, 50])
