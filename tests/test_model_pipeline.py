
import numpy as np
import pytest

from src import config
from src.data.loader import load_data, remove_outliers
from src.data.split import split_data
from src.evaluation.metrics import evaluate
from src.models.pipeline import build_pipeline, save_pipeline, load_pipeline


@pytest.fixture(scope="module")
def trained_pipeline():
    df = remove_outliers(load_data(config.TRAIN_PATH))
    X_train, X_val, y_train, y_val = split_data(df)

    model = build_pipeline()
    model.fit(X_train, y_train)

    return model, X_train, X_val, y_val


def test_prediction_shape_and_missing_values(trained_pipeline):
    model, _, X_val, _ = trained_pipeline

    predictions = model.predict(X_val)

    assert predictions.shape == (len(X_val),)
    assert np.isfinite(predictions).all()


def test_serialization_preserves_predictions(trained_pipeline, tmp_path):
    model, _, X_val, _ = trained_pipeline

    original = model.predict(X_val)

    path = save_pipeline(model, tmp_path / "model.joblib")
    loaded = load_pipeline(path)

    restored = loaded.predict(X_val)

    np.testing.assert_allclose(original, restored, rtol=0, atol=1e-10)


def test_unseen_nominal_category(trained_pipeline):
    model, _, X_val, _ = trained_pipeline

    X_new = X_val.copy()
    column = config.NOMINAL_COLUMNS[0]
    X_new[column] = "__UNSEEN_CATEGORY__"

    predictions = model.predict(X_new)

    assert np.isfinite(predictions).all()


def test_missing_required_column_raises(trained_pipeline):
    model, _, X_val, _ = trained_pipeline

    X_invalid = X_val.drop(columns=["LotArea"])

    with pytest.raises(ValueError, match="Missing required columns"):
        model.predict(X_invalid)


def test_prediction_is_deterministic(trained_pipeline):
    model, _, X_val, _ = trained_pipeline

    first = model.predict(X_val)
    second = model.predict(X_val)

    np.testing.assert_array_equal(first, second)



def test_performance_non_regression(trained_pipeline):
    model, _, X_val, y_val = trained_pipeline

    predictions = model.predict(X_val)
    metrics = evaluate(y_val, predictions)

    # Baseline performance: RMSE ≈ 20,934 and log-RMSE ≈ 0.1282
    assert metrics["rmse"] < 21500
    assert metrics["rmse_log"] < 0.15

