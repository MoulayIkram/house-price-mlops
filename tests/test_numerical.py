import numpy as np
import pandas as pd
import pytest

from src.preprocessing.numerical import NumericalPreprocessor


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "Neighborhood": ["A", "A", "B", "B"],
            "LotFrontage": [60.0, np.nan, 80.0, np.nan],
            "GarageCars": [2, 0, 1, 0],
            "GarageYrBlt": [2000.0, np.nan, 1990.0, np.nan],
            "MasVnrArea": [100.0, np.nan, 50.0, 0.0],
            "PoolArea": [0, 0, 100, 0],
            "LotArea": [8000, 9000, 10000, 11000],
            "OpenPorchSF": [50, 0, 100, 20],
        }
    )


def test_imputation_removes_missing_values(sample_data):
    preprocessor = NumericalPreprocessor()

    result = preprocessor.fit_transform(sample_data)

    columns = [
        "LotFrontage",
        "GarageYrBlt",
        "MasVnrArea",
    ]

    assert result[columns].isna().sum().sum() == 0


def test_engineered_features(sample_data):
    preprocessor = NumericalPreprocessor()

    result = preprocessor.fit_transform(sample_data)

    assert result["HasGarage"].tolist() == [1, 0, 1, 0]
    assert result["HasPool"].tolist() == [0, 0, 1, 0]

    assert "LotArea_log" in result.columns
    assert "OpenPorchSF_log" in result.columns


def test_training_statistics_are_reused(sample_data):
    preprocessor = NumericalPreprocessor()

    preprocessor.fit(sample_data)

    original_median = preprocessor.global_lotfrontage_median_

    new_data = sample_data.copy()
    new_data["LotFrontage"] = np.nan

    preprocessor.transform(new_data)

    assert preprocessor.global_lotfrontage_median_ == original_median


def test_original_data_is_not_modified(sample_data):
    original = sample_data.copy(deep=True)

    preprocessor = NumericalPreprocessor()
    preprocessor.fit_transform(sample_data)

    pd.testing.assert_frame_equal(sample_data, original)


def test_negative_values_are_rejected(sample_data):
    sample_data.loc[0, "LotArea"] = -10

    preprocessor = NumericalPreprocessor()
    preprocessor.fit(sample_data)

    with pytest.raises(ValueError):
        preprocessor.transform(sample_data)


def test_unseen_neighborhood_uses_global_median(sample_data):
    preprocessor = NumericalPreprocessor().fit(sample_data)

    new_data = sample_data.copy()
    new_data["Neighborhood"] = "UNSEEN"
    new_data["LotFrontage"] = np.nan

    result = preprocessor.transform(new_data)

    assert (result["LotFrontage"] == preprocessor.global_lotfrontage_median_).all()
