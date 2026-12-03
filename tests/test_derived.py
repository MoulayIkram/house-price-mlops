import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.preprocessing.derived import DerivedFeatures


@pytest.fixture
def sample():
    return pd.DataFrame(
        {
            "TotalBsmtSF": [800.0, 0.0, np.nan],
            "1stFlrSF": [1000, 900, 1200],
            "2ndFlrSF": [500, 0, 300],
            "YearBuilt": [2000, 1950, 2008],
            "YearRemodAdd": [2000, 1990, 2008],
            "YrSold": [2008, 2009, 2008],
            "FullBath": [2, 1, 2],
            "HalfBath": [1, 0, 1],
            "BsmtFullBath": [1.0, 0.0, np.nan],
            "BsmtHalfBath": [0.0, 0.0, np.nan],
            "OpenPorchSF": [50, 0, 20],
            "EnclosedPorch": [0, 30, 0],
            "3SsnPorch": [0, 0, 10],
            "ScreenPorch": [0, 0, 5],
            "Fireplaces": [1, 0, 2],
        }
    )


def test_total_sf(sample):
    result = DerivedFeatures().fit_transform(sample)

    assert result["TotalSF"].tolist() == [2300, 900, 1500]


def test_ages(sample):
    result = DerivedFeatures().fit_transform(sample)

    assert result["HouseAge"].tolist() == [8, 59, 0]
    assert result["RemodAge"].tolist() == [8, 19, 0]


def test_age_is_never_negative(sample):
    sample.loc[0, "YearRemodAdd"] = 2010  # remodeled after the sale

    result = DerivedFeatures().fit_transform(sample)

    assert result.loc[0, "RemodAge"] == 0


def test_total_bath_counts_half_baths_as_half(sample):
    result = DerivedFeatures().fit_transform(sample)

    assert result["TotalBath"].tolist() == [3.5, 1.0, 2.5]


def test_total_porch_sf(sample):
    result = DerivedFeatures().fit_transform(sample)

    assert result["TotalPorchSF"].tolist() == [50, 30, 35]


def test_binary_indicators(sample):
    result = DerivedFeatures().fit_transform(sample)

    assert result["HasFireplace"].tolist() == [1, 0, 1]
    assert result["HasBasement"].tolist() == [1, 0, 0]
    assert result["IsRemodeled"].tolist() == [0, 1, 0]
    assert result["IsNew"].tolist() == [0, 0, 1]


def test_missing_basement_values_do_not_create_nan(sample):
    result = DerivedFeatures().fit_transform(sample)

    new = result[DerivedFeatures.NEW_FEATURES]
    assert new.isna().sum().sum() == 0


def test_input_is_not_modified(sample):
    original = sample.copy()

    DerivedFeatures().fit_transform(sample)

    pd.testing.assert_frame_equal(sample, original)


def test_missing_column_raises(sample):
    with pytest.raises(ValueError, match="Missing required columns"):
        DerivedFeatures().fit(sample.drop(columns=["YrSold"]))


def test_non_dataframe_raises(sample):
    with pytest.raises(TypeError):
        DerivedFeatures().fit([1, 2, 3])


def test_transform_before_fit_raises(sample):
    with pytest.raises(NotFittedError):
        DerivedFeatures().transform(sample)


def test_feature_names_match_output_columns(sample):
    transformer = DerivedFeatures()

    result = transformer.fit_transform(sample)

    assert list(transformer.get_feature_names_out()) == list(result.columns)
