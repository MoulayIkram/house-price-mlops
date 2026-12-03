import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.split import get_cv, split_data


@pytest.fixture
def df():
    n = 100
    return pd.DataFrame(
        {
            "Id": np.arange(1, n + 1),
            "LotArea": np.arange(n) * 100,
            "SalePrice": np.arange(n) * 1000 + 50000,
        }
    )


def test_split_sizes(df):
    X_train, X_val, y_train, y_val = split_data(df)

    assert len(X_val) == int(len(df) * config.TEST_SIZE)
    assert len(X_train) + len(X_val) == len(df)
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)


def test_split_is_reproducible(df):
    first = split_data(df)
    second = split_data(df)

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_different_seed_gives_different_split(df):
    first = split_data(df, random_state=1)
    second = split_data(df, random_state=2)

    assert not first[0].index.equals(second[0].index)


def test_no_overlap_between_train_and_validation(df):
    X_train, X_val, _, _ = split_data(df)

    assert set(X_train.index).isdisjoint(X_val.index)


def test_target_and_id_are_not_in_features(df):
    X_train, X_val, _, _ = split_data(df)

    for X in (X_train, X_val):
        assert config.TARGET not in X.columns
        assert config.ID_COLUMN not in X.columns


def test_missing_target_raises(df):
    with pytest.raises(ValueError, match="Target column"):
        split_data(df.drop(columns=["SalePrice"]))


def test_cv_has_expected_number_of_folds(df):
    folds = list(get_cv().split(df))

    assert len(folds) == config.CV_FOLDS


def test_cv_is_reproducible(df):
    first = [val.tolist() for _, val in get_cv().split(df)]
    second = [val.tolist() for _, val in get_cv().split(df)]

    assert first == second


def test_cv_validation_folds_cover_all_rows_once(df):
    val_indices = np.concatenate([val for _, val in get_cv().split(df)])

    assert sorted(val_indices.tolist()) == list(range(len(df)))
