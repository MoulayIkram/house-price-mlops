import pandas as pd
import pytest

from src.data.loader import load_data, remove_outliers, validate_data


@pytest.fixture
def valid_df():
    return pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "OverallQual": [5, 7, 6],
            "LotArea": [8000, 9500, 11000],
            "GrLivArea": [1200, 1500, 1800],
            "YearBuilt": [1990, 2000, 1975],
            "YrSold": [2008, 2009, 2010],
            "Neighborhood": ["NAmes", "CollgCr", "Edwards"],
            "SalePrice": [150000, 200000, 175000],
        }
    )


def test_valid_dataframe_passes(valid_df):
    assert validate_data(valid_df) is valid_df


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "nope.csv")


def test_missing_column_raises(valid_df):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(valid_df.drop(columns=["LotArea"]))


def test_wrong_type_raises(valid_df):
    valid_df["LotArea"] = ["a", "b", "c"]
    with pytest.raises(TypeError):
        validate_data(valid_df)


def test_out_of_range_raises(valid_df):
    valid_df.loc[0, "OverallQual"] = 11
    with pytest.raises(ValueError, match="outside"):
        validate_data(valid_df)


def test_duplicate_id_raises(valid_df):
    valid_df.loc[1, "Id"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        validate_data(valid_df)


def test_target_not_required_for_test_set(valid_df):
    validate_data(valid_df.drop(columns=["SalePrice"]), require_target=False)


def test_load_data_reads_none_and_na_correctly(valid_df, tmp_path):
    valid_df["MasVnrType"] = ["None", "NA", "BrkFace"]
    path = tmp_path / "mini.csv"
    valid_df.to_csv(path, index=False)

    df = load_data(path)

    assert df.loc[0, "MasVnrType"] == "None"
    assert df["MasVnrType"].isna().sum() == 1


def test_remove_outliers_drops_cheap_large_house(valid_df):
    valid_df.loc[0, ["GrLivArea", "SalePrice"]] = [5000, 150_000]

    result = remove_outliers(valid_df)

    assert len(result) == 2
    assert 1 not in result["Id"].tolist()
    assert result.index.tolist() == [0, 1]


def test_remove_outliers_keeps_expensive_large_house(valid_df):
    valid_df.loc[0, ["GrLivArea", "SalePrice"]] = [5000, 700_000]

    assert len(remove_outliers(valid_df)) == 3


def test_remove_outliers_keeps_normal_houses(valid_df):
    assert len(remove_outliers(valid_df)) == 3


def test_remove_outliers_boundaries_are_strict(valid_df):
    valid_df.loc[0, ["GrLivArea", "SalePrice"]] = [4000, 150_000]  # area not > 4000
    valid_df.loc[1, ["GrLivArea", "SalePrice"]] = [5000, 300_000]  # price not < 300000

    assert len(remove_outliers(valid_df)) == 3


def test_remove_outliers_does_not_modify_input(valid_df):
    valid_df.loc[0, ["GrLivArea", "SalePrice"]] = [5000, 150_000]
    original = valid_df.copy()

    remove_outliers(valid_df)

    pd.testing.assert_frame_equal(valid_df, original)


def test_remove_outliers_missing_column_raises(valid_df):
    with pytest.raises(ValueError, match="Missing required columns"):
        remove_outliers(valid_df.drop(columns=["GrLivArea"]))


def test_remove_outliers_on_real_data_removes_exactly_two():
    from src import config

    df = load_data(config.TRAIN_PATH)

    kept = remove_outliers(df)

    removed = sorted(set(df["Id"]) - set(kept["Id"]))
    assert removed == [524, 1299]
