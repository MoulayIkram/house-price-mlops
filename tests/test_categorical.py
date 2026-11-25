import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from src import config
from src.preprocessing.categorical import CategoricalPreprocessor


def make_frame(n=40):
    """Small synthetic frame holding every column the transformer needs."""
    data = {}
    for column, mapping in config.ORDINAL_MAPS.items():
        levels = [level for level in mapping if level != config.NONE_LABEL]
        data[column] = [levels[i % len(levels)] for i in range(n)]
    for column in config.NOMINAL_COLUMNS:
        data.setdefault(column, [f"{column[:3]}{i % 3}" for i in range(n)])
    data["MSSubClass"] = [(20, 60, 120)[i % 3] for i in range(n)]
    data["MoSold"] = [i % 12 + 1 for i in range(n)]
    for column in config.DROP_COLUMNS:
        data[column] = ["x"] * n
    data["LotArea"] = np.arange(n) + 5000  # numeric column, passed through
    return pd.DataFrame(data)


@pytest.fixture
def frame():
    return make_frame()


@pytest.fixture
def messy_frame(frame):
    """Row 0: no basement, no garage... Row 1: real missing basement value."""
    for column in config.STRUCTURAL_NONE_COLUMNS + config.BASEMENT_CHECKED_COLUMNS:
        frame.loc[0, column] = np.nan
    frame.loc[1, "BsmtExposure"] = np.nan  # BsmtQual is present: real missing
    frame.loc[2, "Electrical"] = np.nan
    frame.loc[3, "MasVnrType"] = np.nan
    return frame


def test_config_ordinal_tables_are_consecutive_integers():
    for column, mapping in config.ORDINAL_MAPS.items():
        assert sorted(mapping.values()) == list(range(len(mapping))), column


def test_config_column_lists_do_not_overlap():
    ordinal = set(config.ORDINAL_MAPS)
    assert not ordinal & set(config.NOMINAL_COLUMNS)
    assert not set(config.DROP_COLUMNS) & (ordinal | set(config.NOMINAL_COLUMNS))


def test_output_has_no_missing_values(messy_frame):
    result = CategoricalPreprocessor().fit_transform(messy_frame)

    assert result.isna().sum().sum() == 0


def test_output_is_fully_numeric(messy_frame):
    result = CategoricalPreprocessor().fit_transform(messy_frame)

    assert all(pd.api.types.is_numeric_dtype(t) for t in result.dtypes)


def test_constant_columns_are_dropped(frame):
    result = CategoricalPreprocessor().fit_transform(frame)

    assert not set(config.DROP_COLUMNS) & set(result.columns)


def test_numeric_columns_pass_through(frame):
    result = CategoricalPreprocessor().fit_transform(frame)

    assert result["LotArea"].tolist() == frame["LotArea"].tolist()


def test_ordinal_encoding_uses_config_tables(frame):
    frame.loc[0, "KitchenQual"] = "Gd"
    frame.loc[1, "KitchenQual"] = "Ex"

    result = CategoricalPreprocessor().fit_transform(frame)

    assert result.loc[0, "KitchenQual"] == config.QUALITY_SCALE["Gd"]
    assert result.loc[1, "KitchenQual"] == config.QUALITY_SCALE["Ex"]


def test_structural_missing_becomes_none(messy_frame):
    result = CategoricalPreprocessor().fit_transform(messy_frame)

    assert result.loc[0, "BsmtQual"] == 0
    assert result.loc[0, "GarageFinish"] == 0
    assert result.loc[0, "Alley_None"] == 1


def test_real_missing_basement_value_uses_training_mode(messy_frame):
    expected = messy_frame["BsmtExposure"].mode()[0]

    result = CategoricalPreprocessor().fit_transform(messy_frame)

    assert (
        result.loc[1, "BsmtExposure"] == config.ORDINAL_MAPS["BsmtExposure"][expected]
    )
    assert result.loc[0, "BsmtExposure"] == 0  # no basement at all


def test_electrical_missing_uses_training_mode(messy_frame):
    mode = messy_frame["Electrical"].mode()[0]

    result = CategoricalPreprocessor().fit_transform(messy_frame)

    assert result.loc[2, f"Electrical_{mode}"] == 1


def test_masvnrtype_missing_becomes_none(messy_frame):
    result = CategoricalPreprocessor().fit_transform(messy_frame)

    assert result.loc[3, "MasVnrType_None"] == 1


def test_numeric_codes_are_treated_as_categories(frame):
    result = CategoricalPreprocessor().fit_transform(frame)

    assert "MSSubClass_20" in result.columns
    assert "MoSold_1" in result.columns


def test_rare_levels_are_grouped_into_other(frame):
    frame.loc[0, "SaleType"] = "rare"

    result = CategoricalPreprocessor(min_share=0.2).fit_transform(frame)

    assert result.loc[0, "SaleType_Other"] == 1
    assert "SaleType_rare" not in result.columns


def test_unknown_nominal_level_is_ignored(frame):
    preprocessor = CategoricalPreprocessor().fit(frame)
    new = frame.head(3).copy()
    new["MSZoning"] = "unseen"

    result = preprocessor.transform(new)

    zoning = [c for c in result.columns if c.startswith("MSZoning_")]
    assert result[zoning].sum().sum() == 0


def test_unknown_ordinal_level_raises(frame):
    preprocessor = CategoricalPreprocessor().fit(frame)
    new = frame.head(3).copy()
    new.loc[0, "KitchenQual"] = "ZZ"

    with pytest.raises(ValueError, match="KitchenQual"):
        preprocessor.transform(new)


def test_train_and_validation_columns_are_aligned(frame):
    train, validation = frame.iloc[:30].copy(), frame.iloc[30:].copy()
    validation["SaleType"] = "level_unseen_in_train"
    preprocessor = CategoricalPreprocessor().fit(train)

    train_out = preprocessor.transform(train)
    validation_out = preprocessor.transform(validation)

    assert list(train_out.columns) == list(validation_out.columns)
    assert validation_out.isna().sum().sum() == 0


def test_transform_is_idempotent_and_does_not_modify_input(messy_frame):
    preprocessor = CategoricalPreprocessor().fit(messy_frame)
    before = messy_frame.copy()

    first = preprocessor.transform(messy_frame)
    second = preprocessor.transform(messy_frame)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(messy_frame, before)


def test_feature_names_match_output_columns(frame):
    preprocessor = CategoricalPreprocessor().fit(frame)

    result = preprocessor.transform(frame)

    assert list(preprocessor.get_feature_names_out()) == list(result.columns)


def test_missing_required_column_raises(frame):
    with pytest.raises(ValueError, match="Missing required columns"):
        CategoricalPreprocessor().fit(frame.drop(columns=["Neighborhood"]))


def test_non_dataframe_input_raises(frame):
    with pytest.raises(TypeError):
        CategoricalPreprocessor().fit(frame.to_numpy())


def test_transform_before_fit_raises(frame):
    with pytest.raises(NotFittedError):
        CategoricalPreprocessor().transform(frame)


def test_column_without_any_value_raises(frame):
    frame["Electrical"] = np.nan

    with pytest.raises(ValueError, match="Electrical"):
        CategoricalPreprocessor().fit(frame)


def test_works_inside_a_sklearn_pipeline(frame):
    y = np.arange(len(frame), dtype=float)
    pipeline = make_pipeline(CategoricalPreprocessor(), LinearRegression())

    pipeline.fit(frame, y)

    assert pipeline.predict(frame).shape == (len(frame),)
    assert clone(CategoricalPreprocessor(min_share=0.05)).min_share == 0.05
