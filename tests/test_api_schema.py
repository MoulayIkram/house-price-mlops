
import pytest
from pydantic import ValidationError

from src.api.schemas import HouseInput


def test_valid_house_input():
    house = HouseInput(
        OverallQual=7,
        GrLivArea=1710,
        YearBuilt=2003,
        Neighborhood="CollgCr",
    )

    df = house.to_dataframe()

    assert len(df) == 1
    assert len(df.columns) == 79
    assert "Id" not in df.columns
    assert "1stFlrSF" in df.columns
    assert "2ndFlrSF" in df.columns
    assert "3SsnPorch" in df.columns


def test_optional_fields_have_defaults():
    house = HouseInput(
        OverallQual=7,
        GrLivArea=1710,
        YearBuilt=2003,
        Neighborhood="CollgCr",
    )

    df = house.to_dataframe()

    assert df.loc[0, "GarageCars"] == 2
    assert df.loc[0, "LotArea"] == 8450


def test_invalid_quality_is_rejected():
    with pytest.raises(ValidationError):
        HouseInput(
            OverallQual=15,
            GrLivArea=1710,
            YearBuilt=2003,
            Neighborhood="CollgCr",
        )


def test_missing_required_field_is_rejected():
    with pytest.raises(ValidationError):
        HouseInput(
            GrLivArea=1710,
            YearBuilt=2003,
            Neighborhood="CollgCr",
        )


def test_negative_surface_is_rejected():
    with pytest.raises(ValidationError):
        HouseInput(
            OverallQual=7,
            GrLivArea=1710,
            YearBuilt=2003,
            Neighborhood="CollgCr",
            LotArea=-100,
        )


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError):
        HouseInput(
            OverallQual=7,
            GrLivArea=1710,
            YearBuilt=2003,
            Neighborhood="CollgCr",
            UnknownFeature=123,
        )
