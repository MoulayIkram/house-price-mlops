from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class HouseInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
    )

    # Required client inputs
    OverallQual: int = Field(ge=1, le=10)
    GrLivArea: int = Field(gt=0, le=20_000)
    YearBuilt: int = Field(ge=1800, le=2026)
    Neighborhood: str = Field(min_length=1)

    # General information
    MSSubClass: int = 60
    MSZoning: str = "RL"
    LotFrontage: float | None = Field(default=65, ge=0)
    LotArea: int = Field(default=8450, ge=1, le=1_000_000)
    Street: str = "Pave"
    Alley: str | None = None
    LotShape: Literal["Reg", "IR1", "IR2", "IR3"] = "Reg"
    LandContour: str = "Lvl"
    Utilities: str = "AllPub"
    LotConfig: str = "Inside"
    LandSlope: Literal["Gtl", "Mod", "Sev"] = "Gtl"
    Condition1: str = "Norm"
    Condition2: str = "Norm"
    BldgType: str = "1Fam"
    HouseStyle: str = "2Story"
    OverallCond: int = Field(default=5, ge=1, le=10)
    YearRemodAdd: int = Field(default=2003, ge=1800, le=2026)

    # Exterior
    RoofStyle: str = "Gable"
    RoofMatl: str = "CompShg"
    Exterior1st: str = "VinylSd"
    Exterior2nd: str = "VinylSd"
    MasVnrType: str | None = "BrkFace"
    MasVnrArea: float | None = Field(default=196, ge=0)
    ExterQual: Literal["None", "Po", "Fa", "TA", "Gd", "Ex"] = "Gd"
    ExterCond: Literal["None", "Po", "Fa", "TA", "Gd", "Ex"] = "TA"
    Foundation: str = "PConc"

    # Basement
    BsmtQual: Literal["None", "Po", "Fa", "TA", "Gd", "Ex"] | None = "Gd"
    BsmtCond: Literal["None", "Po", "Fa", "TA", "Gd", "Ex"] | None = "TA"
    BsmtExposure: Literal["None", "No", "Mn", "Av", "Gd"] | None = "No"
    BsmtFinType1: Literal["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"] | None = (
        "GLQ"
    )
    BsmtFinSF1: float = Field(default=706, ge=0)
    BsmtFinType2: Literal["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"] | None = (
        "Unf"
    )
    BsmtFinSF2: float = Field(default=0, ge=0)
    BsmtUnfSF: float = Field(default=150, ge=0)
    TotalBsmtSF: float = Field(default=856, ge=0)

    # Utilities and interior
    Heating: str = "GasA"
    HeatingQC: Literal["Ex", "Gd", "TA", "Fa", "Po"] = "Ex"
    CentralAir: Literal["Y", "N"] = "Y"
    Electrical: str | None = "SBrkr"
    first_flr_sf: int = Field(default=856, ge=0, alias="1stFlrSF")
    second_flr_sf: int = Field(default=854, ge=0, alias="2ndFlrSF")
    LowQualFinSF: int = Field(default=0, ge=0)

    # Rooms and bathrooms
    BsmtFullBath: int = Field(default=1, ge=0)
    BsmtHalfBath: int = Field(default=0, ge=0)
    FullBath: int = Field(default=2, ge=0)
    HalfBath: int = Field(default=1, ge=0)
    BedroomAbvGr: int = Field(default=3, ge=0)
    KitchenAbvGr: int = Field(default=1, ge=0)
    KitchenQual: Literal["Ex", "Gd", "TA", "Fa"] = "Gd"
    TotRmsAbvGrd: int = Field(default=8, ge=1)
    Functional: Literal["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"] = (
        "Typ"
    )

    # Fireplace
    Fireplaces: int = Field(default=0, ge=0)
    FireplaceQu: Literal["None", "Po", "Fa", "TA", "Gd", "Ex"] | None = None

    # Garage
    GarageType: str | None = "Attchd"
    GarageYrBlt: float | None = 2003
    GarageFinish: Literal["None", "Unf", "RFn", "Fin"] | None = "RFn"
    GarageCars: int = Field(default=2, ge=0)
    GarageArea: int = Field(default=548, ge=0)
    GarageQual: Literal["None", "Po", "Fa", "TA", "Gd", "Ex"] | None = "TA"
    GarageCond: Literal["None", "Po", "Fa", "TA", "Gd", "Ex"] | None = "TA"
    PavedDrive: Literal["N", "P", "Y"] = "Y"

    # Outdoor features
    WoodDeckSF: int = Field(default=0, ge=0)
    OpenPorchSF: int = Field(default=61, ge=0)
    EnclosedPorch: int = Field(default=0, ge=0)
    three_ssn_porch: int = Field(default=0, ge=0, alias="3SsnPorch")
    ScreenPorch: int = Field(default=0, ge=0)
    PoolArea: int = Field(default=0, ge=0)
    PoolQC: str | None = None
    Fence: str | None = None
    MiscFeature: str | None = None
    MiscVal: int = Field(default=0, ge=0)

    # Sale information
    MoSold: int = Field(default=2, ge=1, le=12)
    YrSold: int = Field(default=2008, ge=2000, le=2026)
    SaleType: str = "WD"
    SaleCondition: str = "Normal"

    def to_dataframe(self) -> pd.DataFrame:
        """Convert validated input into the model's expected DataFrame."""
        return pd.DataFrame([self.model_dump(by_alias=True)])
