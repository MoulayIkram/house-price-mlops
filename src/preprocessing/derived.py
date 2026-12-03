from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class DerivedFeatures(BaseEstimator, TransformerMixin):
    """Create the derived variables. Stateless: nothing is learned from data."""

    REQUIRED_COLUMNS: ClassVar[list[str]] = [
        "TotalBsmtSF",
        "1stFlrSF",
        "2ndFlrSF",
        "YearBuilt",
        "YearRemodAdd",
        "YrSold",
        "FullBath",
        "HalfBath",
        "BsmtFullBath",
        "BsmtHalfBath",
        "OpenPorchSF",
        "EnclosedPorch",
        "3SsnPorch",
        "ScreenPorch",
        "Fireplaces",
    ]

    NEW_FEATURES: ClassVar[list[str]] = [
        "TotalSF",
        "HouseAge",
        "RemodAge",
        "TotalBath",
        "TotalPorchSF",
        "HasFireplace",
        "HasBasement",
        "IsRemodeled",
        "IsNew",
    ]

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        self._check_columns(X)
        self.feature_names_in_ = np.array(X.columns, dtype=object)

        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_in_")

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        self._check_columns(X)

        X = X.copy()

        # Basement columns are NaN when there is no basement -> 0
        bsmt_sf = X["TotalBsmtSF"].fillna(0)
        bsmt_full = X["BsmtFullBath"].fillna(0)
        bsmt_half = X["BsmtHalfBath"].fillna(0)

        X["TotalSF"] = bsmt_sf + X["1stFlrSF"] + X["2ndFlrSF"]

        # clip(lower=0): one house is remodeled after its sale year
        X["HouseAge"] = (X["YrSold"] - X["YearBuilt"]).clip(lower=0)
        X["RemodAge"] = (X["YrSold"] - X["YearRemodAdd"]).clip(lower=0)

        X["TotalBath"] = (
            X["FullBath"] + 0.5 * X["HalfBath"] + bsmt_full + 0.5 * bsmt_half
        )

        X["TotalPorchSF"] = (
            X["OpenPorchSF"] + X["EnclosedPorch"] + X["3SsnPorch"] + X["ScreenPorch"]
        )

        X["HasFireplace"] = (X["Fireplaces"] > 0).astype(int)
        X["HasBasement"] = (bsmt_sf > 0).astype(int)
        X["IsRemodeled"] = (X["YearRemodAdd"] != X["YearBuilt"]).astype(int)
        X["IsNew"] = (X["YrSold"] == X["YearBuilt"]).astype(int)

        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")

        return np.array(
            list(self.feature_names_in_) + self.NEW_FEATURES,
            dtype=object,
        )

    def _check_columns(self, X):
        missing = [c for c in self.REQUIRED_COLUMNS if c not in X.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")
