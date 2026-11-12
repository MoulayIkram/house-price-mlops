
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class NumericalPreprocessor(BaseEstimator, TransformerMixin):
    """
    Numerical preprocessing and feature engineering for the House Prices dataset.

    Learned statistics are calculated during fit() and reused during transform()
    to prevent data leakage.
    """

    REQUIRED_COLUMNS = [
        "Neighborhood",
        "LotFrontage",
        "GarageCars",
        "GarageYrBlt",
        "MasVnrArea",
        "PoolArea",
        "LotArea",
        "OpenPorchSF",
    ]

    NEW_FEATURES = ["HasGarage", "HasPool", "LotArea_log", "OpenPorchSF_log"]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_in_")
        return np.array(list(self.feature_names_in_) + self.NEW_FEATURES, dtype=object)

    def fit(self, X, y=None):
        """Learn imputation statistics from training data only."""

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        self._check_columns(X)

        # LotFrontage: neighborhood medians
        self.neighborhood_medians_ = (
            X.groupby("Neighborhood")["LotFrontage"].median()
        )

        self.global_lotfrontage_median_ = X["LotFrontage"].median()

        if pd.isna(self.global_lotfrontage_median_):
            raise ValueError("LotFrontage has no valid training values.")

        # GarageYrBlt: median among houses with a garage
        has_garage = X["GarageCars"] > 0

        self.garage_year_median_ = X.loc[
            has_garage, "GarageYrBlt"
        ].median()

        if pd.isna(self.garage_year_median_):
            raise ValueError(
                "No valid GarageYrBlt values found for houses with a garage."
            )

        self.feature_names_in_ = np.array(X.columns, dtype=object)

        return self

    def transform(self, X):
        """Apply learned preprocessing and feature engineering."""

        check_is_fitted(
            self,
            [
                "neighborhood_medians_",
                "global_lotfrontage_median_",
                "garage_year_median_",
            ],
        )

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        self._check_columns(X)

        X = X.copy()

        # 1. LotFrontage imputation by neighborhood
        X["LotFrontage"] = X["LotFrontage"].fillna(
            X["Neighborhood"].map(self.neighborhood_medians_)
        )

        X["LotFrontage"] = X["LotFrontage"].fillna(
            self.global_lotfrontage_median_
        )

        # 2. Garage presence feature
        X["HasGarage"] = (X["GarageCars"] > 0).astype(int)

        # 3. GarageYrBlt imputation
        X["GarageYrBlt"] = X["GarageYrBlt"].fillna(
            self.garage_year_median_
        )

        # 4. MasVnrArea imputation (provisional decision)
        X["MasVnrArea"] = X["MasVnrArea"].fillna(0)

        # 5. Pool presence feature
        X["HasPool"] = (X["PoolArea"] > 0).astype(int)

        # 6. Logarithmic transformations
        for column in ["LotArea", "OpenPorchSF"]:
            if (X[column].dropna() < 0).any():
                raise ValueError(
                    f"{column} contains negative values; log1p is not valid."
                )

        X["LotArea_log"] = np.log1p(X["LotArea"])
        X["OpenPorchSF_log"] = np.log1p(X["OpenPorchSF"])

        return X

    def _check_columns(self, X):
        """Ensure that all required input columns are available."""

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in X.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )
