"""Categorical preprocessing for the House Prices dataset.

Decisions D-10 to D-12 (docs/decision_log.md). Every table and column list comes
from ``src/config.py``: nothing is hardcoded here.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from src import config


class CategoricalPreprocessor(BaseEstimator, TransformerMixin):
    """Clean and encode the categorical columns of the House Prices dataset.

    Steps, in this order:

    1. fill missing values (structural NA -> "None", real missing -> training mode),
    2. cast the numeric codes (MSSubClass, MoSold) to text,
    3. group the levels below ``min_share`` of the training rows into "Other",
    4. drop the almost constant columns,
    5. encode the ordinal columns with the tables of ``config.ORDINAL_MAPS``,
    6. one-hot encode the nominal columns.

    Everything learned from data (modes, frequent levels, one-hot levels) is
    computed in ``fit`` on the training set only. The numeric columns are passed
    through unchanged.
    """

    REQUIRED_COLUMNS = sorted(
        set(
            config.STRUCTURAL_NONE_COLUMNS
            + config.BASEMENT_CHECKED_COLUMNS
            + config.MODE_FILLED_COLUMNS
            + config.NONE_FILLED_COLUMNS
            + list(config.ORDINAL_MAPS)
            + config.NOMINAL_COLUMNS
        )
    )

    def __init__(self, min_share=config.RARE_MIN_SHARE):
        self.min_share = min_share

    def fit(self, X, y=None):
        """Learn modes, frequent levels and one-hot levels from training data."""
        self._check_input(X)

        self.modes_ = {}
        for column in config.MODE_FILLED_COLUMNS + config.BASEMENT_CHECKED_COLUMNS:
            modes = X[column].mode()
            if modes.empty:
                raise ValueError(f"{column} has no valid training values.")
            self.modes_[column] = modes[0]

        prepared = self._cast_codes(self._fill_missing(X))
        self.frequent_levels_ = {}
        for column in config.RARE_GROUPED_COLUMNS:
            shares = prepared[column].value_counts(normalize=True)
            self.frequent_levels_[column] = set(shares[shares >= self.min_share].index)

        prepared = self._group_rare(prepared)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            prepared[config.NOMINAL_COLUMNS]
        )

        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.feature_names_out_ = np.array(self.transform(X).columns, dtype=object)
        return self

    def transform(self, X):
        """Apply the learned preprocessing. The input is never modified."""
        check_is_fitted(self, ["modes_", "frequent_levels_", "encoder_"])
        self._check_input(X)

        X = self._group_rare(self._cast_codes(self._fill_missing(X)))
        X = X.drop(columns=[c for c in config.DROP_COLUMNS if c in X.columns])
        X = self._encode_ordinal(X)

        one_hot = pd.DataFrame(
            self.encoder_.transform(X[config.NOMINAL_COLUMNS]),
            columns=self.encoder_.get_feature_names_out(config.NOMINAL_COLUMNS),
            index=X.index,
        )
        return pd.concat([X.drop(columns=config.NOMINAL_COLUMNS), one_hot], axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_

    def _fill_missing(self, X):
        X = X.copy()

        # Basement first: it needs BsmtQual before BsmtQual itself is filled.
        no_basement = X["BsmtQual"].isna()
        for column in config.BASEMENT_CHECKED_COLUMNS:
            missing = X[column].isna()
            X.loc[missing & no_basement, column] = config.NONE_LABEL
            X.loc[missing & ~no_basement, column] = self.modes_[column]

        for column in config.MODE_FILLED_COLUMNS:
            X[column] = X[column].fillna(self.modes_[column])
        for column in config.NONE_FILLED_COLUMNS + config.STRUCTURAL_NONE_COLUMNS:
            X[column] = X[column].fillna(config.NONE_LABEL)
        return X

    def _cast_codes(self, X):
        X = X.copy()
        X[config.CODE_COLUMNS] = X[config.CODE_COLUMNS].astype(str)
        return X

    def _group_rare(self, X):
        X = X.copy()
        for column in config.RARE_GROUPED_COLUMNS:
            frequent = self.frequent_levels_[column]
            X[column] = X[column].where(X[column].isin(frequent), config.OTHER_LABEL)
        return X

    def _encode_ordinal(self, X):
        X = X.copy()
        for column, mapping in config.ORDINAL_MAPS.items():
            codes = X[column].map(mapping)
            if codes.isna().any():
                unknown = sorted(X.loc[codes.isna(), column].astype(str).unique())
                raise ValueError(f"{column}: unknown or missing levels {unknown}.")
            X[column] = codes.astype(int)
        return X

    def _check_input(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        missing = [c for c in self.REQUIRED_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
