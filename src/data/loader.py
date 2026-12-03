from pathlib import Path

import pandas as pd

from src import config


def load_data(path, require_target=True):
    """Read a raw CSV with the project rules, then validate it."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path, **config.READ_CSV_KWARGS)
    validate_data(df, require_target=require_target)

    return df


def validate_data(df, require_target=True):
    """Raise an explicit error if the DataFrame does not match the schema."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    numeric_ranges = dict(config.NUMERIC_RANGES)
    if require_target:
        numeric_ranges[config.TARGET] = config.TARGET_RANGE

    required = [config.ID_COLUMN, *numeric_ranges, *config.REQUIRED_TEXT_COLUMNS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[config.ID_COLUMN].duplicated().any():
        raise ValueError(f"Duplicate values in '{config.ID_COLUMN}'.")

    for column, (low, high) in numeric_ranges.items():
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(f"Column '{column}' must be numeric.")
        values = df[column].dropna()
        if ((values < low) | (values > high)).any():
            raise ValueError(f"Column '{column}' has values outside [{low}, {high}].")

    return df


def remove_outliers(df):
    """Drop partial sales of very large houses sold far below market value.

    Rule (decision journal D-07): GrLivArea > OUTLIER_MIN_AREA and
    SalePrice < OUTLIER_MAX_PRICE. Apply to the training file only,
    before the train/validation split. The input is not modified.
    """
    required = ["GrLivArea", config.TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    mask = (df["GrLivArea"] > config.OUTLIER_MIN_AREA) & (
        df[config.TARGET] < config.OUTLIER_MAX_PRICE
    )

    return df.loc[~mask].reset_index(drop=True)
