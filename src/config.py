import os
from pathlib import Path

RANDOM_STATE = 42  # the ONLY place the seed is defined
TEST_SIZE = 0.2
CV_FOLDS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "raw" / "test.csv"

TARGET = "SalePrice"
ID_COLUMN = "Id"

# pandas converts both "NA" and "None" to NaN by default. In this dataset
# "None" is a real category (MasVnrType = "None"), so only "NA" is missing.
READ_CSV_KWARGS = {"keep_default_na": False, "na_values": ["NA"]}

# --- Data validation schema ---
NUMERIC_RANGES = {
    "OverallQual": (1, 10),
    "LotArea": (1, 1_000_000),
    "GrLivArea": (1, 20_000),
    "YearBuilt": (1800, 2026),
    "YrSold": (2000, 2026),
}
TARGET_RANGE = (1, 10_000_000)
REQUIRED_TEXT_COLUMNS = ["Neighborhood"]

# --- Outlier rule (decision journal D-07) ---
# Partial sales of very large houses sold far below market value.
OUTLIER_MIN_AREA = 4000  # GrLivArea strictly above (sq ft)
OUTLIER_MAX_PRICE = 300_000  # SalePrice strictly below
# --- Categorical preprocessing (decisions D-10 to D-12) ---
NONE_LABEL = "None"  # a feature that does not exist (house without garage, ...)
OTHER_LABEL = "Other"  # rare levels grouped together
RARE_MIN_SHARE = 0.01  # levels below 1 % of the training rows are grouped

# Almost constant columns (main level above 95 %): removed.
DROP_COLUMNS = [
    "Street",
    "Utilities",
    "PoolQC",
    "MiscFeature",
    "Heating",
    "RoofMatl",
    "Condition2",
]

# NA means "feature does not exist" for these columns (see data_description.txt).
STRUCTURAL_NONE_COLUMNS = [
    "Alley",
    "Fence",
    "BsmtQual",
    "BsmtCond",
    "BsmtFinType1",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
]
# NA means "no basement" only when BsmtQual is also missing; otherwise it is
# a real missing value (one row each) filled with the training mode.
BASEMENT_CHECKED_COLUMNS = ["BsmtExposure", "BsmtFinType2"]
MODE_FILLED_COLUMNS = ["Electrical"]  # one real missing value
NONE_FILLED_COLUMNS = ["MasVnrType"]  # 8 missing values, same rows as MasVnrArea

# One ordinal table per scale (higher number = better / more).
QUALITY_SCALE = {NONE_LABEL: 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
BSMT_FINISH_SCALE = {
    NONE_LABEL: 0,
    "Unf": 1,
    "LwQ": 2,
    "Rec": 3,
    "BLQ": 4,
    "ALQ": 5,
    "GLQ": 6,
}
ORDINAL_MAPS = {
    "ExterQual": QUALITY_SCALE,
    "ExterCond": QUALITY_SCALE,
    "HeatingQC": QUALITY_SCALE,
    "KitchenQual": QUALITY_SCALE,
    "BsmtQual": QUALITY_SCALE,
    "BsmtCond": QUALITY_SCALE,
    "FireplaceQu": QUALITY_SCALE,
    "GarageQual": QUALITY_SCALE,
    "GarageCond": QUALITY_SCALE,
    "BsmtExposure": {NONE_LABEL: 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1": BSMT_FINISH_SCALE,
    "BsmtFinType2": BSMT_FINISH_SCALE,
    "GarageFinish": {NONE_LABEL: 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "LotShape": {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope": {"Gtl": 0, "Mod": 1, "Sev": 2},
    "PavedDrive": {"N": 0, "P": 1, "Y": 2},
    "Functional": {
        "Sal": 0,
        "Sev": 1,
        "Maj2": 2,
        "Maj1": 3,
        "Mod": 4,
        "Min2": 5,
        "Min1": 6,
        "Typ": 7,
    },
    "CentralAir": {"N": 0, "Y": 1},
}

# Levels below RARE_MIN_SHARE are grouped into OTHER_LABEL for these columns.
RARE_GROUPED_COLUMNS = [
    "Electrical",
    "RoofStyle",
    "Foundation",
    "HouseStyle",
    "SaleCondition",
    "SaleType",
    "Condition1",
    "Exterior1st",
    "Exterior2nd",
    "MSSubClass",
]

# One-hot encoded columns (MSSubClass and MoSold are numbers used as codes).
NOMINAL_COLUMNS = [
    "Alley",
    "Fence",
    "MasVnrType",
    "GarageType",
    "Electrical",
    "LandContour",
    "BldgType",
    "MSZoning",
    "LotConfig",
    "RoofStyle",
    "Foundation",
    "HouseStyle",
    "SaleCondition",
    "SaleType",
    "Condition1",
    "Exterior1st",
    "Exterior2nd",
    "Neighborhood",
    "MSSubClass",
    "MoSold",
]
CODE_COLUMNS = ["MSSubClass", "MoSold"]  # numeric codes treated as categories

# --- Candidate models (decision D-16) ---
RIDGE_ALPHA = 173.2  # chosen by cross-validation only (notebook 05b)
RF_PARAMS = {
    "n_estimators": 300,
    "max_features": 0.7,
    "min_samples_leaf": 2,
    "n_jobs": -1,
}  # random_state is added by src/models/candidates.py (central seed)
STABILITY_SEEDS = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]  # seeds used to check stability

# --- Reports and experiment tracking ---
REPORTS_DIR = PROJECT_ROOT / "reports"
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)
MLFLOW_EXPERIMENT = "House Prices Regression"
PROVISIONAL_FEATURES = ["HasBasement", "IsRemodeled"]  # decision D-17: to reassess


# --- Monitoring: data drift ---
# Only the fields every client must send are monitored: the other fields of the
# API are filled with default values, which would look like a drift.
DRIFT_NUMERIC_FEATURES = ["GrLivArea", "YearBuilt"]
DRIFT_CATEGORICAL_FEATURES = ["OverallQual", "Neighborhood"]  # OverallQual: 10 levels
DRIFT_MIN_WINDOW = 100  # fewer recent predictions: no verdict
DRIFT_PSI_WARNING = 0.10
DRIFT_PSI_ALERT = 0.25
DRIFT_P_WARNING = 0.01  # Kolmogorov-Smirnov and chi-square p-values
DRIFT_P_ALERT = 0.001
