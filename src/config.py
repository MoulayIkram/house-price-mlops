from pathlib import Path

RANDOM_STATE = 42          # the ONLY place the seed is defined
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