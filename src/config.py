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