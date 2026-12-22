"""
config.py
Project configuration for Walmart Sales Forecasting ML
"""

from pathlib import Path


# ==========================
# Project Root Directory
# ==========================

BASE_DIR = Path(__file__).resolve().parent


# ==========================
# Data Paths
# ==========================

DATA_DIR = BASE_DIR / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"


RAW_DATA_FILE = RAW_DATA_DIR / "walmart_stores_sales.csv"


PROCESSED_DATA_FILE = (
    PROCESSED_DATA_DIR /
    "walmart_processed.csv"
)


FEATURE_DATA_FILE = (
    PROCESSED_DATA_DIR /
    "walmart_features.csv"
)


# ==========================
# Model Paths
# ==========================

MODEL_DIR = BASE_DIR / "models"


MODEL_FILE = (
    MODEL_DIR /
    "walmart_best_model.pkl"
)


# ==========================
# Reports Paths
# ==========================

REPORT_DIR = BASE_DIR / "reports"

FIGURE_DIR = (
    REPORT_DIR /
    "figures"
)


FORECAST_FILE = (
    REPORT_DIR /
    "forecast.csv"
)


RESULT_FILE = (
    REPORT_DIR /
    "model_results.csv"
)


# ==========================
# Machine Learning Settings
# ==========================

RANDOM_STATE = 42

TEST_SIZE = 0.20


TARGET_COLUMN = "Weekly_Sales"


# ==========================
# Feature Columns
# ==========================

FEATURE_COLUMNS = [
    "Store",
    "Dept",
    "IsHoliday",
    "year",
    "month",
    "day",
    "dayofweek",
    "quarter",
    "Lag_1",
    "Lag_4",
    "Lag_12",
    "Roll_mean_3",
    "Roll_mean_6",
    "Roll_mean_12",
]


# ==========================
# Create Required Folders
# ==========================

DIRECTORIES = [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    REPORT_DIR,
    FIGURE_DIR
]


for directory in DIRECTORIES:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


if __name__ == "__main__":

    print("Configuration loaded successfully!")

    print(
        "Project Directory:",
        BASE_DIR
    )

    print(
        "Dataset Path:",
        RAW_DATA_FILE
    )

    print(
        "Model Path:",
        MODEL_FILE
    )