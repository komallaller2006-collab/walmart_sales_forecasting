"""One-command data preparation and model training pipeline."""

from pathlib import Path
import json
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import (
    FEATURE_COLUMNS,
    FEATURE_DATA_FILE,
    FIGURE_DIR,
    MODEL_DIR,
    RAW_DATA_FILE,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def prepare_features() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_FILE)
    df["Date"] = pd.to_datetime(df["Date"], errors="raise")
    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["day"] = df["Date"].dt.day
    df["dayofweek"] = df["Date"].dt.day_of_week
    df["quarter"] = df["Date"].dt.quarter

    df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
    grouped = df.groupby(["Store", "Dept"], sort=False)["Weekly_Sales"]
    df["Lag_1"] = grouped.shift(1)
    df["Lag_4"] = grouped.shift(4)
    df["Lag_12"] = grouped.shift(12)
    df["Roll_mean_3"] = grouped.transform(lambda values: values.shift(1).rolling(3).mean())
    df["Roll_mean_6"] = grouped.transform(lambda values: values.shift(1).rolling(6).mean())
    df["Roll_mean_12"] = grouped.transform(lambda values: values.shift(1).rolling(12).mean())

    df = df.drop(columns=["Date"]).dropna().reset_index(drop=True)
    FEATURE_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURE_DATA_FILE, index=False)
    return df


def split_by_date(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split all observations at a shared chronological cutoff."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    dates = pd.to_datetime(df[["year", "month", "day"]])
    unique_dates = dates.drop_duplicates().sort_values()
    split_index = int(len(unique_dates) * (1 - test_size))
    if split_index == 0 or split_index == len(unique_dates):
        raise ValueError("Not enough unique dates for the requested split.")

    test_start = unique_dates.iloc[split_index]
    train_mask = dates < test_start
    if not train_mask.any() or train_mask.all():
        raise ValueError("The chronological split produced an empty partition.")

    return (
        df.loc[train_mask, FEATURE_COLUMNS],
        df.loc[~train_mask, FEATURE_COLUMNS],
        df.loc[train_mask, TARGET_COLUMN],
        df.loc[~train_mask, TARGET_COLUMN],
    )


def train(df: pd.DataFrame) -> dict[str, float]:
    X_train, X_test, y_train, y_test = split_by_date(df)

    model = HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=200,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(mean_squared_error(y_test, predictions) ** 0.5),
        "R2": float(r2_score(y_test, predictions)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "walmart_best_model.pkl"
    joblib.dump(model, model_path)

    reports_dir = FIGURE_DIR.parent
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "model_evaluation_results.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    return metrics


if __name__ == "__main__":
    feature_data = prepare_features()
    scores = train(feature_data)
    print(f"Prepared {len(feature_data):,} feature rows.")
    print(json.dumps(scores, indent=2))
