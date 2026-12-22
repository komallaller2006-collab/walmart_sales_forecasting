"""
feature_engineering.py
Create features for Walmart Sales Forecasting
"""

import pandas as pd
from pathlib import Path


class FeatureEngineering:

    def __init__(self, input_file, output_file):
        self.input_file = Path(input_file)
        self.output_file = Path(output_file)

    def load_data(self):
        """Load processed dataset"""
        return pd.read_csv(self.input_file)

    def create_features(self, df):
        """Create time-series features"""
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df["year"] = df["Date"].dt.year
            df["month"] = df["Date"].dt.month
            df["day"] = df["Date"].dt.day
            df["dayofweek"] = df["Date"].dt.dayofweek
            df["quarter"] = df["Date"].dt.quarter
            df = df.drop(columns=["Date"])
        elif not {"year", "month", "day", "dayofweek", "quarter"}.issubset(df.columns):
            raise ValueError("The dataset must contain a Date column or date feature columns.")

        df = df.sort_values(["Store", "Dept", "year", "month", "day"]).reset_index(drop=True)
        group = df.groupby(["Store", "Dept"], sort=False)["Weekly_Sales"]

        df["Lag_1"] = group.shift(1)
        df["Lag_4"] = group.shift(4)
        df["Lag_12"] = group.shift(12)
        df["Roll_mean_3"] = group.transform(lambda x: x.shift(1).rolling(3).mean())
        df["Roll_mean_6"] = group.transform(lambda x: x.shift(1).rolling(6).mean())
        df["Roll_mean_12"] = group.transform(lambda x: x.shift(1).rolling(12).mean())

        df = df.dropna().reset_index(drop=True)

        return df

    def save_data(self, df):
        """Save feature dataset"""
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_file, index=False)
        print(f"Feature dataset saved to: {self.output_file}")


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    INPUT_FILE = BASE_DIR / "data" / "processed" / "walmart_processed.csv"
    OUTPUT_FILE = BASE_DIR / "data" / "processed" / "walmart_features.csv"

    feature_engineering = FeatureEngineering(
        INPUT_FILE,
        OUTPUT_FILE
    )

    df = feature_engineering.load_data()

    df = feature_engineering.create_features(df)

    feature_engineering.save_data(df)

    print(df.head())