"""
data_loader.py
Load the Walmart sales dataset.
"""

from pathlib import Path
import pandas as pd


class DataLoader:
    """Loads the Walmart sales dataset."""

    def __init__(self, data_path):
        self.data_path = Path(data_path)

    def load_data(self):
        """Load CSV file."""
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.data_path}"
            )

        df = pd.read_csv(self.data_path)
        print("Dataset loaded successfully.")
        return df

    def dataset_info(self, df):
        """Display dataset information."""
        print("\nShape:")
        print(df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nData Types:")
        print(df.dtypes)

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nDuplicate Rows:")
        print(df.duplicated().sum())

    def save_data(self, df, output_path):
        """Save DataFrame as CSV."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_path, index=False)
        print(f"Dataset saved to {output_path}")


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_PATH = BASE_DIR / "data" / "raw" / "walmart_stores_sales.csv"
    OUTPUT_PATH = BASE_DIR / "data" / "processed" / "walmart_clean.csv"

    loader = DataLoader(DATA_PATH)

    data = loader.load_data()

    loader.dataset_info(data)

    loader.save_data(data, OUTPUT_PATH)