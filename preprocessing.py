"""
preprocessing.py
Data cleaning and preprocessing for Walmart Sales Forecasting
"""

from pathlib import Path
import pandas as pd
import numpy as np


class DataPreprocessing:

    def __init__(self, input_file, output_file):
        self.input_file = Path(input_file)
        self.output_file = Path(output_file)


    def load_data(self):
        """Load raw Walmart dataset"""

        if not self.input_file.exists():
            raise FileNotFoundError(
                f"File not found: {self.input_file}"
            )

        df = pd.read_csv(self.input_file)

        print("Raw dataset loaded successfully!")

        return df



    def clean_data(self, df):
        """Clean and preprocess data"""


        # Convert Date column
        df["Date"] = pd.to_datetime(
            df["Date"]
        )


        # Check missing values
        print("\nMissing Values:")
        print(df.isnull().sum())


        # Fill missing numerical values
        numerical_columns = df.select_dtypes(
            include=np.number
        ).columns


        for col in numerical_columns:

            df[col] = df[col].fillna(
                df[col].median()
            )


        # Remove duplicates

        duplicates = df.duplicated().sum()

        print(
            "\nDuplicate rows:",
            duplicates
        )


        df = df.drop_duplicates()


        # Sort data

        df = df.sort_values(
            [
                "Store",
                "Date"
            ]
        )


        # Reset index

        df = df.reset_index(
            drop=True
        )


        print(
            "\nData cleaning completed!"
        )


        return df



    def save_data(self, df):
        """Save processed dataset"""

        self.output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        df.to_csv(
            self.output_file,
            index=False
        )


        print(
            f"Processed data saved: {self.output_file}"
        )



if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    INPUT_FILE = BASE_DIR / "data" / "raw" / "walmart_stores_sales.csv"
    OUTPUT_FILE = BASE_DIR / "data" / "processed" / "walmart_processed.csv"


    processor = DataPreprocessing(
        INPUT_FILE,
        OUTPUT_FILE
    )


    df = processor.load_data()


    df = processor.clean_data(
        df
    )


    processor.save_data(
        df
    )


    print(df.head())