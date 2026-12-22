import unittest

import pandas as pd

from config import FEATURE_COLUMNS
from src.pipeline import split_by_date


class SplitByDateTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for date in pd.date_range("2024-01-05", periods=4, freq="W-FRI"):
            for store in (1, 2):
                row: dict[str, int | float] = {
                    column: 0 for column in FEATURE_COLUMNS
                }
                row.update(
                    {
                        "Store": store,
                        "year": date.year,
                        "month": date.month,
                        "day": date.day,
                        "Weekly_Sales": float(store * 100),
                    }
                )
                rows.append(row)
        self.data = pd.DataFrame(rows)

    def test_test_partition_contains_only_later_dates(self):
        x_train, x_test, y_train, y_test = split_by_date(
            self.data,
            test_size=0.25,
        )

        train_dates = pd.to_datetime(x_train[["year", "month", "day"]])
        test_dates = pd.to_datetime(x_test[["year", "month", "day"]])
        self.assertLess(train_dates.max(), test_dates.min())
        self.assertEqual(len(x_test), 2)
        self.assertEqual(len(y_train), len(x_train))
        self.assertEqual(len(y_test), len(x_test))

    def test_rejects_split_with_no_training_dates(self):
        with self.assertRaisesRegex(ValueError, "Not enough unique dates"):
            split_by_date(self.data.iloc[:2], test_size=0.5)


if __name__ == "__main__":
    unittest.main()
