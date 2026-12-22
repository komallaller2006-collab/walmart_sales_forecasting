"""
model_evaluation.py
Evaluate the trained Walmart Sales Forecasting model.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


class ModelEvaluation:
    def __init__(self, data_path, model_path, report_path):
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)
        self.report_path = Path(report_path)

    def load_data(self):
        """Load feature dataset."""
        return pd.read_csv(self.data_path)

    def load_model(self):
        """Load trained model."""
        return joblib.load(self.model_path)

    def prepare_data(self, df):
        """Split data into features and target."""
        X = df.drop("Weekly_Sales", axis=1)
        y = df["Weekly_Sales"]

        split = int(len(df) * 0.8)

        X_test = X.iloc[split:]
        y_test = y.iloc[split:]

        return X_test, y_test

    def evaluate(self, model, X_test, y_test):
        """Evaluate model."""
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = mse ** 0.5
        r2 = r2_score(y_test, y_pred)

        print(f"MAE  : {mae:.2f}")
        print(f"MSE  : {mse:.2f}")
        print(f"RMSE : {rmse:.2f}")
        print(f"R²   : {r2:.4f}")

        results = pd.DataFrame(
            {
                "Metric": ["MAE", "MSE", "RMSE", "R2"],
                "Value": [mae, mse, rmse, r2],
            }
        )

        return results, y_pred

    def save_results(self, results):
        """Save evaluation metrics."""
        self.report_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        results.to_csv(self.report_path, index=False)

        print(f"Results saved to {self.report_path}")

    def plot_predictions(self, y_test, y_pred):
        """Plot actual vs predicted values."""
        plt.figure(figsize=(12, 5))

        plt.plot(
            y_test.values[:150],
            label="Actual",
            linewidth=2,
        )

        plt.plot(
            y_pred[:150],
            label="Predicted",
            linewidth=2,
        )

        plt.title("Actual vs Predicted Weekly Sales")
        plt.xlabel("Samples")
        plt.ylabel("Weekly Sales")
        plt.legend()
        plt.grid(True)

        plt.show()


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_PATH = BASE_DIR / "data" / "processed" / "walmart_features.csv"
    MODEL_PATH = BASE_DIR / "models" / "walmart_best_model.pkl"
    REPORT_PATH = BASE_DIR / "reports" / "model_results.csv"

    evaluator = ModelEvaluation(
        DATA_PATH,
        MODEL_PATH,
        REPORT_PATH,
    )

    df = evaluator.load_data()

    model = evaluator.load_model()

    X_test, y_test = evaluator.prepare_data(df)

    results, predictions = evaluator.evaluate(
        model,
        X_test,
        y_test,
    )

    evaluator.save_results(results)

    evaluator.plot_predictions(
        y_test,
        predictions,
    )