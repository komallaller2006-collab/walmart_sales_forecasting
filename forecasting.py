"""
forecasting.py
Generate future Walmart sales predictions
"""

from pathlib import Path

import pandas as pd
import joblib


class SalesForecasting:

    def __init__(self, model_path, data_path, output_path):
        self.model_path = Path(model_path)
        self.data_path = Path(data_path)
        self.output_path = Path(output_path)


    def load_model(self):
        """Load trained model"""

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        model = joblib.load(
            self.model_path
        )

        print("Model loaded successfully!")

        return model



    def load_data(self):
        """Load feature dataset"""

        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Data not found: {self.data_path}"
            )

        df = pd.read_csv(
            self.data_path
        )

        print("Feature data loaded successfully!")

        return df



    def prepare_future_data(self, df):
        """
        Select latest records for prediction
        """

        latest_data = df.tail(10)


        X_future = latest_data.drop(
            "Weekly_Sales",
            axis=1
        )


        return X_future



    def predict_sales(self, model, X_future):
        """
        Generate predictions
        """

        predictions = model.predict(
            X_future
        )


        forecast = pd.DataFrame(
            {
                "Predicted_Weekly_Sales":
                predictions
            }
        )


        return forecast



    def add_dates(self, forecast):
        """
        Add future dates
        """

        forecast_dates = pd.date_range(
            start=pd.Timestamp.today(),
            periods=len(forecast),
            freq="W"
        )


        forecast["Forecast_Date"] = forecast_dates


        forecast = forecast[
            [
                "Forecast_Date",
                "Predicted_Weekly_Sales"
            ]
        ]


        return forecast



    def save_forecast(self, forecast):
        """
        Save forecast CSV
        """

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        forecast.to_csv(
            self.output_path,
            index=False
        )


        print(
            f"Forecast saved: {self.output_path}"
        )



if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    MODEL_PATH = BASE_DIR / "models" / "walmart_best_model.pkl"
    DATA_PATH = BASE_DIR / "data" / "processed" / "walmart_features.csv"
    OUTPUT_PATH = BASE_DIR / "reports" / "forecast.csv"


    forecasting = SalesForecasting(
        MODEL_PATH,
        DATA_PATH,
        OUTPUT_PATH
    )


    model = forecasting.load_model()


    df = forecasting.load_data()


    future_data = forecasting.prepare_future_data(
        df
    )


    forecast = forecasting.predict_sales(
        model,
        future_data
    )


    forecast = forecasting.add_dates(
        forecast
    )


    forecasting.save_forecast(
        forecast
    )


    print("\nForecast Results:")
    print(forecast)