"""
model_training.py
Train Machine Learning models for Walmart Sales Forecasting
"""

from pathlib import Path

import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class ModelTraining:

    def __init__(self, data_path, model_path):
        self.data_path = Path(data_path)
        self.model_path = Path(model_path)


    def load_data(self):
        """Load feature dataset"""
        df = pd.read_csv(self.data_path)

        print("Dataset loaded successfully!")
        return df


    def split_data(self, df):
        """Split data into train and test"""

        X = df.drop(
            "Weekly_Sales",
            axis=1
        )

        y = df["Weekly_Sales"]


        # Time-based split
        split_index = int(len(df) * 0.8)


        X_train = X.iloc[:split_index]
        X_test = X.iloc[split_index:]

        y_train = y.iloc[:split_index]
        y_test = y.iloc[split_index:]


        return (
            X_train,
            X_test,
            y_train,
            y_test
        )


    def train_models(self, X_train, y_train):
        """Train different ML models"""

        models = {

            "Linear Regression":
            LinearRegression(),

            "Decision Tree":
            DecisionTreeRegressor(
                random_state=42
            ),

            "Random Forest":
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),

            "Gradient Boosting":
            GradientBoostingRegressor(
                random_state=42
            )
        }


        trained_models = {}


        for name, model in models.items():

            model.fit(
                X_train,
                y_train
            )

            trained_models[name] = model

            print(
                f"{name} trained successfully!"
            )


        return trained_models



    def evaluate_models(
        self,
        models,
        X_test,
        y_test
    ):
        """Compare model performance"""


        results = []


        for name, model in models.items():

            predictions = model.predict(
                X_test
            )


            mae = mean_absolute_error(
                y_test,
                predictions
            )


            rmse = mean_squared_error(
                y_test,
                predictions
            ) ** 0.5


            r2 = r2_score(
                y_test,
                predictions
            )


            results.append(
                {
                    "Model": name,
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2 Score": r2
                }
            )


        results_df = pd.DataFrame(
            results
        )


        return results_df



    def save_best_model(
        self,
        models,
        results
    ):
        """Save best performing model"""

        best_model_name = (
            results
            .sort_values(
                "R2 Score",
                ascending=False
            )
            .iloc[0]["Model"]
        )


        best_model = models[
            best_model_name
        ]


        self.model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        joblib.dump(
            best_model,
            self.model_path
        )
        joblib.dump(
            best_model,
            self.model_path.parent / "walmart_best_model.pkl",
        )


        print(
            f"Best Model Saved: {best_model_name}"
        )



if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[1]
    DATA_PATH = BASE_DIR / "data" / "processed" / "walmart_features.csv"
    MODEL_PATH = BASE_DIR / "models" / "walmart_sales_model.pkl"


    trainer = ModelTraining(
        DATA_PATH,
        MODEL_PATH
    )


    df = trainer.load_data()


    X_train, X_test, y_train, y_test = (
        trainer.split_data(df)
    )


    models = trainer.train_models(
        X_train,
        y_train
    )


    results = trainer.evaluate_models(
        models,
        X_test,
        y_test
    )


    print("\nModel Comparison:")
    print(results)


    (BASE_DIR / "reports").mkdir(parents=True, exist_ok=True)
    results.to_csv(
        BASE_DIR / "reports" / "model_results.csv",
        index=False,
    )


    trainer.save_best_model(
        models,
        results
    )