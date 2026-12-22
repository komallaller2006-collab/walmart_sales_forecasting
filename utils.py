"""
utils.py
Helper functions for Walmart Sales Forecasting project
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd


def save_model(model, path):
    """
    Save trained machine learning model
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        path
    )

    print(
        f"Model saved successfully: {path}"
    )



def load_model(path):
    """
    Load saved machine learning model
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}"
        )

    model = joblib.load(path)

    print(
        "Model loaded successfully!"
    )

    return model



def save_dataframe(df, path):
    """
    Save dataframe as CSV file
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False
    )

    print(
        f"File saved: {path}"
    )



def plot_actual_vs_predicted(
        actual,
        predicted,
        save_path=None
):
    """
    Plot actual vs predicted sales
    """

    plt.figure(
        figsize=(12,5)
    )

    plt.plot(
        actual[:150],
        label="Actual Sales"
    )

    plt.plot(
        predicted[:150],
        label="Predicted Sales"
    )

    plt.title(
        "Actual vs Predicted Walmart Sales"
    )

    plt.xlabel(
        "Samples"
    )

    plt.ylabel(
        "Weekly Sales"
    )

    plt.legend()

    plt.grid(True)


    if save_path:

        plt.savefig(
            save_path,
            bbox_inches="tight"
        )

        print(
            f"Plot saved: {save_path}"
        )


    plt.show()



def plot_feature_importance(
        model,
        features,
        save_path=None
):
    """
    Plot feature importance
    """

    importance = pd.DataFrame(
        {
            "Feature": features,
            "Importance": model.feature_importances_
        }
    )


    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )


    plt.figure(
        figsize=(10,5)
    )

    plt.barh(
        importance["Feature"],
        importance["Importance"]
    )

    plt.xlabel(
        "Importance"
    )

    plt.title(
        "Feature Importance"
    )

    plt.gca().invert_yaxis()


    if save_path:

        plt.savefig(
            save_path,
            bbox_inches="tight"
        )

        print(
            f"Feature plot saved: {save_path}"
        )


    plt.show()


if __name__ == "__main__":

    print(
        "Utility functions ready!"
    )