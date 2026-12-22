from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st
from config import FEATURE_COLUMNS, FEATURE_DATA_FILE, MODEL_FILE, TARGET_COLUMN
from sklearn.ensemble import HistGradientBoostingRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = FEATURE_DATA_FILE
MODEL_PATH = MODEL_FILE
RESULT_PATH = BASE_DIR / "reports" / "model_evaluation_results.json"


st.set_page_config(
    page_title="Walmart Sales Forecasting",
    page_icon="📈",
    layout="wide",
)
st.title("Walmart Weekly Sales Forecast")
st.caption(
    "Explore historical sales and estimate user-defined weekly sales scenarios."
)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Feature dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def ensure_artifacts():
    if MODEL_PATH.exists() and DATA_PATH.exists():
        return

    raw_path = BASE_DIR / "data" / "raw" / "walmart_stores_sales.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw data not found: {raw_path}. Upload it to the repository "
            "at data/raw/walmart_stores_sales.csv."
        )

    if not DATA_PATH.exists():
        df = pd.read_csv(raw_path)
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
        df["Roll_mean_3"] = grouped.transform(
            lambda values: values.shift(1).rolling(3).mean()
        )
        df["Roll_mean_6"] = grouped.transform(
            lambda values: values.shift(1).rolling(6).mean()
        )
        df["Roll_mean_12"] = grouped.transform(
            lambda values: values.shift(1).rolling(12).mean()
        )

        df = df.drop(columns=["Date"]).dropna().reset_index(drop=True)
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)

    if not MODEL_PATH.exists():
        dates = pd.to_datetime(df[["year", "month", "day"]])
        unique_dates = dates.drop_duplicates().sort_values()
        split_index = int(len(unique_dates) * 0.8)
        test_start = unique_dates.iloc[split_index]
        train_mask = dates < test_start

        model = HistGradientBoostingRegressor(
            learning_rate=0.08,
            max_iter=200,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        )
        model.fit(
            df.loc[train_mask, FEATURE_COLUMNS],
            df.loc[train_mask, TARGET_COLUMN],
        )
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)


try:
    ensure_artifacts()
    model = load_model()
    df = load_data()
except Exception as exc:
    st.error(
        f"Unable to start the dashboard: {type(exc).__name__}: {exc}"
    )
    st.stop()

required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
missing_columns = sorted(required_columns.difference(df.columns))
if missing_columns:
    st.error(f"Feature dataset is missing required columns: {', '.join(missing_columns)}")
    st.stop()

df["Date"] = pd.to_datetime(df[["year", "month", "day"]])
df = df.sort_values(["Date", "Store", "Dept"]).reset_index(drop=True)

st.sidebar.header("Enter sales features")
store_counts = df.groupby("Store")["Dept"].nunique()
store = st.sidebar.selectbox(
    "Store",
    store_counts.index.tolist(),
)
if store is None:
    st.error("The feature dataset does not contain any stores.")
    st.stop()

department_options = sorted(
    df.loc[df["Store"] == store, "Dept"].unique().tolist()
)
if not department_options:
    st.error(f"No departments found for store {store}.")
    st.stop()

dept = st.sidebar.selectbox(
    "Department",
    department_options,
)
if dept is None:
    st.error(f"No department is available for store {store}.")
    st.stop()
st.sidebar.caption(
    "The editable inputs start with the selected series' latest observed values."
)

matching_rows = df.loc[
    (df["Store"] == store) & (df["Dept"] == dept)
].sort_values("Date")
latest_row = matching_rows.tail(1)

col1, col2, col3 = st.columns(3)
col1.metric("Stores", df["Store"].nunique())
col2.metric("Departments", df["Dept"].nunique())
col3.metric("Weeks of data", f"{df['Date'].nunique():,}")

tab_forecast, tab_trends, tab_data = st.tabs(
    ["Weekly estimate", "Sales trends", "Explore data"]
)

with tab_forecast:
    if latest_row.empty:
        st.warning("No feature rows found for this store and department.")
    else:
        latest_date = latest_row["Date"].iloc[0]
        st.subheader(f"Store {store} · Department {dept}")
        st.caption(
            "Change the week, holiday flag, or prior-sales values to explore a "
            "what-if estimate. Future-date estimates are hypothetical and rely "
            "on the prior-sales values you provide."
        )

        with st.form("weekly_sales_inputs"):
            forecast_date = st.date_input(
                "Week ending",
                value=latest_date.date(),
            )
            is_holiday = st.checkbox(
                "Holiday week",
                value=bool(latest_row["IsHoliday"].iloc[0]),
            )

            history_labels = {
                "Lag_1": "Previous week sales",
                "Lag_4": "Sales 4 weeks ago",
                "Lag_12": "Sales 12 weeks ago",
                "Roll_mean_3": "Previous 3-week average",
                "Roll_mean_6": "Previous 6-week average",
                "Roll_mean_12": "Previous 12-week average",
            }
            history_columns = st.columns(2)
            history_values = {}
            for index, (feature, label) in enumerate(history_labels.items()):
                default_value = float(latest_row[feature].iloc[0])
                with history_columns[index % 2]:
                    history_values[feature] = st.number_input(
                        label,
                        value=default_value,
                        step=100.0,
                        format="%.2f",
                    )

            submitted = st.form_submit_button(
                "Estimate weekly sales",
                type="primary",
            )

        input_values = {
            "Store": int(store),
            "Dept": int(dept),
            "IsHoliday": int(is_holiday),
            "year": forecast_date.year,
            "month": forecast_date.month,
            "day": forecast_date.day,
            "dayofweek": forecast_date.weekday(),
            "quarter": (forecast_date.month - 1) // 3 + 1,
            **history_values,
        }
        input_data = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
        if submitted:
            prediction = model.predict(input_data)[0]
            st.metric(
                f"Estimated sales for week ending {forecast_date:%B %d, %Y}",
                f"${prediction:,.2f}",
            )
        with st.expander("View model input features"):
            st.dataframe(input_data, width="stretch", hide_index=True)

with tab_trends:
    weekly_sales = (
        df.groupby("Date")[TARGET_COLUMN]
        .sum()
        .sort_index()
        .to_frame()
    )
    st.subheader("Total weekly sales across all stores")
    st.line_chart(weekly_sales, width="stretch")

    if RESULT_PATH.exists():
        metrics = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        st.subheader("Chronological holdout performance")
        st.caption(
            "Evaluated on the final 20% of unique dates, with earlier dates used "
            "for training."
        )
        metric_cols = st.columns(3)
        metric_cols[0].metric("MAE", f"${metrics['MAE']:,.2f}")
        metric_cols[1].metric("RMSE", f"${metrics['RMSE']:,.2f}")
        metric_cols[2].metric("R²", f"{metrics['R2']:.3f}")

with tab_data:
    st.caption(f"{len(df):,} engineered observations")
    st.dataframe(
        df.drop(columns="Date").head(100),
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download feature dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="walmart_features.csv",
        mime="text/csv",
    )
