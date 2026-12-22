# Walmart Weekly Sales Forecasting

A retail time-series machine learning project that turns weekly store and
department sales history into lagged features, evaluates a gradient-boosting
regressor on a chronological holdout, and presents the results in a Streamlit
dashboard.

## What this project demonstrates

- Time-aware feature engineering with per-store, per-department sales lags and
  rolling averages.
- A shared date-based train/test boundary to evaluate on later weeks rather
  than randomly mixing observations from the same timeline.
- Model evaluation using MAE, RMSE, and R².
- An interactive dashboard for exploring sales history and estimating
  user-defined scenarios with editable calendar and sales-history features.

> **Scope:** Dashboard inputs default to the selected series' latest observed
> values. Future-date estimates are hypothetical and rely on the prior-sales
> values entered by the user; they are not validated recursive forecasts.

## Quick start

Use Python 3.10 or later. In PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place the source CSV at `data/raw/walmart_stores_sales.csv`. It must include
`Store`, `Dept`, `Date`, `Weekly_Sales`, and `IsHoliday` columns.

Build the features and train the model:

```powershell
python src/pipeline.py
```

Launch the dashboard:

```powershell
streamlit run app.py
```

## Streamlit Community Cloud

Deploy the repository with `app.py` as the main file. The recommended setup is
to keep these generated artifacts in the repository:

- `data/processed/walmart_features.csv`
- `models/walmart_best_model.pkl`
- `reports/model_evaluation_results.json`

If a generated model or feature file is missing from the cloud checkout, the
dashboard will build it once from `data/raw/walmart_stores_sales.csv` and cache
the result for the running app instance.

The dependency versions in `requirements.txt` and the Python runtime in
`.python-version` are pinned for deployment compatibility.

Run the focused pipeline tests:

```powershell
python -m unittest discover -s tests
```

## Modeling workflow

The pipeline sorts sales by store, department, and date; derives calendar
features; and calculates lag and rolling-average features using only previous
weeks within each store/department series. It then reserves the final 20% of
unique dates for testing, trains a `HistGradientBoostingRegressor` on earlier
dates, and writes MAE, RMSE, and R² to the reports folder.

The holdout estimates future-in-time performance for the observed stores and
departments. It does not establish performance on unseen stores, and the
feature set does not include external drivers such as prices, promotions, or
weather.

## Project layout

```text
app.py                  Streamlit dashboard
config.py               Paths, model settings, and feature definitions
src/pipeline.py         Feature preparation, date split, training, evaluation
tests/                  Focused pipeline tests
data/raw/               Source sales data (provide locally)
data/processed/         Generated feature data
models/                 Trained model artifact
reports/                Generated evaluation metrics and visualizations
```

## Generated files

Running the pipeline creates `data/processed/walmart_features.csv`,
`models/walmart_best_model.pkl`, and
`reports/model_evaluation_results.json`. The dashboard reads those generated
files and reports a clear setup error if they are missing.
