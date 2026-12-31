import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# ADIS PREDICTION ENGINE V1
# Seller Next-Month Transaction Value Prediction
# ============================================================

BASE_DIR = Path(r"C:\Users\jyoti\OneDrive\Desktop\ADIS")

DATA_PATH = BASE_DIR / "data" / "processed" / "featured_dataset.csv"

REPORT_DIR = BASE_DIR / "reports" / "prediction"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = REPORT_DIR / "prediction_report.json"
PREDICTION_PATH = REPORT_DIR / "seller_predictions.csv"


def safe_float(value):
    if pd.isna(value):
        return None
    return float(value)


print("=" * 90)
print("ADIS PREDICTION ENGINE V1")
print("Seller Next-Month Transaction Value Prediction")
print("=" * 90)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\nLoading featured dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Rows loaded                  : {len(df):,}")
print(f"Columns loaded               : {len(df.columns)}")


required_columns = [
    "seller_id",
    "shipping_limit_date",
    "price",
    "freight_value",
    "total_item_value",
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# 2. DATE PREPARATION
# ============================================================

df["shipping_limit_date"] = pd.to_datetime(
    df["shipping_limit_date"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "seller_id",
        "shipping_limit_date",
        "total_item_value"
    ]
).copy()

df["month"] = (
    df["shipping_limit_date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)


# ============================================================
# 3. CREATE SELLER-MONTH PANEL
# ============================================================

print("\nCreating seller-month panel...")

seller_month = (
    df.groupby(
        ["seller_id", "month"],
        as_index=False
    )
    .agg(
        transaction_value=(
            "total_item_value",
            "sum"
        ),
        item_count=(
            "order_id",
            "count"
        ),
        avg_price=(
            "price",
            "mean"
        ),
        avg_freight=(
            "freight_value",
            "mean"
        ),
        total_freight=(
            "freight_value",
            "sum"
        ),
        unique_products=(
            "product_id",
            "nunique"
        ),
        order_count=(
            "order_id",
            "nunique"
        ),
    )
)

seller_month = seller_month.sort_values(
    ["seller_id", "month"]
).reset_index(drop=True)

print(
    f"Seller-month observations    : {len(seller_month):,}"
)

print(
    f"Unique sellers               : "
    f"{seller_month['seller_id'].nunique():,}"
)

print(
    f"Time periods                 : "
    f"{seller_month['month'].nunique():,}"
)


# ============================================================
# 4. CREATE LAG / ROLLING FEATURES
# ============================================================

print("\nCreating historical prediction features...")

group = seller_month.groupby("seller_id")

seller_month["previous_month_value"] = (
    group["transaction_value"]
    .shift(1)
)

seller_month["two_month_value"] = (
    group["transaction_value"]
    .shift(2)
)

seller_month["three_month_value"] = (
    group["transaction_value"]
    .shift(3)
)

seller_month["previous_month_items"] = (
    group["item_count"]
    .shift(1)
)

seller_month["previous_month_orders"] = (
    group["order_count"]
    .shift(1)
)

seller_month["previous_month_avg_price"] = (
    group["avg_price"]
    .shift(1)
)

seller_month["previous_month_avg_freight"] = (
    group["avg_freight"]
    .shift(1)
)

seller_month["rolling_3_month_value"] = (
    group["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(3, min_periods=1)
        .mean()
    )
)

seller_month["rolling_6_month_value"] = (
    group["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(6, min_periods=1)
        .mean()
    )
)

seller_month["rolling_3_month_items"] = (
    group["item_count"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(3, min_periods=1)
        .mean()
    )
)

seller_month["rolling_3_month_orders"] = (
    group["order_count"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(3, min_periods=1)
        .mean()
    )
)


# ============================================================
# 5. SEASONAL FEATURES
# ============================================================

seller_month["month_number"] = (
    seller_month["month"].dt.month
)

seller_month["quarter"] = (
    seller_month["month"].dt.quarter
)

seller_month["year"] = (
    seller_month["month"].dt.year
)


# ============================================================
# 6. CREATE FUTURE TARGET
# ============================================================

print("\nCreating next-month target...")

seller_month["target_next_month_value"] = (
    group["transaction_value"].shift(-1)
)


# ============================================================
# 7. REMOVE ROWS WITHOUT TARGET
# ============================================================

model_data = seller_month.dropna(
    subset=["target_next_month_value"]
).copy()

print(
    f"Model-ready observations      : "
    f"{len(model_data):,}"
)


# ============================================================
# 8. HANDLE MISSING HISTORICAL FEATURES
# ============================================================

feature_columns = [
    "previous_month_value",
    "two_month_value",
    "three_month_value",
    "previous_month_items",
    "previous_month_orders",
    "previous_month_avg_price",
    "previous_month_avg_freight",
    "rolling_3_month_value",
    "rolling_6_month_value",
    "rolling_3_month_items",
    "rolling_3_month_orders",
    "month_number",
    "quarter",
    "year",
]

model_data[feature_columns] = (
    model_data[feature_columns]
    .replace([np.inf, -np.inf], np.nan)
)

model_data[feature_columns] = (
    model_data[feature_columns]
    .fillna(0)
)


# ============================================================
# 9. TIME-BASED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

unique_months = sorted(
    model_data["month"].unique()
)

n_months = len(unique_months)

if n_months < 6:
    raise ValueError(
        "Not enough monthly periods for a reliable "
        "time-based prediction split."
    )

train_end = int(n_months * 0.70)
validation_end = int(n_months * 0.85)

train_months = unique_months[:train_end]

validation_months = unique_months[
    train_end:validation_end
]

test_months = unique_months[
    validation_end:
]

train = model_data[
    model_data["month"].isin(train_months)
].copy()

validation = model_data[
    model_data["month"].isin(validation_months)
].copy()

test = model_data[
    model_data["month"].isin(test_months)
].copy()

print("\nTime-based split:")
print(
    f"Training periods             : "
    f"{len(train_months)}"
)

print(
    f"Validation periods           : "
    f"{len(validation_months)}"
)

print(
    f"Test periods                 : "
    f"{len(test_months)}"
)

print(
    f"Training observations        : "
    f"{len(train):,}"
)

print(
    f"Validation observations      : "
    f"{len(validation):,}"
)

print(
    f"Test observations            : "
    f"{len(test):,}"
)


# ============================================================
# 10. MODEL
# ============================================================

X_train = train[feature_columns]
y_train = train["target_next_month_value"]

X_validation = validation[feature_columns]
y_validation = validation["target_next_month_value"]

X_test = test[feature_columns]
y_test = test["target_next_month_value"]


print("\nTraining Random Forest model...")

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)


# ============================================================
# 11. MODEL PREDICTIONS
# ============================================================

validation_prediction = model.predict(
    X_validation
)

test_prediction = model.predict(
    X_test
)


# ============================================================
# 12. NAIVE BASELINE
# ============================================================

print("\nEvaluating against historical baseline...")

baseline_validation = (
    validation["previous_month_value"]
    .values
)

baseline_test = (
    test["previous_month_value"]
    .values
)


def evaluate(actual, prediction):

    mae = mean_absolute_error(
        actual,
        prediction
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            prediction
        )
    )

    r2 = r2_score(
        actual,
        prediction
    )

    return {
        "mae": safe_float(mae),
        "rmse": safe_float(rmse),
        "r2": safe_float(r2),
    }


model_validation_metrics = evaluate(
    y_validation,
    validation_prediction
)

model_test_metrics = evaluate(
    y_test,
    test_prediction
)

baseline_validation_metrics = evaluate(
    y_validation,
    baseline_validation
)

baseline_test_metrics = evaluate(
    y_test,
    baseline_test
)


# ============================================================
# 13. MODEL IMPROVEMENT
# ============================================================

baseline_mae = baseline_test_metrics["mae"]
model_mae = model_test_metrics["mae"]

if baseline_mae and baseline_mae > 0:

    improvement_percent = (
        (baseline_mae - model_mae)
        / baseline_mae
        * 100
    )

else:

    improvement_percent = 0


# ============================================================
# 14. FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "feature": feature_columns,
    "importance": model.feature_importances_
})

feature_importance = (
    feature_importance
    .sort_values(
        "importance",
        ascending=False
    )
    .reset_index(drop=True)
)

feature_importance_records = [
    {
        "feature": row["feature"],
        "importance": safe_float(row["importance"])
    }
    for _, row in feature_importance.iterrows()
]


# ============================================================
# 15. GENERATE TEST PREDICTIONS
# ============================================================

prediction_output = test[
    [
        "seller_id",
        "month",
        "transaction_value",
        "previous_month_value",
    ]
].copy()

prediction_output[
    "actual_next_month_value"
] = y_test.values

prediction_output[
    "predicted_next_month_value"
] = test_prediction

prediction_output[
    "prediction_error"
] = (
    prediction_output["actual_next_month_value"]
    - prediction_output["predicted_next_month_value"]
)

prediction_output[
    "absolute_error"
] = (
    prediction_output["prediction_error"]
    .abs()
)

prediction_output[
    "prediction_month"
] = (
    prediction_output["month"]
    + pd.offsets.MonthBegin(1)
)

prediction_output = prediction_output[
    [
        "seller_id",
        "month",
        "prediction_month",
        "transaction_value",
        "previous_month_value",
        "actual_next_month_value",
        "predicted_next_month_value",
        "prediction_error",
        "absolute_error",
    ]
]


prediction_output.to_csv(
    PREDICTION_PATH,
    index=False
)


# ============================================================
# 16. MODEL QUALITY VERDICT
# ============================================================

if improvement_percent > 10:

    model_verdict = "MEANINGFUL_IMPROVEMENT"

elif improvement_percent > 0:

    model_verdict = "MODEST_IMPROVEMENT"

else:

    model_verdict = "NO_BASELINE_IMPROVEMENT"


# ============================================================
# 17. BUILD REPORT
# ============================================================

report = {

    "engine": {
        "name": "ADIS Prediction Engine",
        "version": "1.0",
        "target": (
            "Seller next-month transaction value"
        ),
    },

    "dataset": {
        "source": str(DATA_PATH),
        "rows": int(len(df)),
        "seller_month_observations": int(
            len(seller_month)
        ),
        "model_observations": int(
            len(model_data)
        ),
        "unique_sellers": int(
            model_data["seller_id"].nunique()
        ),
        "time_periods": int(n_months),
    },

    "target": {
        "name": "target_next_month_value",
        "description": (
            "Transaction value generated by the "
            "seller in the following month."
        ),
    },

    "features": feature_columns,

    "split": {
        "method": "time_based",
        "train_periods": int(
            len(train_months)
        ),
        "validation_periods": int(
            len(validation_months)
        ),
        "test_periods": int(
            len(test_months)
        ),
        "leakage_control": True,
    },

    "model": {
        "algorithm": "RandomForestRegressor",
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_leaf": 5,
        "random_state": 42,
    },

    "validation": {
        "model": model_validation_metrics,
        "baseline": baseline_validation_metrics,
    },

    "test": {
        "model": model_test_metrics,
        "baseline": baseline_test_metrics,
        "mae_improvement_percent": safe_float(
            improvement_percent
        ),
    },

    "feature_importance": feature_importance_records,

    "prediction_quality": {
        "verdict": model_verdict,
        "baseline_comparison": (
            "Model compared against "
            "previous-month-value baseline."
        ),
    },

    "guardrails": [
        "Prediction is not causation.",
        "Time-based split used to reduce future leakage.",
        "Model must be compared against a naive baseline.",
        "Prediction accuracy does not imply business certainty.",
        "Predictions should be interpreted with uncertainty.",
    ],

    "outputs": {
        "prediction_csv": str(
            PREDICTION_PATH
        ),
        "report_json": str(
            REPORT_PATH
        ),
    },
}


# ============================================================
# 18. SAVE REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


# ============================================================
# 19. FINAL CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 90)
print("PREDICTION ENGINE COMPLETE")
print("=" * 90)

print(
    f"Model                         : "
    f"RandomForestRegressor"
)

print(
    f"Test MAE                      : "
    f"{model_test_metrics['mae']:,.2f}"
)

print(
    f"Baseline Test MAE             : "
    f"{baseline_test_metrics['mae']:,.2f}"
)

print(
    f"Test RMSE                     : "
    f"{model_test_metrics['rmse']:,.2f}"
)

print(
    f"Test R²                       : "
    f"{model_test_metrics['r2']:.4f}"
)

print(
    f"MAE improvement vs baseline   : "
    f"{improvement_percent:.2f}%"
)

print(
    f"Prediction verdict            : "
    f"{model_verdict}"
)

print("\nTop predictive features:")

for index, row in feature_importance.head(10).iterrows():

    print(
        f"{index + 1:>2}. "
        f"{row['feature']:<35} "
        f"{row['importance']:.4f}"
    )

print(
    f"\nJSON saved: {REPORT_PATH}"
)

print(
    f"CSV saved : {PREDICTION_PATH}"
)

print("=" * 90)