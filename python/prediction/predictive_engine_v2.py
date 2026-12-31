import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# ADIS PREDICTION ENGINE V2
# Seller Next-CALENDAR-MONTH Transaction Value Prediction
#
# Improvements over V1:
# 1. Complete seller x calendar-month panel
# 2. Explicit zero-activity months
# 3. Log-transformed target
# 4. Multiple historical baselines
# 5. Recency and seller-history features
# 6. Strict time-based evaluation
# 7. V1 benchmark preserved
# ============================================================

BASE_DIR = Path(r"C:\Users\jyoti\OneDrive\Desktop\ADIS")

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "featured_dataset.csv"
)

REPORT_DIR = BASE_DIR / "reports" / "prediction"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = (
    REPORT_DIR / "prediction_report_v2.json"
)

PREDICTION_PATH = (
    REPORT_DIR / "seller_predictions_v2.csv"
)


# ============================================================
# HELPERS
# ============================================================

def safe_float(value):

    if pd.isna(value):
        return None

    return float(value)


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


# ============================================================
# HEADER
# ============================================================

print("=" * 90)
print("ADIS PREDICTION ENGINE V2")
print("Seller Next-CALENDAR-MONTH Transaction Value Prediction")
print("=" * 90)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\nLoading featured dataset...")

df = pd.read_csv(DATA_PATH)

print(
    f"Rows loaded                  : {len(df):,}"
)

print(
    f"Columns loaded               : {len(df.columns)}"
)


required_columns = [
    "seller_id",
    "shipping_limit_date",
    "price",
    "freight_value",
    "total_item_value",
    "product_id",
    "order_id",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing required columns: "
        f"{missing_columns}"
    )


# ============================================================
# 2. DATE PREPARATION
# ============================================================

print("\nPreparing calendar months...")

df["shipping_limit_date"] = pd.to_datetime(
    df["shipping_limit_date"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "seller_id",
        "shipping_limit_date",
        "total_item_value",
    ]
).copy()

df["month"] = (
    df["shipping_limit_date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)


min_month = df["month"].min()
max_month = df["month"].max()

calendar_months = pd.date_range(
    min_month,
    max_month,
    freq="MS"
)

print(
    f"Calendar start               : "
    f"{min_month.date()}"
)

print(
    f"Calendar end                 : "
    f"{max_month.date()}"
)

print(
    f"Calendar months              : "
    f"{len(calendar_months)}"
)


# ============================================================
# 3. SELLER-MONTH AGGREGATION
# ============================================================

print("\nCreating seller-month activity table...")

active_month = (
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
        order_count=(
            "order_id",
            "nunique"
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
    )
)


# ============================================================
# 4. COMPLETE SELLER x CALENDAR MONTH PANEL
# ============================================================

print(
    "\nBuilding complete seller x "
    "calendar-month panel..."
)

sellers = active_month[
    "seller_id"
].drop_duplicates()

panel_index = pd.MultiIndex.from_product(
    [
        sellers,
        calendar_months,
    ],
    names=[
        "seller_id",
        "month",
    ],
)

seller_month = (
    active_month
    .set_index(
        [
            "seller_id",
            "month",
        ]
    )
    .reindex(panel_index)
    .reset_index()
)


# ============================================================
# 5. ZERO-ACTIVITY MONTHS
# ============================================================

numeric_zero_columns = [
    "transaction_value",
    "item_count",
    "order_count",
    "total_freight",
    "unique_products",
]

for column in numeric_zero_columns:

    seller_month[column] = (
        seller_month[column]
        .fillna(0)
    )


# Average price/freight are unavailable
# when there was no activity.
# Keep them missing initially.

seller_month["active"] = (
    seller_month["transaction_value"] > 0
).astype(int)


seller_month["avg_price"] = (
    seller_month["avg_price"]
    .fillna(0)
)

seller_month["avg_freight"] = (
    seller_month["avg_freight"]
    .fillna(0)
)


seller_month = seller_month.sort_values(
    [
        "seller_id",
        "month",
    ]
).reset_index(drop=True)


print(
    f"Complete panel observations    : "
    f"{len(seller_month):,}"
)

print(
    f"Active seller-months            : "
    f"{int(seller_month['active'].sum()):,}"
)

print(
    f"Inactive seller-months          : "
    f"{int((seller_month['active'] == 0).sum()):,}"
)


# ============================================================
# 6. HISTORICAL FEATURES
# ============================================================

print("\nCreating historical features...")

group = seller_month.groupby(
    "seller_id",
    group_keys=False
)


# ---- Lag features ----

for lag in [1, 2, 3]:

    seller_month[
        f"value_lag_{lag}"
    ] = (
        group["transaction_value"]
        .shift(lag)
    )


for lag in [1, 2, 3]:

    seller_month[
        f"orders_lag_{lag}"
    ] = (
        group["order_count"]
        .shift(lag)
    )


for lag in [1, 2, 3]:

    seller_month[
        f"items_lag_{lag}"
    ] = (
        group["item_count"]
        .shift(lag)
    )


# ---- Rolling value ----

seller_month[
    "rolling_3_value"
] = (
    group["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            3,
            min_periods=1
        )
        .mean()
    )
)


seller_month[
    "rolling_6_value"
] = (
    group["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            6,
            min_periods=1
        )
        .mean()
    )
)


seller_month[
    "rolling_12_value"
] = (
    group["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            12,
            min_periods=1
        )
        .mean()
    )
)


# ---- Rolling orders ----

seller_month[
    "rolling_3_orders"
] = (
    group["order_count"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            3,
            min_periods=1
        )
        .mean()
    )
)


seller_month[
    "rolling_6_orders"
] = (
    group["order_count"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            6,
            min_periods=1
        )
        .mean()
    )
)


# ---- Activity features ----

seller_month[
    "active_lag_1"
] = (
    group["active"]
    .shift(1)
)


seller_month[
    "active_lag_3_sum"
] = (
    group["active"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            3,
            min_periods=1
        )
        .sum()
    )
)


seller_month[
    "active_lag_6_sum"
] = (
    group["active"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            6,
            min_periods=1
        )
        .sum()
    )
)


# ============================================================
# 7. SELLER HISTORICAL FEATURES
# ============================================================

seller_month[
    "historical_value_before_month"
] = (
    group["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)


seller_month[
    "historical_orders_before_month"
] = (
    group["order_count"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .sum()
    )
)


seller_month[
    "historical_active_months"
] = (
    group["active"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .sum()
    )
)


# ============================================================
# 8. RECENCY FEATURE
# ============================================================

print("\nCreating seller recency features...")

seller_month[
    "months_since_activity"
] = 0


for seller_id, indices in seller_month.groupby(
    "seller_id"
).groups.items():

    activity_values = (
        seller_month
        .loc[indices, "active"]
        .values
    )

    recency = 0
    result = []

    for active in activity_values:

        if active == 1:

            recency = 0

        else:

            recency += 1

        result.append(recency)

    seller_month.loc[
        indices,
        "months_since_activity"
    ] = result


# ============================================================
# 9. CALENDAR FEATURES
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
# 10. TARGET
# ============================================================

print("\nCreating next-calendar-month target...")

seller_month[
    "target_next_month_value"
] = (
    group["transaction_value"]
    .shift(-1)
)


seller_month[
    "target_next_month_active"
] = (
    group["active"]
    .shift(-1)
)


# ============================================================
# 11. REMOVE LAST CALENDAR MONTH
# ============================================================

model_data = seller_month[
    seller_month["target_next_month_value"]
    .notna()
].copy()


# ============================================================
# 12. FEATURES
# ============================================================

feature_columns = [

    "value_lag_1",
    "value_lag_2",
    "value_lag_3",

    "orders_lag_1",
    "orders_lag_2",
    "orders_lag_3",

    "items_lag_1",
    "items_lag_2",
    "items_lag_3",

    "rolling_3_value",
    "rolling_6_value",
    "rolling_12_value",

    "rolling_3_orders",
    "rolling_6_orders",

    "active_lag_1",
    "active_lag_3_sum",
    "active_lag_6_sum",

    "historical_value_before_month",
    "historical_orders_before_month",
    "historical_active_months",

    "months_since_activity",

    "month_number",
    "quarter",
    "year",
]


# ============================================================
# 13. CLEAN FEATURES
# ============================================================

model_data[feature_columns] = (
    model_data[feature_columns]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
)

model_data[feature_columns] = (
    model_data[feature_columns]
    .fillna(0)
)


# ============================================================
# 14. TIME SPLIT
# ============================================================

unique_months = sorted(
    model_data["month"].unique()
)

n_months = len(unique_months)

if n_months < 12:

    raise ValueError(
        "At least 12 monthly periods are "
        "required for V2."
    )


train_end = int(
    n_months * 0.70
)

validation_end = int(
    n_months * 0.85
)


train_months = unique_months[
    :train_end
]

validation_months = unique_months[
    train_end:validation_end
]

test_months = unique_months[
    validation_end:
]


train = model_data[
    model_data["month"].isin(
        train_months
    )
].copy()

validation = model_data[
    model_data["month"].isin(
        validation_months
    )
].copy()

test = model_data[
    model_data["month"].isin(
        test_months
    )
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
# 15. TRAIN DATA
# ============================================================

X_train = train[
    feature_columns
]

X_validation = validation[
    feature_columns
]

X_test = test[
    feature_columns
]


y_train = train[
    "target_next_month_value"
]

y_validation = validation[
    "target_next_month_value"
]

y_test = test[
    "target_next_month_value"
]


# ============================================================
# 16. LOG TARGET
# ============================================================

print(
    "\nApplying log1p transformation "
    "to target..."
)

y_train_log = np.log1p(
    y_train
)


# ============================================================
# 17. TRAIN MODEL
# ============================================================

print(
    "\nTraining Random Forest V2..."
)

model = RandomForestRegressor(

    n_estimators=300,

    max_depth=14,

    min_samples_leaf=5,

    max_features="sqrt",

    random_state=42,

    n_jobs=-1,
)


model.fit(
    X_train,
    y_train_log
)


# ============================================================
# 18. PREDICTIONS
# ============================================================

validation_prediction = np.expm1(
    model.predict(
        X_validation
    )
)

test_prediction = np.expm1(
    model.predict(
        X_test
    )
)


# Prevent impossible negative values.

validation_prediction = np.maximum(
    validation_prediction,
    0
)

test_prediction = np.maximum(
    test_prediction,
    0
)


# ============================================================
# 19. BASELINE 1 — PREVIOUS MONTH
# ============================================================

baseline_previous_test = (
    test["value_lag_1"]
    .values
)


# ============================================================
# 20. BASELINE 2 — ROLLING 3 MONTH
# ============================================================

baseline_rolling3_test = (
    test["rolling_3_value"]
    .values
)


# ============================================================
# 21. BASELINE 3 — ROLLING 6 MONTH
# ============================================================

baseline_rolling6_test = (
    test["rolling_6_value"]
    .values
)


# ============================================================
# 22. EVALUATION
# ============================================================

model_validation_metrics = evaluate(
    y_validation,
    validation_prediction
)

model_test_metrics = evaluate(
    y_test,
    test_prediction
)


baseline_previous_metrics = evaluate(
    y_test,
    baseline_previous_test
)

baseline_rolling3_metrics = evaluate(
    y_test,
    baseline_rolling3_test
)

baseline_rolling6_metrics = evaluate(
    y_test,
    baseline_rolling6_test
)


# ============================================================
# 23. BASELINE COMPARISON
# ============================================================

baseline_results = {

    "previous_month": (
        baseline_previous_metrics
    ),

    "rolling_3_month": (
        baseline_rolling3_metrics
    ),

    "rolling_6_month": (
        baseline_rolling6_metrics
    ),
}


baseline_maes = {

    name: metrics["mae"]

    for name, metrics
    in baseline_results.items()
}


best_baseline_name = min(
    baseline_maes,
    key=baseline_maes.get
)

best_baseline_mae = (
    baseline_maes[
        best_baseline_name
    ]
)


model_mae = (
    model_test_metrics["mae"]
)


if best_baseline_mae > 0:

    improvement_percent = (

        (
            best_baseline_mae
            - model_mae
        )
        / best_baseline_mae
        * 100

    )

else:

    improvement_percent = 0


# ============================================================
# 24. FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({

    "feature": feature_columns,

    "importance":
        model.feature_importances_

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

        "importance":
            safe_float(
                row["importance"]
            ),
    }

    for _, row
    in feature_importance.iterrows()
]


# ============================================================
# 25. PREDICTION OUTPUT
# ============================================================

prediction_output = test[
    [
        "seller_id",
        "month",
        "value_lag_1",
        "rolling_3_value",
        "rolling_6_value",
        "months_since_activity",
    ]
].copy()


prediction_output[
    "actual_next_month_value"
] = y_test.values


prediction_output[
    "predicted_next_month_value"
] = test_prediction


prediction_output[
    "previous_month_baseline"
] = baseline_previous_test


prediction_output[
    "rolling_3_month_baseline"
] = baseline_rolling3_test


prediction_output[
    "rolling_6_month_baseline"
] = baseline_rolling6_test


prediction_output[
    "absolute_prediction_error"
] = (
    prediction_output[
        "actual_next_month_value"
    ]
    - prediction_output[
        "predicted_next_month_value"
    ]
).abs()


prediction_output[
    "prediction_month"
] = (
    prediction_output["month"]
    + pd.offsets.MonthBegin(1)
)


prediction_output.to_csv(
    PREDICTION_PATH,
    index=False
)


# ============================================================
# 26. MODEL VERDICT
# ============================================================

if improvement_percent >= 10:

    model_verdict = (
        "MEANINGFUL_BASELINE_IMPROVEMENT"
    )

elif improvement_percent > 0:

    model_verdict = (
        "MODEST_BASELINE_IMPROVEMENT"
    )

else:

    model_verdict = (
        "NO_BASELINE_IMPROVEMENT"
    )


# ============================================================
# 27. V1 BENCHMARK
# ============================================================

v1_report_path = (
    REPORT_DIR
    / "prediction_report.json"
)

v1_benchmark = None

if v1_report_path.exists():

    try:

        with open(
            v1_report_path,
            "r",
            encoding="utf-8"
        ) as file:

            v1_report = json.load(file)

        v1_test = v1_report.get(
            "test",
            {}
        )

        v1_benchmark = {

            "v1_model_mae":
                v1_test.get("model", {})
                .get("mae"),

            "v1_model_r2":
                v1_test.get("model", {})
                .get("r2"),

            "v1_baseline_mae":
                v1_test.get("baseline", {})
                .get("mae"),

            "v1_improvement_percent":
                v1_test.get(
                    "mae_improvement_percent"
                ),
        }

    except Exception:

        v1_benchmark = None


# ============================================================
# 28. REPORT
# ============================================================

report = {

    "engine": {

        "name":
            "ADIS Prediction Engine",

        "version":
            "2.0",

        "target":
            "Seller next-calendar-month "
            "transaction value",

    },


    "dataset": {

        "source":
            str(DATA_PATH),

        "raw_rows":
            int(len(df)),

        "panel_rows":
            int(len(seller_month)),

        "model_rows":
            int(len(model_data)),

        "unique_sellers":
            int(
                seller_month[
                    "seller_id"
                ].nunique()
            ),

        "calendar_months":
            int(len(calendar_months)),

        "active_seller_months":
            int(
                seller_month[
                    "active"
                ].sum()
            ),

        "inactive_seller_months":
            int(
                (
                    seller_month[
                        "active"
                    ] == 0
                ).sum()
            ),

    },


    "target": {

        "name":
            "target_next_month_value",

        "definition":
            "Transaction value generated "
            "by the seller in the next "
            "calendar month.",

        "zero_activity_months_explicit":
            True,

    },


    "features":
        feature_columns,


    "split": {

        "method":
            "strict_time_based",

        "train_periods":
            int(len(train_months)),

        "validation_periods":
            int(len(validation_months)),

        "test_periods":
            int(len(test_months)),

        "future_leakage_control":
            True,

    },


    "model": {

        "algorithm":
            "RandomForestRegressor",

        "target_transformation":
            "log1p",

        "inverse_transformation":
            "expm1",

        "n_estimators":
            300,

        "max_depth":
            14,

        "min_samples_leaf":
            5,

        "max_features":
            "sqrt",

        "random_state":
            42,

    },


    "validation": {

        "model":
            model_validation_metrics,

    },


    "test": {

        "model":
            model_test_metrics,

        "baselines":
            baseline_results,

        "best_baseline":
            best_baseline_name,

        "best_baseline_mae":
            safe_float(
                best_baseline_mae
            ),

        "mae_improvement_percent":
            safe_float(
                improvement_percent
            ),

    },


    "feature_importance":
        feature_importance_records,


    "v1_benchmark":
        v1_benchmark,


    "prediction_quality": {

        "verdict":
            model_verdict,

        "comparison_rule":
            "Model must outperform "
            "the best historical baseline "
            "on the unseen test period.",

    },


    "guardrails": [

        "Next-month target is calendar-based.",

        "Inactive seller-months are explicitly "
        "represented as zero activity.",

        "Target uses log1p transformation "
        "during model training.",

        "Strict time-based evaluation is used.",

        "Multiple naive baselines are evaluated.",

        "Prediction is not causation.",

        "Prediction accuracy does not imply "
        "business certainty.",

        "A model that fails to beat the "
        "baseline is not promoted.",

    ],


    "outputs": {

        "prediction_csv":
            str(PREDICTION_PATH),

        "report_json":
            str(REPORT_PATH),

    },

}


# ============================================================
# 29. SAVE REPORT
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
# 30. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 90)
print("PREDICTION ENGINE V2 COMPLETE")
print("=" * 90)

print(
    f"Model                         : "
    f"RandomForestRegressor"
)

print(
    f"Target                        : "
    f"Next calendar month"
)

print(
    f"Test MAE                      : "
    f"{model_test_metrics['mae']:,.2f}"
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
    f"Best baseline                 : "
    f"{best_baseline_name}"
)

print(
    f"Best baseline MAE             : "
    f"{best_baseline_mae:,.2f}"
)

print(
    f"MAE improvement vs best       : "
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