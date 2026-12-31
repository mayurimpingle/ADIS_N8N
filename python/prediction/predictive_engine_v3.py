import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)


# ============================================================
# ADIS PREDICTION ENGINE V3
# Two-stage seller next-calendar-month prediction
#
# Stage 1: Will the seller be active next month?
# Stage 2: If active, how much value will they generate?
#
# Final expected value =
# probability of activity × predicted value if active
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

REPORT_PATH = REPORT_DIR / "prediction_report_v3.json"
PREDICTION_PATH = REPORT_DIR / "seller_predictions_v3.csv"


def sf(value):
    if pd.isna(value):
        return None
    return float(value)


def regression_metrics(actual, prediction):
    return {
        "mae": sf(mean_absolute_error(actual, prediction)),
        "rmse": sf(
            np.sqrt(
                mean_squared_error(
                    actual,
                    prediction
                )
            )
        ),
        "r2": sf(r2_score(actual, prediction)),
    }


print("=" * 90)
print("ADIS PREDICTION ENGINE V3")
print("Two-Stage Seller Next-CALENDAR-MONTH Prediction")
print("=" * 90)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\nLoading featured dataset...")

df = pd.read_csv(DATA_PATH)

required_columns = [
    "seller_id",
    "shipping_limit_date",
    "price",
    "freight_value",
    "total_item_value",
    "product_id",
    "order_id",
]

missing = [
    c for c in required_columns
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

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

calendar_months = pd.date_range(
    df["month"].min(),
    df["month"].max(),
    freq="MS"
)

print(
    f"Rows loaded                  : {len(df):,}"
)

print(
    f"Calendar months              : {len(calendar_months)}"
)


# ============================================================
# 2. SELLER-MONTH PANEL
# ============================================================

print("\nCreating complete seller-month panel...")

active = (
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
        unique_products=(
            "product_id",
            "nunique"
        ),
    )
)

sellers = active["seller_id"].drop_duplicates()

panel_index = pd.MultiIndex.from_product(
    [
        sellers,
        calendar_months
    ],
    names=[
        "seller_id",
        "month"
    ]
)

panel = (
    active
    .set_index(
        ["seller_id", "month"]
    )
    .reindex(panel_index)
    .reset_index()
)

zero_columns = [
    "transaction_value",
    "item_count",
    "order_count",
    "unique_products"
]

for col in zero_columns:
    panel[col] = panel[col].fillna(0)

panel["avg_price"] = panel["avg_price"].fillna(0)
panel["avg_freight"] = panel["avg_freight"].fillna(0)

panel["active"] = (
    panel["transaction_value"] > 0
).astype(int)

panel = panel.sort_values(
    ["seller_id", "month"]
).reset_index(drop=True)

print(
    f"Complete seller-month rows   : {len(panel):,}"
)

print(
    f"Unique sellers               : "
    f"{panel['seller_id'].nunique():,}"
)

print(
    f"Active seller-months          : "
    f"{int(panel['active'].sum()):,}"
)

print(
    f"Inactive seller-months        : "
    f"{int((panel['active'] == 0).sum()):,}"
)


# ============================================================
# 3. HISTORICAL FEATURES
# ============================================================

print("\nCreating leakage-controlled historical features...")

g = panel.groupby("seller_id")

for lag in [1, 2, 3]:

    panel[f"value_lag_{lag}"] = (
        g["transaction_value"]
        .shift(lag)
    )

    panel[f"orders_lag_{lag}"] = (
        g["order_count"]
        .shift(lag)
    )

    panel[f"items_lag_{lag}"] = (
        g["item_count"]
        .shift(lag)
    )


panel["rolling_3_value"] = (
    g["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(3, min_periods=1)
        .mean()
    )
)

panel["rolling_6_value"] = (
    g["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(6, min_periods=1)
        .mean()
    )
)

panel["rolling_12_value"] = (
    g["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(12, min_periods=1)
        .mean()
    )
)

panel["rolling_3_orders"] = (
    g["order_count"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(3, min_periods=1)
        .mean()
    )
)

panel["rolling_6_orders"] = (
    g["order_count"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(6, min_periods=1)
        .mean()
    )
)

panel["active_lag_1"] = (
    g["active"].shift(1)
)

panel["active_lag_3_sum"] = (
    g["active"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(3, min_periods=1)
        .sum()
    )
)

panel["active_lag_6_sum"] = (
    g["active"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(6, min_periods=1)
        .sum()
    )
)

panel["historical_avg_value"] = (
    g["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)

panel["historical_total_value"] = (
    g["transaction_value"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .sum()
    )
)

panel["historical_active_months"] = (
    g["active"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .sum()
    )
)


# ============================================================
# 4. RECENCY
# ============================================================

print("\nCreating seller recency feature...")

panel["months_since_activity"] = 0

for _, indices in panel.groupby("seller_id").groups.items():

    values = (
        panel.loc[
            indices,
            "active"
        ]
        .to_numpy()
    )

    recency = 0
    result = []

    for value in values:

        if value == 1:
            recency = 0
        else:
            recency += 1

        result.append(recency)

    panel.loc[
        indices,
        "months_since_activity"
    ] = result


# ============================================================
# 5. CALENDAR FEATURES
# ============================================================

panel["month_number"] = (
    panel["month"].dt.month
)

panel["quarter"] = (
    panel["month"].dt.quarter
)

panel["year"] = (
    panel["month"].dt.year
)


# ============================================================
# 6. TARGETS
# ============================================================

print("\nCreating next-calendar-month targets...")

panel["target_next_value"] = (
    g["transaction_value"].shift(-1)
)

panel["target_next_active"] = (
    g["active"].shift(-1)
)

model_data = panel[
    panel["target_next_value"].notna()
].copy()


# ============================================================
# 7. FEATURES
# ============================================================

features = [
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

    "historical_avg_value",
    "historical_total_value",
    "historical_active_months",

    "months_since_activity",

    "month_number",
    "quarter",
    "year",
]

model_data[features] = (
    model_data[features]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .fillna(0)
)


# ============================================================
# 8. TIME SPLIT
# ============================================================

months = sorted(
    model_data["month"].unique()
)

n_months = len(months)

train_end = int(
    n_months * 0.70
)

validation_end = int(
    n_months * 0.85
)

train_months = months[
    :train_end
]

validation_months = months[
    train_end:validation_end
]

test_months = months[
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


X_train = train[features]
X_validation = validation[features]
X_test = test[features]


# ============================================================
# 9. STAGE 1 — ACTIVITY CLASSIFIER
# ============================================================

print("\n" + "-" * 90)
print("STAGE 1 — ACTIVITY CLASSIFIER")
print("-" * 90)

y_train_active = (
    train["target_next_active"]
    .astype(int)
)

y_validation_active = (
    validation["target_next_active"]
    .astype(int)
)

y_test_active = (
    test["target_next_active"]
    .astype(int)
)

classifier = RandomForestClassifier(
    n_estimators=300,
    max_depth=14,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training classifier...")

classifier.fit(
    X_train,
    y_train_active
)

validation_probability = (
    classifier
    .predict_proba(X_validation)[:, 1]
)

test_probability = (
    classifier
    .predict_proba(X_test)[:, 1]
)


# Select threshold ONLY on validation data.

best_threshold = 0.50
best_f1 = -1

for threshold in np.arange(
    0.10,
    0.91,
    0.05
):

    validation_prediction = (
        validation_probability >= threshold
    ).astype(int)

    current_f1 = f1_score(
        y_validation_active,
        validation_prediction,
        zero_division=0
    )

    if current_f1 > best_f1:

        best_f1 = current_f1
        best_threshold = float(
            threshold
        )


test_activity_prediction = (
    test_probability >= best_threshold
).astype(int)


activity_metrics = {

    "roc_auc": sf(
        roc_auc_score(
            y_test_active,
            test_probability
        )
    ),

    "accuracy": sf(
        accuracy_score(
            y_test_active,
            test_activity_prediction
        )
    ),

    "precision": sf(
        precision_score(
            y_test_active,
            test_activity_prediction,
            zero_division=0
        )
    ),

    "recall": sf(
        recall_score(
            y_test_active,
            test_activity_prediction,
            zero_division=0
        )
    ),

    "f1": sf(
        f1_score(
            y_test_active,
            test_activity_prediction,
            zero_division=0
        )
    ),

    "threshold": best_threshold
}


# Simple baseline:
# assume next-month activity equals last-month activity.

activity_baseline = (
    test["active_lag_1"]
    .fillna(0)
    .astype(int)
    .to_numpy()
)

activity_baseline_f1 = f1_score(
    y_test_active,
    activity_baseline,
    zero_division=0
)


print(
    f"Test ROC-AUC                 : "
    f"{activity_metrics['roc_auc']:.4f}"
)

print(
    f"Test F1                      : "
    f"{activity_metrics['f1']:.4f}"
)

print(
    f"Test Precision               : "
    f"{activity_metrics['precision']:.4f}"
)

print(
    f"Test Recall                  : "
    f"{activity_metrics['recall']:.4f}"
)

print(
    f"Selected threshold           : "
    f"{best_threshold:.2f}"
)

print(
    f"Baseline activity F1         : "
    f"{activity_baseline_f1:.4f}"
)


# ============================================================
# 10. STAGE 2 — CONDITIONAL VALUE MODEL
# ============================================================

print("\n" + "-" * 90)
print("STAGE 2 — CONDITIONAL VALUE REGRESSOR")
print("-" * 90)

positive_train = train[
    train["target_next_value"] > 0
].copy()

positive_test = test[
    test["target_next_value"] > 0
].copy()

print(
    f"Positive training targets     : "
    f"{len(positive_train):,}"
)

print(
    f"Positive test targets        : "
    f"{len(positive_test):,}"
)

value_model = RandomForestRegressor(
    n_estimators=300,
    max_depth=14,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

print("Training conditional value model...")

value_model.fit(
    positive_train[features],
    np.log1p(
        positive_train["target_next_value"]
    )
)

conditional_prediction = np.expm1(
    value_model.predict(
        X_test
    )
)

conditional_prediction = np.maximum(
    conditional_prediction,
    0
)


# ============================================================
# 11. COMBINED EXPECTED VALUE
# ============================================================

print("\n" + "-" * 90)
print("COMBINING TWO STAGES")
print("-" * 90)

actual_value = (
    test["target_next_value"]
    .to_numpy()
)

expected_value = (
    test_probability
    * conditional_prediction
)

hard_prediction = (
    test_activity_prediction
    * conditional_prediction
)


# ============================================================
# 12. BASELINES
# ============================================================

previous_month_baseline = (
    test["value_lag_1"]
    .fillna(0)
    .to_numpy()
)

rolling_3_baseline = (
    test["rolling_3_value"]
    .fillna(0)
    .to_numpy()
)

rolling_6_baseline = (
    test["rolling_6_value"]
    .fillna(0)
    .to_numpy()
)


model_metrics = regression_metrics(
    actual_value,
    expected_value
)

hard_metrics = regression_metrics(
    actual_value,
    hard_prediction
)

baseline_metrics = {

    "previous_month":
        regression_metrics(
            actual_value,
            previous_month_baseline
        ),

    "rolling_3_month":
        regression_metrics(
            actual_value,
            rolling_3_baseline
        ),

    "rolling_6_month":
        regression_metrics(
            actual_value,
            rolling_6_baseline
        ),
}


best_baseline_name = min(
    baseline_metrics,
    key=lambda name:
    baseline_metrics[name]["mae"]
)

best_baseline_mae = (
    baseline_metrics[
        best_baseline_name
    ]["mae"]
)

improvement = (
    (
        best_baseline_mae
        - model_metrics["mae"]
    )
    / best_baseline_mae
    * 100
)


if improvement >= 10:

    verdict = (
        "MEANINGFUL_BASELINE_IMPROVEMENT"
    )

elif improvement > 0:

    verdict = (
        "MODEST_BASELINE_IMPROVEMENT"
    )

else:

    verdict = (
        "NO_BASELINE_IMPROVEMENT"
    )


print(
    f"Combined Test MAE            : "
    f"{model_metrics['mae']:,.2f}"
)

print(
    f"Combined Test RMSE           : "
    f"{model_metrics['rmse']:,.2f}"
)

print(
    f"Combined Test R²             : "
    f"{model_metrics['r2']:.4f}"
)

print(
    f"Best baseline                : "
    f"{best_baseline_name}"
)

print(
    f"Best baseline MAE            : "
    f"{best_baseline_mae:,.2f}"
)

print(
    f"MAE improvement              : "
    f"{improvement:.2f}%"
)

print(
    f"Prediction verdict           : "
    f"{verdict}"
)


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

activity_importance = (
    pd.DataFrame(
        {
            "feature": features,
            "importance":
                classifier.feature_importances_
        }
    )
    .sort_values(
        "importance",
        ascending=False
    )
)

value_importance = (
    pd.DataFrame(
        {
            "feature": features,
            "importance":
                value_model.feature_importances_
        }
    )
    .sort_values(
        "importance",
        ascending=False
    )
)


# ============================================================
# 14. SAVE PREDICTIONS
# ============================================================

output = test[
    [
        "seller_id",
        "month",
        "value_lag_1",
        "rolling_3_value",
        "months_since_activity"
    ]
].copy()

output["actual_next_month_active"] = (
    y_test_active.to_numpy()
)

output["predicted_activity_probability"] = (
    test_probability
)

output["predicted_next_month_active"] = (
    test_activity_prediction
)

output["actual_next_month_value"] = (
    actual_value
)

output["predicted_value_if_active"] = (
    conditional_prediction
)

output["expected_next_month_value"] = (
    expected_value
)

output["previous_month_baseline"] = (
    previous_month_baseline
)

output["prediction_error"] = (
    actual_value
    - expected_value
)

output["absolute_error"] = (
    output["prediction_error"].abs()
)

output["prediction_month"] = (
    output["month"]
    + pd.offsets.MonthBegin(1)
)

output.to_csv(
    PREDICTION_PATH,
    index=False
)


# ============================================================
# 15. REPORT
# ============================================================

report = {

    "engine": {
        "name":
            "ADIS Prediction Engine",
        "version":
            "3.0",
        "architecture":
            "two_stage",
        "target":
            "seller next-calendar-month transaction value"
    },

    "dataset": {

        "raw_rows":
            int(len(df)),

        "panel_rows":
            int(len(panel)),

        "model_rows":
            int(len(model_data)),

        "unique_sellers":
            int(
                panel[
                    "seller_id"
                ].nunique()
            ),

        "active_seller_months":
            int(
                panel[
                    "active"
                ].sum()
            ),

        "inactive_seller_months":
            int(
                (
                    panel[
                        "active"
                    ] == 0
                ).sum()
            )
    },

    "split": {

        "method":
            "strict_time_based",

        "train_periods":
            len(train_months),

        "validation_periods":
            len(validation_months),

        "test_periods":
            len(test_months),

        "future_leakage_control":
            True
    },

    "stage_1_activity": {

        "model":
            "RandomForestClassifier",

        "metrics":
            activity_metrics,

        "baseline_f1":
            sf(activity_baseline_f1),

        "top_features": [
            {
                "feature":
                    row["feature"],
                "importance":
                    sf(row["importance"])
            }
            for _, row
            in activity_importance.head(15)
            .iterrows()
        ]
    },

    "stage_2_value": {

        "model":
            "RandomForestRegressor",

        "target_transformation":
            "log1p",

        "positive_training_rows":
            int(len(positive_train)),

        "positive_test_rows":
            int(len(positive_test))
    },

    "combined_prediction": {

        "formula":
            "P(active) * predicted_value_if_active",

        "metrics":
            model_metrics,

        "hard_stage_metrics":
            hard_metrics,

        "baselines":
            baseline_metrics,

        "best_baseline":
            best_baseline_name,

        "best_baseline_mae":
            sf(best_baseline_mae),

        "mae_improvement_percent":
            sf(improvement),

        "verdict":
            verdict
    },

    "guardrails": [

        "Activity and value are modeled separately.",

        "Next-calendar-month target is explicitly defined.",

        "Inactive seller-months are explicitly represented.",

        "Historical features use only information available before prediction.",

        "Classification threshold is selected on validation data.",

        "Value model is trained only on positive future values.",

        "Strict time-based evaluation is used.",

        "Model must beat an appropriate baseline before promotion.",

        "Prediction is not causation.",

        "Prediction does not imply certainty."
    ],

    "outputs": {

        "report":
            str(REPORT_PATH),

        "predictions":
            str(PREDICTION_PATH)
    }
}


with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 90)
print("PREDICTION ENGINE V3 COMPLETE")
print("=" * 90)

print(
    f"Architecture                  : Two-stage"
)

print(
    f"Activity ROC-AUC              : "
    f"{activity_metrics['roc_auc']:.4f}"
)

print(
    f"Activity F1                   : "
    f"{activity_metrics['f1']:.4f}"
)

print(
    f"Combined Test MAE             : "
    f"{model_metrics['mae']:,.2f}"
)

print(
    f"Best baseline                 : "
    f"{best_baseline_name}"
)

print(
    f"Baseline MAE                  : "
    f"{best_baseline_mae:,.2f}"
)

print(
    f"MAE improvement               : "
    f"{improvement:.2f}%"
)

print(
    f"Prediction verdict            : "
    f"{verdict}"
)

print("\nTop activity features:")

for i, (_, row) in enumerate(
    activity_importance.head(10).iterrows(),
    start=1
):

    print(
        f"{i:>2}. "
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