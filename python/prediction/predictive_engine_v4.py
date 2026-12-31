# ============================================================
# ADIS PREDICTION ENGINE V4
# ============================================================
# Next Calendar Month Seller Transaction Value Forecasting
# ============================================================

import os
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\jyoti\OneDrive\Desktop\ADIS"

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "featured_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "prediction"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "seller_predictions_v4.csv"
)

FINAL_FORECAST_PATH = os.path.join(
    OUTPUT_DIR,
    "seller_final_forecast_v4.csv"
)

SUMMARY_PATH = os.path.join(
    OUTPUT_DIR,
    "prediction_summary_v4.csv"
)

REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "prediction_report_v4.json"
)

RANDOM_STATE = 42


# ============================================================
# HELPERS
# ============================================================

def safe_rmse(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    return float(
        np.sqrt(
            np.mean(
                (actual - predicted) ** 2
            )
        )
    )


def mape_nonzero(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    mask = actual != 0

    if not mask.any():
        return 0.0

    return float(
        np.mean(
            np.abs(
                (
                    actual[mask]
                    -
                    predicted[mask]
                )
                /
                actual[mask]
            )
        )
        * 100
    )


# ============================================================
# START
# ============================================================

print("=" * 90)
print("ADIS PREDICTION ENGINE V4")
print("Strict Next-Calendar-Month Forecasting")
print("=" * 90)


# ============================================================
# LOAD DATA
# ============================================================

if not os.path.exists(DATA_PATH):

    raise FileNotFoundError(
        f"Dataset not found:\n{DATA_PATH}"
    )


df = pd.read_csv(
    DATA_PATH
)

print(
    f"\nDataset loaded: {len(df):,} rows"
)


# ============================================================
# DATE
# ============================================================

if "shipping_limit_date" not in df.columns:

    raise RuntimeError(
        "shipping_limit_date column not found."
    )


df["shipping_limit_date"] = pd.to_datetime(
    df["shipping_limit_date"],
    errors="coerce"
)


df = df.dropna(
    subset=["shipping_limit_date"]
).copy()


df["month"] = (
    df["shipping_limit_date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)


# ============================================================
# BUSINESS PERIOD
# ============================================================

BUSINESS_START = pd.Timestamp(
    "2016-08-01"
)

BUSINESS_END = pd.Timestamp(
    "2018-12-01"
)

df = df[
    (
        df["month"] >= BUSINESS_START
    )
    &
    (
        df["month"] <= BUSINESS_END
    )
].copy()

print(
    f"Business-period rows: {len(df):,}"
)


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "seller_id",
    "order_id",
    "price"
]

missing_columns = [
    col
    for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise RuntimeError(
        f"Missing required columns: {missing_columns}"
    )


# ============================================================
# TRANSACTION VALUE
# ============================================================

if "total_item_value" in df.columns:

    df["transaction_value"] = pd.to_numeric(
        df["total_item_value"],
        errors="coerce"
    )

else:

    df["transaction_value"] = pd.to_numeric(
        df["price"],
        errors="coerce"
    )


df["transaction_value"] = (
    df["transaction_value"]
    .fillna(0)
)


# ============================================================
# MONTHLY SELLER DATA
# ============================================================

monthly = (
    df.groupby(
        [
            "seller_id",
            "month"
        ],
        as_index=False
    )
    .agg(
        value=(
            "transaction_value",
            "sum"
        ),
        orders=(
            "order_id",
            "nunique"
        ),
        items=(
            "seller_id",
            "size"
        )
    )
)


monthly = monthly[
    monthly["value"] >= 0
].copy()


monthly = monthly.sort_values(
    [
        "seller_id",
        "month"
    ]
).reset_index(
    drop=True
)


print(
    f"Active seller-months: {len(monthly):,}"
)

print(
    f"Unique sellers: "
    f"{monthly['seller_id'].nunique():,}"
)


# ============================================================
# HISTORICAL FEATURES
# ============================================================

monthly["value_lag_1"] = (
    monthly
    .groupby("seller_id")["value"]
    .shift(1)
)

monthly["value_lag_2"] = (
    monthly
    .groupby("seller_id")["value"]
    .shift(2)
)

monthly["value_lag_3"] = (
    monthly
    .groupby("seller_id")["value"]
    .shift(3)
)

monthly["orders_lag_1"] = (
    monthly
    .groupby("seller_id")["orders"]
    .shift(1)
)

monthly["orders_lag_2"] = (
    monthly
    .groupby("seller_id")["orders"]
    .shift(2)
)

monthly["items_lag_1"] = (
    monthly
    .groupby("seller_id")["items"]
    .shift(1)
)


# ============================================================
# ROLLING FEATURES
# ============================================================

monthly["rolling_3_value"] = (
    monthly
    .groupby("seller_id")["value"]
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

monthly["rolling_3_orders"] = (
    monthly
    .groupby("seller_id")["orders"]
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

monthly["rolling_3_items"] = (
    monthly
    .groupby("seller_id")["items"]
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


# ============================================================
# TREND
# ============================================================

monthly["value_trend"] = (
    monthly["value_lag_1"]
    -
    monthly["value_lag_2"]
)

monthly["orders_trend"] = (
    monthly["orders_lag_1"]
    -
    monthly["orders_lag_2"]
)


# ============================================================
# SELLER AGE
# ============================================================

first_month = (
    monthly
    .groupby("seller_id")["month"]
    .transform("min")
)

monthly["seller_age_months"] = (
    (
        monthly["month"].dt.year
        -
        first_month.dt.year
    )
    * 12
    +
    (
        monthly["month"].dt.month
        -
        first_month.dt.month
    )
)


# ============================================================
# MONTH NUMBER
# ============================================================

monthly["month_number"] = (
    monthly["month"].dt.month
)


# ============================================================
# STRICT CALENDAR TARGET CONSTRUCTION
# ============================================================
#
# IMPORTANT:
#
# Feature month T
#       |
#       v
# Target month T + 1 calendar month
#
# We DO NOT use shift(-1).
#
# This prevents:
#
# 2018-04 -> 2018-06
#
# when 2018-05 is missing.
#
# ============================================================

monthly["target_month"] = (
    monthly["month"]
    +
    pd.DateOffset(months=1)
)


# ============================================================
# TARGET LOOKUP
# ============================================================

target_lookup = monthly[
    [
        "seller_id",
        "month",
        "value"
    ]
].copy()


target_lookup = target_lookup.rename(
    columns={
        "month":
            "target_month",
        "value":
            "target"
    }
)


# ============================================================
# MERGE EXACT CALENDAR NEXT MONTH
# ============================================================

model = monthly.merge(
    target_lookup,
    on=[
        "seller_id",
        "target_month"
    ],
    how="left",
    validate="one_to_one"
)


# ============================================================
# KEEP ONLY REAL NEXT CALENDAR MONTH TARGETS
# ============================================================

model = model[
    model["target"].notna()
].copy()


# ============================================================
# TARGET TRANSFORM
# ============================================================

model["target_log"] = np.log1p(
    model["target"]
)


# ============================================================
# HARD TARGET ALIGNMENT CHECK
# ============================================================

model["_expected_target_month"] = (
    model["month"]
    +
    pd.DateOffset(months=1)
)


misaligned = model[
    model["target_month"]
    !=
    model["_expected_target_month"]
].copy()


if not misaligned.empty:

    raise RuntimeError(
        "TARGET ALIGNMENT FAILURE: "
        f"{len(misaligned):,} rows are not "
        "feature_month -> next_calendar_month."
    )


model.drop(
    columns=["_expected_target_month"],
    inplace=True
)


print(
    f"Calendar-aligned model rows: {len(model):,}"
)


# ============================================================
# FEATURE LIST
# ============================================================

feature_cols = [

    "value_lag_1",

    "value_lag_2",

    "value_lag_3",

    "orders_lag_1",

    "orders_lag_2",

    "items_lag_1",

    "rolling_3_value",

    "rolling_3_orders",

    "rolling_3_items",

    "value_trend",

    "orders_trend",

    "seller_age_months",

    "month_number"

]


# ============================================================
# EVALUATION TARGET MONTHS
# ============================================================

evaluation_target_months = sorted(
    model["target_month"].unique()
)


evaluation_target_months = [

    month

    for month in evaluation_target_months

    if month < BUSINESS_END

]


if len(evaluation_target_months) < 6:

    raise RuntimeError(
        "Insufficient evaluation months."
    )


test_months = (
    evaluation_target_months[-6:]
)


print(
    "\nROLLING-ORIGIN EVALUATION"
)

print(
    "Strict rule: "
    "feature month T -> target month T+1"
)


# ============================================================
# EVALUATION
# ============================================================

all_predictions = []

fold_metrics = []


for target_month in test_months:

    expected_feature_month = (
        target_month
        -
        pd.DateOffset(months=1)
    )


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train = model[
        model["target_month"]
        <
        target_month
    ].copy()


    # --------------------------------------------------------
    # TEST
    # --------------------------------------------------------
    #
    # CRITICAL:
    #
    # The test rows MUST belong to:
    #
    # target_month = feature_month + 1
    #
    # --------------------------------------------------------

    test = model[
        (
            model["target_month"]
            ==
            target_month
        )
        &
        (
            model["month"]
            ==
            expected_feature_month
        )
    ].copy()


    if len(train) < 100:

        continue


    if test.empty:

        continue


    # --------------------------------------------------------
    # FINAL ALIGNMENT ASSERTION
    # --------------------------------------------------------

    test_expected = (
        test["month"]
        +
        pd.DateOffset(months=1)
    )


    if not (
        test["target_month"]
        ==
        test_expected
    ).all():

        raise RuntimeError(
            f"Fold alignment failed for "
            f"{target_month.strftime('%Y-%m')}."
        )


    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    X_train = (
        train[feature_cols]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0)
    )


    X_test = (
        test[feature_cols]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0)
    )


    y_train = train[
        "target_log"
    ]


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    rf = RandomForestRegressor(

        n_estimators=300,

        max_depth=10,

        min_samples_leaf=5,

        random_state=RANDOM_STATE,

        n_jobs=-1
    )


    rf.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    pred_log = rf.predict(
        X_test
    )


    pred = np.maximum(
        0,
        np.expm1(pred_log)
    )


    actual = (
        test["target"]
        .to_numpy()
    )


    # --------------------------------------------------------
    # BASELINE 1
    # --------------------------------------------------------
    #
    # Previous calendar-month value.
    #
    # Because test.month is T and target is T+1,
    # test.value is the previous calendar-month value.
    #
    # --------------------------------------------------------

    baseline_previous = (
        test["value"]
        .fillna(0)
        .to_numpy()
    )


    # --------------------------------------------------------
    # BASELINE 2
    # --------------------------------------------------------

    baseline_3month = (

        test["rolling_3_value"]
        .fillna(
            test["value"]
        )
        .to_numpy()
    )


    # --------------------------------------------------------
    # BASELINE 3
    # --------------------------------------------------------

    seasonal_values = []


    for _, row in test.iterrows():

        previous_year_month = (
            row["month"]
            -
            pd.DateOffset(
                years=1
            )
        )


        previous_year = model[
            (
                model["seller_id"]
                ==
                row["seller_id"]
            )
            &
            (
                model["month"]
                ==
                previous_year_month
            )
        ]


        if not previous_year.empty:

            seasonal_values.append(
                float(
                    previous_year.iloc[0][
                        "value"
                    ]
                )
            )

        else:

            seasonal_values.append(
                float(
                    row["value"]
                )
            )


    baseline_seasonal = np.asarray(
        seasonal_values,
        dtype=float
    )


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    fold = {

        "target_month":
            str(target_month),

        "feature_month":
            str(expected_feature_month),

        "train_rows":
            int(len(train)),

        "test_rows":
            int(len(test)),

        "model_mae":
            float(
                mean_absolute_error(
                    actual,
                    pred
                )
            ),

        "model_rmse":
            safe_rmse(
                actual,
                pred
            ),

        "model_mape":
            mape_nonzero(
                actual,
                pred
            ),

        "baseline_previous_month_mae":
            float(
                mean_absolute_error(
                    actual,
                    baseline_previous
                )
            ),

        "baseline_3month_mae":
            float(
                mean_absolute_error(
                    actual,
                    baseline_3month
                )
            ),

        "baseline_seasonal_mae":
            float(
                mean_absolute_error(
                    actual,
                    baseline_seasonal
                )
            )

    }


    fold_metrics.append(
        fold
    )


    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    temp = test[
        [
            "seller_id",
            "month",
            "target_month",
            "value",
            "target"
        ]
    ].copy()


    temp["prediction"] = pred


    temp[
        "baseline_previous_month"
    ] = baseline_previous


    temp[
        "baseline_3month"
    ] = baseline_3month


    temp[
        "baseline_seasonal"
    ] = baseline_seasonal


    temp["fold"] = str(
        target_month
    )


    all_predictions.append(
        temp
    )


    print(

        f"{target_month.strftime('%Y-%m')} | "

        f"feature="
        f"{expected_feature_month.strftime('%Y-%m')} | "

        f"train={len(train):5d} | "

        f"test={len(test):4d} | "

        f"model MAE="
        f"{fold['model_mae']:.2f} | "

        f"prev="
        f"{fold['baseline_previous_month_mae']:.2f} | "

        f"3m="
        f"{fold['baseline_3month_mae']:.2f} | "

        f"seasonal="
        f"{fold['baseline_seasonal_mae']:.2f}"
    )


# ============================================================
# COMBINE EVALUATION
# ============================================================

if not all_predictions:

    raise RuntimeError(
        "No evaluation predictions generated."
    )


predictions = pd.concat(
    all_predictions,
    ignore_index=True
)


# ============================================================
# FINAL EVALUATION ALIGNMENT CHECK
# ============================================================

predictions["month"] = pd.to_datetime(
    predictions["month"]
)

predictions["target_month"] = pd.to_datetime(
    predictions["target_month"]
)


predictions["_expected_target_month"] = (
    predictions["month"]
    +
    pd.DateOffset(months=1)
)


misaligned_predictions = predictions[
    predictions["target_month"]
    !=
    predictions["_expected_target_month"]
].copy()


if not misaligned_predictions.empty:

    raise RuntimeError(
        "FINAL EVALUATION ALIGNMENT FAILURE: "
        f"{len(misaligned_predictions):,} rows."
    )


predictions.drop(
    columns=["_expected_target_month"],
    inplace=True
)


# ============================================================
# OVERALL METRICS
# ============================================================

actual = predictions[
    "target"
]

pred = predictions[
    "prediction"
]

previous = predictions[
    "baseline_previous_month"
]

three_month = predictions[
    "baseline_3month"
]

seasonal = predictions[
    "baseline_seasonal"
]


model_mae = float(
    mean_absolute_error(
        actual,
        pred
    )
)


model_rmse = safe_rmse(
    actual,
    pred
)


model_r2 = float(
    r2_score(
        actual,
        pred
    )
)


model_mape = mape_nonzero(
    actual,
    pred
)


previous_mae = float(
    mean_absolute_error(
        actual,
        previous
    )
)


three_month_mae = float(
    mean_absolute_error(
        actual,
        three_month
    )
)


seasonal_mae = float(
    mean_absolute_error(
        actual,
        seasonal
    )
)


baseline_dict = {

    "previous_month":
        previous_mae,

    "three_month_average":
        three_month_mae,

    "seasonal":
        seasonal_mae
}


best_baseline_name = min(
    baseline_dict,
    key=baseline_dict.get
)


best_baseline_mae = (
    baseline_dict[
        best_baseline_name
    ]
)


improvement = (

    (
        best_baseline_mae
        -
        model_mae
    )

    /

    best_baseline_mae

    *

    100
)


if (
    model_mae
    <=
    best_baseline_mae * 0.95
):

    verdict = "ACCEPT"

else:

    verdict = (
        "NO_BASELINE_IMPROVEMENT"
    )


# ============================================================
# FINAL DECEMBER FORECAST
# ============================================================

FINAL_FEATURE_MONTH = pd.Timestamp(
    "2018-11-01"
)

FINAL_FORECAST_MONTH = pd.Timestamp(
    "2018-12-01"
)


if (
    FINAL_FORECAST_MONTH
    !=
    FINAL_FEATURE_MONTH
    +
    pd.DateOffset(months=1)
):

    raise RuntimeError(
        "Final forecast is not the next calendar month."
    )


# ============================================================
# FINAL TRAINING DATA
# ============================================================

final_train = model[
    model["target_month"]
    <
    FINAL_FORECAST_MONTH
].copy()


if final_train.empty:

    raise RuntimeError(
        "Final training dataset is empty."
    )


# ============================================================
# FINAL FORECAST SELLERS
# ============================================================

final_target = monthly[
    monthly["month"]
    ==
    FINAL_FEATURE_MONTH
].copy()


if final_target.empty:

    raise RuntimeError(
        "No sellers found in November 2018."
    )


# ============================================================
# FINAL FEATURES
# ============================================================

X_final_train = (
    final_train[feature_cols]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .fillna(0)
)


X_final_target = (
    final_target[feature_cols]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .fillna(0)
)


# ============================================================
# FINAL MODEL
# ============================================================

final_model = RandomForestRegressor(

    n_estimators=300,

    max_depth=10,

    min_samples_leaf=5,

    random_state=RANDOM_STATE,

    n_jobs=-1
)


final_model.fit(
    X_final_train,
    final_train["target_log"]
)


# ============================================================
# FINAL PREDICTION
# ============================================================

final_pred_log = (
    final_model.predict(
        X_final_target
    )
)


final_pred = np.maximum(
    0,
    np.expm1(final_pred_log)
)


# ============================================================
# OFFICIAL FINAL FORECAST
# ============================================================

final_forecast = final_target[
    [
        "seller_id",
        "month",
        "value"
    ]
].copy()


final_forecast = final_forecast.rename(
    columns={

        "month":
            "feature_month",

        "value":
            "last_known_month_value"
    }
)


final_forecast[
    "forecast_month"
] = FINAL_FORECAST_MONTH


final_forecast[
    "prediction"
] = final_pred


# ============================================================
# FINAL FORECAST ALIGNMENT CHECK
# ============================================================

if not (
    pd.to_datetime(
        final_forecast["forecast_month"]
    )
    ==
    pd.to_datetime(
        final_forecast["feature_month"]
    )
    +
    pd.DateOffset(months=1)
).all():

    raise RuntimeError(
        "Final forecast month alignment failed."
    )


# ============================================================
# VALIDATE FINAL FORECAST
# ============================================================

if final_forecast.empty:

    raise RuntimeError(
        "Final forecast is empty."
    )


if final_forecast[
    "seller_id"
].duplicated().any():

    raise RuntimeError(
        "Duplicate sellers in final forecast."
    )


if final_forecast[
    "prediction"
].isna().any():

    raise RuntimeError(
        "Missing predictions in final forecast."
    )


if (
    final_forecast[
        "prediction"
    ]
    <
    0
).any():

    raise RuntimeError(
        "Negative predictions in final forecast."
    )


# ============================================================
# OFFICIAL METRICS
# ============================================================

final_seller_count = int(
    final_forecast[
        "seller_id"
    ].nunique()
)


final_total = float(
    final_forecast[
        "prediction"
    ].sum()
)


final_mean = float(
    final_forecast[
        "prediction"
    ].mean()
)


final_median = float(
    final_forecast[
        "prediction"
    ].median()
)


# ============================================================
# SAVE OFFICIAL FINAL FORECAST
# ============================================================

final_forecast.to_csv(
    FINAL_FORECAST_PATH,
    index=False
)


# ============================================================
# RELOAD OFFICIAL CSV
# ============================================================

official_forecast = pd.read_csv(
    FINAL_FORECAST_PATH
)


# ============================================================
# CSV VALIDATION
# ============================================================

required_final_columns = [

    "seller_id",

    "feature_month",

    "forecast_month",

    "last_known_month_value",

    "prediction"

]


missing_final_columns = [

    col

    for col in required_final_columns

    if col not in official_forecast.columns

]


if missing_final_columns:

    raise RuntimeError(
        "Missing final forecast columns: "
        f"{missing_final_columns}"
    )


if official_forecast[
    "seller_id"
].duplicated().any():

    raise RuntimeError(
        "Duplicate seller IDs in official CSV."
    )


if official_forecast[
    "prediction"
].isna().any():

    raise RuntimeError(
        "Missing predictions in official CSV."
    )


if (
    official_forecast[
        "prediction"
    ]
    <
    0
).any():

    raise RuntimeError(
        "Negative predictions in official CSV."
    )


# ============================================================
# CSV ALIGNMENT VALIDATION
# ============================================================

official_forecast[
    "feature_month"
] = pd.to_datetime(
    official_forecast[
        "feature_month"
    ]
)


official_forecast[
    "forecast_month"
] = pd.to_datetime(
    official_forecast[
        "forecast_month"
    ]
)


official_expected_forecast = (
    official_forecast[
        "feature_month"
    ]
    +
    pd.DateOffset(months=1)
)


if not (
    official_forecast[
        "forecast_month"
    ]
    ==
    official_expected_forecast
).all():

    raise RuntimeError(
        "Official CSV contains invalid "
        "feature -> forecast month alignment."
    )


# ============================================================
# CSV METRICS
# ============================================================

csv_seller_count = int(
    official_forecast[
        "seller_id"
    ].nunique()
)


csv_total = float(
    official_forecast[
        "prediction"
    ].sum()
)


csv_mean = float(
    official_forecast[
        "prediction"
    ].mean()
)


csv_median = float(
    official_forecast[
        "prediction"
    ].median()
)


# ============================================================
# RECONCILIATION
# ============================================================

if csv_seller_count != final_seller_count:

    raise RuntimeError(
        "Seller count reconciliation failed."
    )


if not np.isclose(
    csv_total,
    final_total,
    rtol=1e-10,
    atol=1e-8
):

    raise RuntimeError(
        "Forecast total reconciliation failed."
    )


if not np.isclose(
    csv_mean,
    final_mean,
    rtol=1e-10,
    atol=1e-8
):

    raise RuntimeError(
        "Forecast mean reconciliation failed."
    )


if not np.isclose(
    csv_median,
    final_median,
    rtol=1e-10,
    atol=1e-8
):

    raise RuntimeError(
        "Forecast median reconciliation failed."
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

feature_importance = (

    pd.DataFrame({

        "feature":
            feature_cols,

        "importance":
            final_model.feature_importances_

    })

    .sort_values(
        "importance",
        ascending=False
    )
)


# ============================================================
# SAVE EVALUATION CSV
# ============================================================

predictions.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# ============================================================
# SUMMARY CSV
# ============================================================

summary = pd.DataFrame(

    [

        (
            "evaluation_rows",
            len(predictions)
        ),

        (
            "evaluation_folds",
            len(fold_metrics)
        ),

        (
            "model_mae",
            model_mae
        ),

        (
            "model_rmse",
            model_rmse
        ),

        (
            "model_r2",
            model_r2
        ),

        (
            "model_mape_percent",
            model_mape
        ),

        (
            "best_baseline",
            best_baseline_name
        ),

        (
            "best_baseline_mae",
            best_baseline_mae
        ),

        (
            "mae_improvement_percent",
            improvement
        ),

        (
            "final_feature_month",
            str(
                FINAL_FEATURE_MONTH.date()
            )
        ),

        (
            "final_forecast_month",
            str(
                FINAL_FORECAST_MONTH.date()
            )
        ),

        (
            "final_forecast_sellers",
            csv_seller_count
        ),

        (
            "final_forecast_total",
            csv_total
        ),

        (
            "final_forecast_mean",
            csv_mean
        ),

        (
            "final_forecast_median",
            csv_median
        )

    ],

    columns=[
        "metric",
        "value"
    ]
)


summary.to_csv(
    SUMMARY_PATH,
    index=False
)


# ============================================================
# JSON REPORT
# ============================================================

report = {

    "engine":
        "ADIS Prediction Engine V4",

    "version":
        "4.1",

    "task":
        "Next-calendar-month seller "
        "transaction value forecasting",

    "data": {

        "rows_used":
            int(len(df)),

        "business_start":
            str(
                BUSINESS_START.date()
            ),

        "business_end":
            str(
                BUSINESS_END.date()
            ),

        "active_seller_months":
            int(len(monthly)),

        "unique_sellers":
            int(
                monthly[
                    "seller_id"
                ].nunique()
            )

    },

    "methodology": {

        "forecast_type":
            "next_calendar_month",

        "target_alignment":
            "month_t_features_predict_month_t_plus_1",

        "target_construction":
            "exact_seller_calendar_month_lookup",

        "shift_target_used":
            False,

        "active_seller_cohort":
            True,

        "rolling_origin_evaluation":
            True,

        "strict_time_ordering":
            True,

        "target_transform":
            "log1p",

        "model":
            "RandomForestRegressor",

        "n_estimators":
            300,

        "max_depth":
            10,

        "min_samples_leaf":
            5

    },

    "evaluation": {

        "target_months":
            [
                str(x)
                for x in test_months
            ],

        "folds":
            fold_metrics,

        "evaluation_rows":
            int(
                len(predictions)
            ),

        "model_mae":
            model_mae,

        "model_rmse":
            model_rmse,

        "model_r2":
            model_r2,

        "model_mape_percent":
            model_mape,

        "baselines":
            baseline_dict,

        "best_baseline":
            best_baseline_name,

        "best_baseline_mae":
            best_baseline_mae,

        "mae_improvement_percent":
            improvement

    },

    "feature_importance":
        feature_importance.to_dict(
            "records"
        ),

    "final_forecast": {

        "feature_month":
            str(
                FINAL_FEATURE_MONTH.date()
            ),

        "forecast_month":
            str(
                FINAL_FORECAST_MONTH.date()
            ),

        "seller_count":
            csv_seller_count,

        "total_predicted_value":
            csv_total,

        "mean_predicted_value":
            csv_mean,

        "median_predicted_value":
            csv_median,

        "source_file":
            "seller_final_forecast_v4.csv",

        "prediction_type":
            "final_model_retrained_next_calendar_month_forecast"

    },

    "validation": {

        "calendar_month_target_alignment":
            True,

        "evaluation_target_alignment":
            True,

        "final_forecast_alignment":
            True,

        "final_csv_reconciled":
            True,

        "one_row_per_seller":
            True,

        "no_missing_predictions":
            True,

        "no_negative_predictions":
            True,

        "forecast_month_after_feature_month":
            True

    },

    "verdict":
        verdict

}


# ============================================================
# WRITE REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=2,
        default=str
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print(
    "\n"
    +
    "=" * 90
)

print(
    "FINAL FORECAST RECONCILIATION: PASS"
)

print(
    f"Feature month          : "
    f"{FINAL_FEATURE_MONTH.strftime('%Y-%m')}"
)

print(
    f"Forecast month         : "
    f"{FINAL_FORECAST_MONTH.strftime('%Y-%m')}"
)

print(
    f"Final sellers          : "
    f"{csv_seller_count:,}"
)

print(
    f"Final total            : "
    f"{csv_total:.2f}"
)

print(
    f"Final mean             : "
    f"{csv_mean:.2f}"
)

print(
    f"Final median           : "
    f"{csv_median:.2f}"
)


print(
    "\n"
    +
    "=" * 90
)

print(
    "V4 FINAL RESULTS"
)

print(
    "=" * 90
)

print(
    f"Evaluation rows       : "
    f"{len(predictions):,}"
)

print(
    f"Evaluation folds      : "
    f"{len(fold_metrics)}"
)

print(
    f"Model MAE             : "
    f"{model_mae:.2f}"
)

print(
    f"Model RMSE            : "
    f"{model_rmse:.2f}"
)

print(
    f"Model R2              : "
    f"{model_r2:.4f}"
)

print(
    f"Model MAPE            : "
    f"{model_mape:.2f}%"
)

print(
    f"Best baseline         : "
    f"{best_baseline_name}"
)

print(
    f"Best baseline MAE     : "
    f"{best_baseline_mae:.2f}"
)

print(
    f"MAE improvement       : "
    f"{improvement:.2f}%"
)

print(
    f"Prediction verdict    : "
    f"{verdict}"
)


print(
    "\nTop features:"
)


for row in feature_importance.head(
    10
).itertuples(
    index=False
):

    print(
        f"{row.feature:<28}"
        f"{row.importance:.4f}"
    )


print(
    "\nOFFICIAL FINAL FORECAST"
)

print(
    f"Feature month          : "
    f"{FINAL_FEATURE_MONTH.strftime('%Y-%m')}"
)

print(
    f"Forecast month         : "
    f"{FINAL_FORECAST_MONTH.strftime('%Y-%m')}"
)

print(
    f"Sellers forecasted     : "
    f"{csv_seller_count:,}"
)

print(
    f"Total predicted value  : "
    f"{csv_total:.2f}"
)


print(
    "\nFiles:"
)

print(
    f"Evaluation predictions : "
    f"{PREDICTIONS_PATH}"
)

print(
    f"Official final forecast: "
    f"{FINAL_FORECAST_PATH}"
)

print(
    f"JSON                   : "
    f"{REPORT_PATH}"
)

print(
    f"CSV summary            : "
    f"{SUMMARY_PATH}"
)

print(
    "=" * 90
)