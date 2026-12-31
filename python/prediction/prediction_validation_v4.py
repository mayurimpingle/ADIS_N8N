# ============================================================
# ADIS PREDICTION VALIDATION ENGINE V4
# ============================================================
#
# Purpose:
# Validate and harden ADIS Prediction Engine V4.
#
# This validator is specifically designed for:
#
# Feature month T
#       ↓
# Forecast target month T + 1 calendar month
#
# It validates:
# 1. Evaluation prediction integrity
# 2. Calendar-month target alignment
# 3. Rolling-origin evaluation
# 4. Baseline improvement
# 5. Final forecast integrity
# 6. JSON ↔ CSV reconciliation
# 7. Population consistency
# 8. Prediction quality
# 9. Production readiness
#
# ============================================================

import os
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"C:\Users\jyoti\OneDrive\Desktop\ADIS"

PREDICTION_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "prediction"
)

PREDICTIONS_PATH = os.path.join(
    PREDICTION_DIR,
    "seller_predictions_v4.csv"
)

FINAL_FORECAST_PATH = os.path.join(
    PREDICTION_DIR,
    "seller_final_forecast_v4.csv"
)

REPORT_PATH = os.path.join(
    PREDICTION_DIR,
    "prediction_report_v4.json"
)

SUMMARY_PATH = os.path.join(
    PREDICTION_DIR,
    "prediction_validation_v4.csv"
)

VALIDATION_REPORT_PATH = os.path.join(
    PREDICTION_DIR,
    "prediction_validation_report_v4.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_EVALUATION_FOLDS = 6

EXPECTED_FINAL_FEATURE_MONTH = pd.Timestamp(
    "2018-11-01"
)

EXPECTED_FINAL_FORECAST_MONTH = pd.Timestamp(
    "2018-12-01"
)

MIN_REQUIRED_IMPROVEMENT = 5.0

MAX_ACCEPTABLE_MISSING_RATE = 0.0

MAX_ACCEPTABLE_NEGATIVE_PREDICTIONS = 0

# MAPE is diagnostic only.
# It is NOT used as the acceptance criterion.
MAPE_WARNING_THRESHOLD = 100.0


# ============================================================
# START
# ============================================================

print("=" * 90)
print("ADIS PREDICTION VALIDATION ENGINE V4")
print("Calendar-Month Forecast Validation")
print("=" * 90)


# ============================================================
# VALIDATION STORAGE
# ============================================================

checks = []

warnings_list = []

errors = []


def add_check(
    name,
    passed,
    detail=""
):

    checks.append(
        {
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "detail": detail
        }
    )


def add_warning(
    name,
    detail
):

    warnings_list.append(
        {
            "warning": name,
            "detail": detail
        }
    )


def fail(
    name,
    detail
):

    errors.append(
        {
            "error": name,
            "detail": detail
        }
    )

    add_check(
        name,
        False,
        detail
    )


# ============================================================
# FILE EXISTENCE
# ============================================================

required_files = {

    "evaluation_predictions":
        PREDICTIONS_PATH,

    "final_forecast":
        FINAL_FORECAST_PATH,

    "prediction_report":
        REPORT_PATH

}


for name, path in required_files.items():

    exists = os.path.exists(path)

    add_check(
        f"{name}_file_exists",
        exists,
        path
    )

    if not exists:

        fail(
            f"{name}_missing",
            path
        )


if errors:

    print("\nVALIDATION STOPPED")
    print("Required files are missing.")

    raise SystemExit(1)


# ============================================================
# LOAD FILES
# ============================================================

predictions = pd.read_csv(
    PREDICTIONS_PATH
)

final_forecast = pd.read_csv(
    FINAL_FORECAST_PATH
)

with open(
    REPORT_PATH,
    "r",
    encoding="utf-8"
) as f:

    report = json.load(f)


print(
    f"\nEvaluation prediction rows: "
    f"{len(predictions):,}"
)

print(
    f"Final forecast rows: "
    f"{len(final_forecast):,}"
)


# ============================================================
# REQUIRED EVALUATION COLUMNS
# ============================================================

required_prediction_columns = [

    "seller_id",

    "month",

    "target_month",

    "value",

    "target",

    "prediction",

    "baseline_previous_month",

    "baseline_3month",

    "baseline_seasonal",

    "fold"

]


missing_prediction_columns = [

    col
    for col in required_prediction_columns
    if col not in predictions.columns

]


add_check(

    "evaluation_required_columns",

    len(missing_prediction_columns) == 0,

    str(missing_prediction_columns)

)


if missing_prediction_columns:

    raise RuntimeError(
        "Missing evaluation columns: "
        f"{missing_prediction_columns}"
    )


# ============================================================
# REQUIRED FINAL FORECAST COLUMNS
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
    if col not in final_forecast.columns

]


add_check(

    "final_forecast_required_columns",

    len(missing_final_columns) == 0,

    str(missing_final_columns)

)


if missing_final_columns:

    raise RuntimeError(
        "Missing final forecast columns: "
        f"{missing_final_columns}"
    )


# ============================================================
# DATE CONVERSION
# ============================================================

predictions["month"] = pd.to_datetime(
    predictions["month"],
    errors="coerce"
)

predictions["target_month"] = pd.to_datetime(
    predictions["target_month"],
    errors="coerce"
)


# ============================================================
# TARGET ALIGNMENT DIAGNOSTIC
# ============================================================

predictions["_expected_target_month"] = (
    predictions["month"]
    + pd.DateOffset(months=1)
)

misaligned = predictions[
    predictions["target_month"]
    != predictions["_expected_target_month"]
].copy()

print("\n")
print("=" * 90)
print("TARGET ALIGNMENT DIAGNOSTIC")
print("=" * 90)

print(
    f"Misaligned rows: {len(misaligned):,}"
)

if len(misaligned) > 0:

    diagnostic_columns = [
        "seller_id",
        "month",
        "target_month",
        "_expected_target_month",
        "target",
        "prediction",
        "fold"
    ]

    print("\nFIRST 30 MISALIGNED ROWS")
    print("-" * 90)

    print(
        misaligned[
            diagnostic_columns
        ]
        .head(30)
        .to_string(index=False)
    )

    print("\nMISALIGNMENT PATTERNS")
    print("-" * 90)

    pattern_counts = (
        misaligned[
            [
                "month",
                "target_month",
                "_expected_target_month"
            ]
        ]
        .value_counts()
        .reset_index(
            name="rows"
        )
    )

    print(
        pattern_counts
        .head(30)
        .to_string(index=False)
    )

    print("\nTARGET MONTH DISTRIBUTION")
    print("-" * 90)

    print(
        misaligned[
            "target_month"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nEXPECTED TARGET MONTH DISTRIBUTION")
    print("-" * 90)

    print(
        misaligned[
            "_expected_target_month"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

final_forecast["feature_month"] = pd.to_datetime(
    final_forecast["feature_month"],
    errors="coerce"
)

final_forecast["forecast_month"] = pd.to_datetime(
    final_forecast["forecast_month"],
    errors="coerce"
)


# ============================================================
# CHECK DATE PARSING
# ============================================================

prediction_dates_valid = (

    predictions["month"].notna().all()
    and
    predictions["target_month"].notna().all()

)

final_dates_valid = (

    final_forecast["feature_month"].notna().all()
    and
    final_forecast["forecast_month"].notna().all()

)


add_check(
    "evaluation_dates_valid",
    prediction_dates_valid
)

add_check(
    "final_forecast_dates_valid",
    final_dates_valid
)


# ============================================================
# CHECK 1
# CALENDAR-MONTH TARGET ALIGNMENT
# ============================================================

expected_target_month = (

    predictions["month"]
    +
    pd.DateOffset(months=1)

)


alignment_mask = (

    predictions["target_month"]
    ==
    expected_target_month

)


alignment_pass = alignment_mask.all()


bad_alignment_count = int(
    (~alignment_mask).sum()
)


add_check(

    "calendar_month_target_alignment",

    alignment_pass,

    f"misaligned rows={bad_alignment_count:,}"

)


if not alignment_pass:

    fail(
        "target_alignment_failure",
        f"{bad_alignment_count:,} rows do not follow "
        "feature month -> next calendar month."
    )


# ============================================================
# CHECK 2
# NO MISSING PREDICTIONS
# ============================================================

missing_prediction_count = int(
    predictions["prediction"]
    .isna()
    .sum()
)


add_check(

    "evaluation_no_missing_predictions",

    missing_prediction_count
    ==
    MAX_ACCEPTABLE_MISSING_RATE,

    f"missing={missing_prediction_count:,}"

)


# ============================================================
# CHECK 3
# NO NEGATIVE PREDICTIONS
# ============================================================

negative_prediction_count = int(

    (
        predictions["prediction"]
        <
        0
    ).sum()

)


add_check(

    "evaluation_no_negative_predictions",

    negative_prediction_count
    ==
    MAX_ACCEPTABLE_NEGATIVE_PREDICTIONS,

    f"negative={negative_prediction_count:,}"

)


# ============================================================
# CHECK 4
# NO MISSING ACTUAL TARGETS
# ============================================================

missing_target_count = int(
    predictions["target"]
    .isna()
    .sum()
)


add_check(

    "evaluation_no_missing_targets",

    missing_target_count == 0,

    f"missing={missing_target_count:,}"

)


# ============================================================
# CHECK 5
# UNIQUE SELLER + TARGET MONTH
# ============================================================

duplicate_eval_rows = int(

    predictions[
        [
            "seller_id",
            "target_month"
        ]
    ]
    .duplicated()
    .sum()

)


add_check(

    "unique_seller_target_month",

    duplicate_eval_rows == 0,

    f"duplicates={duplicate_eval_rows:,}"

)


# ============================================================
# CHECK 6
# EVALUATION FOLDS
# ============================================================

folds = sorted(
    predictions["target_month"]
    .dropna()
    .unique()
)


fold_count = len(folds)


add_check(

    "six_rolling_origin_folds",

    fold_count == EXPECTED_EVALUATION_FOLDS,

    f"folds={fold_count}"

)


print("\nEvaluation target months:")

for month in folds:

    print(
        f"  {pd.Timestamp(month).strftime('%Y-%m')}"
    )


# ============================================================
# CHECK 7
# FOLD FIELD CONSISTENCY
# ============================================================

fold_field_dates = pd.to_datetime(
    predictions["fold"],
    errors="coerce"
)


fold_consistency = (

    fold_field_dates
    ==
    predictions["target_month"]

).all()


add_check(

    "fold_field_matches_target_month",

    fold_consistency

)


# ============================================================
# CHECK 8
# EVALUATION POPULATION
# ============================================================

evaluation_rows = len(
    predictions
)

evaluation_sellers = predictions[
    "seller_id"
].nunique()


add_check(

    "evaluation_population_nonempty",

    evaluation_rows > 0,

    f"rows={evaluation_rows:,}, "
    f"sellers={evaluation_sellers:,}"

)


# ============================================================
# CHECK 9
# BASELINE COLUMNS
# ============================================================

baseline_columns = [

    "baseline_previous_month",

    "baseline_3month",

    "baseline_seasonal"

]


baseline_missing = (

    predictions[
        baseline_columns
    ]
    .isna()
    .sum()
    .sum()

)


add_check(

    "baseline_values_available",

    baseline_missing == 0,

    f"missing baseline cells={baseline_missing:,}"

)


# ============================================================
# CHECK 10
# RECOMPUTE MAE
# ============================================================

actual = predictions[
    "target"
].astype(float)

model_pred = predictions[
    "prediction"
].astype(float)

previous = predictions[
    "baseline_previous_month"
].astype(float)

three_month = predictions[
    "baseline_3month"
].astype(float)

seasonal = predictions[
    "baseline_seasonal"
].astype(float)


model_mae_recomputed = float(
    np.mean(
        np.abs(
            actual
            -
            model_pred
        )
    )
)


previous_mae_recomputed = float(
    np.mean(
        np.abs(
            actual
            -
            previous
        )
    )
)


three_month_mae_recomputed = float(
    np.mean(
        np.abs(
            actual
            -
            three_month
        )
    )
)


seasonal_mae_recomputed = float(
    np.mean(
        np.abs(
            actual
            -
            seasonal
        )
    )
)


# ============================================================
# REPORT METRICS
# ============================================================

report_evaluation = report.get(
    "evaluation",
    {}
)


report_model_mae = float(
    report_evaluation.get(
        "model_mae",
        np.nan
    )
)


report_best_baseline_mae = float(
    report_evaluation.get(
        "best_baseline_mae",
        np.nan
    )
)


report_improvement = float(
    report_evaluation.get(
        "mae_improvement_percent",
        np.nan
    )
)


# ============================================================
# CHECK 11
# MODEL MAE RECONCILIATION
# ============================================================

mae_match = np.isclose(
    model_mae_recomputed,
    report_model_mae,
    rtol=1e-8,
    atol=1e-6
)


add_check(

    "model_mae_reconciles",

    mae_match,

    f"CSV={model_mae_recomputed:.6f}, "
    f"JSON={report_model_mae:.6f}"

)


# ============================================================
# BEST BASELINE
# ============================================================

baseline_values = {

    "previous_month":
        previous_mae_recomputed,

    "three_month_average":
        three_month_mae_recomputed,

    "seasonal":
        seasonal_mae_recomputed

}


best_baseline_name = min(
    baseline_values,
    key=baseline_values.get
)


best_baseline_mae_recomputed = (
    baseline_values[
        best_baseline_name
    ]
)


# ============================================================
# CHECK 12
# BEST BASELINE RECONCILIATION
# ============================================================

best_baseline_match = np.isclose(
    best_baseline_mae_recomputed,
    report_best_baseline_mae,
    rtol=1e-8,
    atol=1e-6
)


add_check(

    "best_baseline_reconciles",

    best_baseline_match,

    f"CSV={best_baseline_mae_recomputed:.6f}, "
    f"JSON={report_best_baseline_mae:.6f}"

)


# ============================================================
# CHECK 13
# IMPROVEMENT
# ============================================================

improvement_recomputed = (

    (
        best_baseline_mae_recomputed
        -
        model_mae_recomputed
    )
    /
    best_baseline_mae_recomputed
    *
    100

)


improvement_match = np.isclose(
    improvement_recomputed,
    report_improvement,
    rtol=1e-7,
    atol=1e-5
)


add_check(

    "mae_improvement_reconciles",

    improvement_match,

    f"CSV={improvement_recomputed:.4f}%, "
    f"JSON={report_improvement:.4f}%"

)


# ============================================================
# CHECK 14
# BASELINE IMPROVEMENT THRESHOLD
# ============================================================

baseline_improvement_pass = (

    improvement_recomputed
    >=
    MIN_REQUIRED_IMPROVEMENT

)


add_check(

    "minimum_baseline_improvement",

    baseline_improvement_pass,

    f"improvement={improvement_recomputed:.2f}%, "
    f"required={MIN_REQUIRED_IMPROVEMENT:.2f}%"

)


# ============================================================
# MAPE DIAGNOSTIC
# ============================================================

nonzero_actual = actual[
    actual != 0
]

if len(nonzero_actual) > 0:

    mape = float(

        np.mean(

            np.abs(

                (
                    actual[actual != 0]
                    -
                    model_pred[actual != 0]
                )
                /
                actual[actual != 0]

            )

        )
        * 100

    )

else:

    mape = 0.0


print(
    f"\nRecomputed MAPE: {mape:.2f}%"
)


if mape > MAPE_WARNING_THRESHOLD:

    add_warning(

        "high_mape",

        f"MAPE={mape:.2f}%. "
        "MAPE is treated as diagnostic only because "
        "small seller-level transaction values can "
        "inflate percentage error."

    )


# ============================================================
# FINAL FORECAST VALIDATION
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
# CHECK 15
# FINAL ONE ROW PER SELLER
# ============================================================

final_duplicates = int(

    final_forecast[
        "seller_id"
    ]
    .duplicated()
    .sum()

)


add_check(

    "final_one_row_per_seller",

    final_duplicates == 0,

    f"duplicates={final_duplicates:,}"

)


# ============================================================
# CHECK 16
# FINAL FEATURE MONTH
# ============================================================

feature_month_values = (
    final_forecast[
        "feature_month"
    ]
    .dropna()
    .unique()
)


feature_month_pass = (

    len(feature_month_values) == 1
    and
    pd.Timestamp(
        feature_month_values[0]
    )
    ==
    EXPECTED_FINAL_FEATURE_MONTH

)


add_check(

    "final_feature_month",

    feature_month_pass,

    f"expected={EXPECTED_FINAL_FEATURE_MONTH.date()}, "
    f"actual={list(feature_month_values)}"

)


# ============================================================
# CHECK 17
# FINAL FORECAST MONTH
# ============================================================

forecast_month_values = (
    final_forecast[
        "forecast_month"
    ]
    .dropna()
    .unique()
)


forecast_month_pass = (

    len(forecast_month_values) == 1
    and
    pd.Timestamp(
        forecast_month_values[0]
    )
    ==
    EXPECTED_FINAL_FORECAST_MONTH

)


add_check(

    "final_forecast_month",

    forecast_month_pass,

    f"expected={EXPECTED_FINAL_FORECAST_MONTH.date()}, "
    f"actual={list(forecast_month_values)}"

)


# ============================================================
# CHECK 18
# FINAL MONTH ALIGNMENT
# ============================================================

final_alignment = (

    final_forecast[
        "forecast_month"
    ]
    ==
    (
        final_forecast[
            "feature_month"
        ]
        +
        pd.DateOffset(months=1)
    )

).all()


add_check(

    "final_calendar_month_alignment",

    final_alignment

)


# ============================================================
# CHECK 19
# FINAL MISSING PREDICTIONS
# ============================================================

final_missing = int(

    final_forecast[
        "prediction"
    ]
    .isna()
    .sum()

)


add_check(

    "final_no_missing_predictions",

    final_missing == 0,

    f"missing={final_missing:,}"

)


# ============================================================
# CHECK 20
# FINAL NEGATIVE PREDICTIONS
# ============================================================

final_negative = int(

    (
        final_forecast[
            "prediction"
        ]
        <
        0
    ).sum()

)


add_check(

    "final_no_negative_predictions",

    final_negative == 0,

    f"negative={final_negative:,}"

)


# ============================================================
# CHECK 21
# FINAL FORECAST JSON RECONCILIATION
# ============================================================

json_final = report.get(
    "final_forecast",
    {}
)


json_seller_count = int(
    json_final.get(
        "seller_count",
        -1
    )
)


json_total = float(
    json_final.get(
        "total_predicted_value",
        np.nan
    )
)


json_mean = float(
    json_final.get(
        "mean_predicted_value",
        np.nan
    )
)


json_median = float(
    json_final.get(
        "median_predicted_value",
        np.nan
    )
)


seller_count_match = (

    final_seller_count
    ==
    json_seller_count

)


total_match = np.isclose(
    final_total,
    json_total,
    rtol=1e-8,
    atol=1e-5
)


mean_match = np.isclose(
    final_mean,
    json_mean,
    rtol=1e-8,
    atol=1e-5
)


median_match = np.isclose(
    final_median,
    json_median,
    rtol=1e-8,
    atol=1e-5
)


add_check(

    "final_seller_count_reconciles",

    seller_count_match,

    f"CSV={final_seller_count}, "
    f"JSON={json_seller_count}"

)


add_check(

    "final_total_reconciles",

    total_match,

    f"CSV={final_total:.2f}, "
    f"JSON={json_total:.2f}"

)


add_check(

    "final_mean_reconciles",

    mean_match,

    f"CSV={final_mean:.2f}, "
    f"JSON={json_mean:.2f}"

)


add_check(

    "final_median_reconciles",

    median_match,

    f"CSV={final_median:.2f}, "
    f"JSON={json_median:.2f}"

)


# ============================================================
# CHECK 22
# JSON FINAL FORECAST MONTH
# ============================================================

json_forecast_month = pd.to_datetime(
    json_final.get(
        "forecast_month",
        None
    ),
    errors="coerce"
)


json_feature_month = pd.to_datetime(
    json_final.get(
        "feature_month",
        None
    ),
    errors="coerce"
)


add_check(

    "json_feature_month_correct",

    json_feature_month
    ==
    EXPECTED_FINAL_FEATURE_MONTH

)


add_check(

    "json_forecast_month_correct",

    json_forecast_month
    ==
    EXPECTED_FINAL_FORECAST_MONTH

)


# ============================================================
# CHECK 23
# FINAL FORECAST CSV SOURCE
# ============================================================

source_file_correct = (

    json_final.get(
        "source_file"
    )
    ==
    "seller_final_forecast_v4.csv"

)


add_check(

    "json_points_to_official_final_forecast",

    source_file_correct

)


# ============================================================
# CHECK 24
# FINAL PREDICTION TYPE
# ============================================================

prediction_type = json_final.get(
    "prediction_type",
    ""
)


prediction_type_pass = (

    "next_month"
    in
    prediction_type.lower()

)


add_check(

    "prediction_type_is_next_month_forecast",

    prediction_type_pass,

    prediction_type

)


# ============================================================
# CHECK 25
# FINAL POPULATION
# ============================================================

final_population_pass = (

    final_seller_count
    >
    0

)


add_check(

    "final_population_nonempty",

    final_population_pass,

    f"sellers={final_seller_count:,}"

)


# ============================================================
# CHECK 26
# FINAL PREDICTION DISTRIBUTION
# ============================================================

prediction_stats = {

    "min":
        float(
            final_forecast[
                "prediction"
            ].min()
        ),

    "max":
        float(
            final_forecast[
                "prediction"
            ].max()
        ),

    "mean":
        final_mean,

    "median":
        final_median

}


# Extreme prediction diagnostic
p99 = float(
    final_forecast[
        "prediction"
    ].quantile(0.99)
)


p50 = float(
    final_forecast[
        "prediction"
    ].quantile(0.50)
)


if p50 > 0:

    extreme_ratio = p99 / p50

else:

    extreme_ratio = np.inf


if extreme_ratio > 20:

    add_warning(

        "extreme_prediction_distribution",

        f"P99/P50={extreme_ratio:.2f}. "
        "Review extreme seller forecasts."

    )


# ============================================================
# CHECK 27
# FINAL FORECAST VALUE FINITE
# ============================================================

finite_final_predictions = np.isfinite(
    final_forecast[
        "prediction"
    ]
).all()


add_check(

    "final_predictions_finite",

    finite_final_predictions

)


# ============================================================
# CHECK 28
# EVALUATION PREDICTIONS FINITE
# ============================================================

finite_eval_predictions = np.isfinite(
    predictions[
        "prediction"
    ]
).all()


add_check(

    "evaluation_predictions_finite",

    finite_eval_predictions

)


# ============================================================
# CHECK 29
# STRICT TEMPORAL ORDERING
# ============================================================

temporal_order_pass = (

    (
        predictions[
            "target_month"
        ]
        >
        predictions[
            "month"
        ]
    ).all()

)


add_check(

    "strict_temporal_target_after_feature",

    temporal_order_pass

)


# ============================================================
# CHECK 30
# NO DECEMBER ACTUAL EVALUATION
# ============================================================
#
# December is the final forecast month.
# It must not accidentally appear as an evaluation
# target month.
#
# ============================================================

december_in_evaluation = (

    (
        predictions[
            "target_month"
        ]
        ==
        EXPECTED_FINAL_FORECAST_MONTH
    ).any()

)


# IMPORTANT:
# December SHOULD NOT be in evaluation because there is
# no observed December target in the source data.

add_check(

    "december_reserved_for_final_forecast",

    not december_in_evaluation,

    f"December evaluation rows="
    f"{int(december_in_evaluation)}"

)


# ============================================================
# CHECK 31
# EVALUATION TARGET MONTHS ARE BEFORE FINAL FORECAST
# ============================================================

evaluation_before_final = (

    predictions[
        "target_month"
    ]
    <
    EXPECTED_FINAL_FORECAST_MONTH

).all()


add_check(

    "evaluation_before_final_forecast",

    evaluation_before_final

)


# ============================================================
# CHECK 32
# FINAL FORECAST SELLERS HAVE NOVEMBER FEATURES
# ============================================================

final_feature_month_counts = (
    final_forecast[
        "feature_month"
    ]
    .value_counts()
)


correct_feature_rows = int(
    final_feature_month_counts.get(
        EXPECTED_FINAL_FEATURE_MONTH,
        0
    )
)


add_check(

    "all_final_sellers_use_final_feature_month",

    correct_feature_rows
    ==
    final_seller_count,

    f"correct={correct_feature_rows:,}, "
    f"total={final_seller_count:,}"

)


# ============================================================
# CHECK 33
# MODEL ACCEPTANCE
# ============================================================

model_acceptance = (

    model_mae_recomputed
    <
    best_baseline_mae_recomputed

)


add_check(

    "model_beats_best_baseline",

    model_acceptance,

    f"model={model_mae_recomputed:.2f}, "
    f"baseline={best_baseline_mae_recomputed:.2f}"

)


# ============================================================
# CHECK 34
# PRODUCTION THRESHOLD
# ============================================================

production_improvement = (

    improvement_recomputed
    >=
    MIN_REQUIRED_IMPROVEMENT

)


add_check(

    "production_improvement_threshold",

    production_improvement,

    f"{improvement_recomputed:.2f}% "
    f">= {MIN_REQUIRED_IMPROVEMENT:.2f}%"

)


# ============================================================
# SUMMARY
# ============================================================

checks_df = pd.DataFrame(
    checks
)


passed_checks = int(
    (
        checks_df[
            "status"
        ]
        ==
        "PASS"
    ).sum()
)


failed_checks = int(
    (
        checks_df[
            "status"
        ]
        ==
        "FAIL"
    ).sum()
)


total_checks = len(
    checks_df
)


# ============================================================
# PRODUCTION VERDICT
# ============================================================

critical_checks = [

    "evaluation_required_columns",

    "final_forecast_required_columns",

    "calendar_month_target_alignment",

    "evaluation_no_missing_predictions",

    "evaluation_no_negative_predictions",

    "evaluation_no_missing_targets",

    "unique_seller_target_month",

    "six_rolling_origin_folds",

    "model_mae_reconciles",

    "best_baseline_reconciles",

    "mae_improvement_reconciles",

    "minimum_baseline_improvement",

    "final_one_row_per_seller",

    "final_feature_month",

    "final_forecast_month",

    "final_calendar_month_alignment",

    "final_no_missing_predictions",

    "final_no_negative_predictions",

    "final_seller_count_reconciles",

    "final_total_reconciles",

    "final_mean_reconciles",

    "final_median_reconciles",

    "json_feature_month_correct",

    "json_forecast_month_correct",

    "json_points_to_official_final_forecast",

    "strict_temporal_target_after_feature",

    "december_reserved_for_final_forecast",

    "evaluation_before_final_forecast",

    "all_final_sellers_use_final_feature_month",

    "model_beats_best_baseline",

    "production_improvement_threshold",

    "final_predictions_finite",

    "evaluation_predictions_finite"

]


critical_failures = []

for check_name in critical_checks:

    row = checks_df[
        checks_df["check"]
        ==
        check_name
    ]

    if row.empty:

        critical_failures.append(
            check_name
        )

    elif row.iloc[0]["status"] != "PASS":

        critical_failures.append(
            check_name
        )


if len(critical_failures) == 0:

    verdict = "PRODUCTION_READY"

else:

    verdict = "REVIEW"


# ============================================================
# SAVE VALIDATION CSV
# ============================================================

checks_df.to_csv(
    SUMMARY_PATH,
    index=False
)


# ============================================================
# VALIDATION REPORT
# ============================================================

validation_report = {

    "engine":
        "ADIS Prediction Validation Engine V4",

    "version":
        "4.0",

    "validation_type":
        "calendar_month_next_month_forecast",

    "production_verdict":
        verdict,

    "checks": {

        "total":
            total_checks,

        "passed":
            passed_checks,

        "failed":
            failed_checks

    },

    "critical_failures":
        critical_failures,

    "warnings":
        warnings_list,

    "evaluation": {

        "rows":
            evaluation_rows,

        "sellers":
            evaluation_sellers,

        "folds":
            fold_count,

        "target_months":
            [
                str(
                    pd.Timestamp(x).date()
                )
                for x in folds
            ],

        "model_mae":
            model_mae_recomputed,

        "best_baseline":
            best_baseline_name,

        "best_baseline_mae":
            best_baseline_mae_recomputed,

        "improvement_percent":
            improvement_recomputed,

        "mape_percent":
            mape

    },

    "final_forecast": {

        "feature_month":
            str(
                EXPECTED_FINAL_FEATURE_MONTH.date()
            ),

        "forecast_month":
            str(
                EXPECTED_FINAL_FORECAST_MONTH.date()
            ),

        "seller_count":
            final_seller_count,

        "total_predicted_value":
            final_total,

        "mean_predicted_value":
            final_mean,

        "median_predicted_value":
            final_median,

        "prediction_distribution":
            prediction_stats,

        "p99":
            p99,

        "p50":
            p50,

        "p99_to_p50_ratio":
            extreme_ratio

    },

    "checks":
        checks

}


with open(
    VALIDATION_REPORT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        validation_report,
        f,
        indent=2,
        default=str
    )


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n")
print("=" * 90)
print("V4 VALIDATION RESULTS")
print("=" * 90)

print(
    f"Total checks       : {total_checks}"
)

print(
    f"Passed checks      : {passed_checks}"
)

print(
    f"Failed checks      : {failed_checks}"
)

print(
    f"Warnings           : {len(warnings_list)}"
)


print("\nKEY METRICS")
print("-" * 90)

print(
    f"Evaluation rows    : "
    f"{evaluation_rows:,}"
)

print(
    f"Evaluation folds   : "
    f"{fold_count}"
)

print(
    f"Model MAE          : "
    f"{model_mae_recomputed:.2f}"
)

print(
    f"Best baseline      : "
    f"{best_baseline_name}"
)

print(
    f"Baseline MAE       : "
    f"{best_baseline_mae_recomputed:.2f}"
)

print(
    f"MAE improvement    : "
    f"{improvement_recomputed:.2f}%"
)

print(
    f"MAPE               : "
    f"{mape:.2f}%"
)


print("\nFINAL FORECAST")
print("-" * 90)

print(
    f"Feature month      : "
    f"{EXPECTED_FINAL_FEATURE_MONTH.strftime('%Y-%m')}"
)

print(
    f"Forecast month     : "
    f"{EXPECTED_FINAL_FORECAST_MONTH.strftime('%Y-%m')}"
)

print(
    f"Sellers             : "
    f"{final_seller_count:,}"
)

print(
    f"Predicted value     : "
    f"{final_total:.2f}"
)

print(
    f"Mean                : "
    f"{final_mean:.2f}"
)

print(
    f"Median              : "
    f"{final_median:.2f}"
)


# ============================================================
# FAILED CHECKS
# ============================================================

if failed_checks > 0:

    print("\nFAILED CHECKS")
    print("-" * 90)

    failed_df = checks_df[
        checks_df["status"]
        ==
        "FAIL"
    ]

    for row in failed_df.itertuples(
        index=False
    ):

        print(
            f"[FAIL] "
            f"{row.check}"
        )

        if row.detail:

            print(
                f"       {row.detail}"
            )


# ============================================================
# WARNINGS
# ============================================================

if warnings_list:

    print("\nWARNINGS")
    print("-" * 90)

    for warning in warnings_list:

        print(
            f"[WARNING] "
            f"{warning['warning']}"
        )

        print(
            f"          {warning['detail']}"
        )


# ============================================================
# FINAL VERDICT
# ============================================================

print("\n")
print("=" * 90)

print(
    f"V4 PRODUCTION VERDICT : "
    f"{verdict}"
)

print("=" * 90)


print("\nFiles generated:")

print(
    f"Validation CSV   : "
    f"{SUMMARY_PATH}"
)

print(
    f"Validation JSON  : "
    f"{VALIDATION_REPORT_PATH}"
)

print("=" * 90)


# ============================================================
# EXIT STATUS
# ============================================================

if verdict != "PRODUCTION_READY":

    print(
        "\nV4 requires review before downstream "
        "What-If processing."
    )

else:

    print(
        "\nV4 validation passed."
    )

    print(
        "Safe to proceed to What-If V1.1."
    )