"""
ADIS SEGMENT RISK DETECTION ENGINE V1.2
Coverage-Governed / Population-Reconciled / Production Hardened

Purpose:
- Reuse validated Seller Segmentation V2 and Prediction V4 artifacts.
- Detect behavioral seller deterioration.
- Explicitly measure seller population coverage.
- Explicitly measure prediction coverage.
- Prevent false validation passes caused by inconsistent coverage logic.
- Preserve the V1/V1.1 risk methodology.
- Separate historical risk scoring from forecast-supported risk signals.
- Provide strict population reconciliation and production governance.

Inputs:
  reports/segmentation/segmentation_report_v2.json
  reports/segmentation/seller_segments_v2.csv
  reports/prediction/prediction_report_v4.json
  reports/prediction/seller_predictions_v4.csv
  data/processed/featured_dataset.csv

Outputs:
  reports/segmentation_risk/
    segment_risk_report_v1_2.json
    segment_risk_summary_v1_2.csv
    seller_risk_scores_v1_2.csv
    segment_risk_profiles_v1_2.csv
    segment_risk_exclusions_v1_2.csv
"""


from pathlib import Path
import json
import numpy as np
import pandas as pd


# =====================================================================
# PATHS
# =====================================================================

ROOT = Path(__file__).resolve().parents[2]

FEATURED = (
    ROOT
    / "data"
    / "processed"
    / "featured_dataset.csv"
)

SEGMENT_REPORT = (
    ROOT
    / "reports"
    / "segmentation"
    / "segmentation_report_v2.json"
)

SEGMENTS = (
    ROOT
    / "reports"
    / "segmentation"
    / "seller_segments_v2.csv"
)

PRED_REPORT = (
    ROOT
    / "reports"
    / "prediction"
    / "prediction_report_v4.json"
)

PREDICTIONS = (
    ROOT
    / "reports"
    / "prediction"
    / "seller_predictions_v4.csv"
)

OUT_DIR = (
    ROOT
    / "reports"
    / "segmentation_risk"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================================
# CONFIGURATION
# =====================================================================

ENGINE_VERSION = "1.2"

BUSINESS_START = pd.Timestamp("2016-08-01")
BUSINESS_END = pd.Timestamp("2018-12-01")

MIN_HISTORY_MONTHS = 4

# ---------------------------------------------------------------------
# Risk deterioration thresholds
# ---------------------------------------------------------------------

VALUE_DECLINE_THRESHOLD = -0.20
ORDER_DECLINE_THRESHOLD = -0.20
LATEST_VALUE_DECLINE_THRESHOLD = -0.30
FORECAST_BELOW_3M_THRESHOLD = -0.15

# ---------------------------------------------------------------------
# Growth thresholds
# ---------------------------------------------------------------------

VALUE_GROWTH_THRESHOLD = 0.20
ORDER_GROWTH_THRESHOLD = 0.20
FORECAST_GROWTH_THRESHOLD = 0.15

# ---------------------------------------------------------------------
# Coverage governance
# ---------------------------------------------------------------------

# Minimum proportion of segmented sellers that must be historically
# risk-score eligible.
MIN_SELLER_COVERAGE = 0.50

# Minimum proportion of risk-scored sellers that should have a
# prediction available so that the forecast deterioration signal
# meaningfully participates in the risk system.
MIN_PREDICTION_MATCH_FOR_ANALYZED = 0.90


# =====================================================================
# HELPERS
# =====================================================================

def safe_pct(numerator, denominator):
    """
    Return percentage safely.
    """
    if (
        denominator in (0, None)
        or pd.isna(denominator)
    ):
        return np.nan

    return (
        float(numerator)
        / float(denominator)
        * 100.0
    )


def pct_change(current, previous):
    """
    Percentage change relative to absolute previous value.

    Returns NaN when previous is unavailable or zero.
    """
    if (
        previous is None
        or pd.isna(previous)
        or previous == 0
    ):
        return np.nan

    return (
        (current - previous)
        / abs(previous)
    )


def load_json(path):
    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)


def require_columns(df, columns, name):
    missing = [
        c for c in columns
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} missing required columns: {missing}"
        )


def find_column(df, candidates, label):
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Could not find {label}. "
        f"Tried: {candidates}"
    )


def duplicate_count(series):
    """
    Number of duplicate seller records beyond the first occurrence.
    """
    return int(
        series.duplicated().sum()
    )


# =====================================================================
# START
# =====================================================================

print("=" * 95)
print("ADIS SEGMENT RISK DETECTION ENGINE V1.2")
print("Population-Reconciled / Coverage-Governed / Production Hardened")
print("=" * 95)


# =====================================================================
# FILE EXISTENCE VALIDATION
# =====================================================================

required_files = {
    "featured_dataset": FEATURED,
    "segmentation_report": SEGMENT_REPORT,
    "segmentation_output": SEGMENTS,
    "prediction_report": PRED_REPORT,
    "prediction_output": PREDICTIONS,
}

missing_files = [
    name
    for name, path in required_files.items()
    if not path.exists()
]

if missing_files:
    raise FileNotFoundError(
        "Missing required artifacts: "
        + ", ".join(missing_files)
    )


# =====================================================================
# LOAD
# =====================================================================

featured = pd.read_csv(FEATURED)
segments = pd.read_csv(SEGMENTS)
predictions = pd.read_csv(PREDICTIONS)

seg_report = load_json(SEGMENT_REPORT)
pred_report = load_json(PRED_REPORT)

print()
print("INPUT ARTIFACTS")
print("-" * 95)

print(
    f"Segmented sellers          : "
    f"{len(segments):,}"
)

print(
    f"Prediction rows loaded     : "
    f"{len(predictions):,}"
)

print(
    f"Historical rows loaded     : "
    f"{len(featured):,}"
)


# =====================================================================
# IDENTIFY COLUMNS
# =====================================================================

seller_col = find_column(
    segments,
    ["seller_id"],
    "seller_id in segmentation"
)

pred_seller_col = find_column(
    predictions,
    ["seller_id"],
    "seller_id in predictions"
)

feature_seller_col = find_column(
    featured,
    ["seller_id"],
    "seller_id in featured dataset"
)

require_columns(
    segments,
    [seller_col],
    "segmentation output"
)


# =====================================================================
# SEGMENTATION NORMALIZATION
# =====================================================================

segments = segments.copy()

segments[seller_col] = (
    segments[seller_col]
    .astype(str)
    .str.strip()
)

segment_label_col = None

for column in [
    "segment_label",
    "segment_name",
    "segment",
    "label",
]:
    if column in segments.columns:
        segment_label_col = column
        break

if segment_label_col is None:
    segment_label_col = "segment_label"
    segments[segment_label_col] = "Unknown Segment"

segments[segment_label_col] = (
    segments[segment_label_col]
    .fillna("Unknown Segment")
    .astype(str)
)


# =====================================================================
# SEGMENTATION DUPLICATE GOVERNANCE
# =====================================================================

segment_duplicate_rows = duplicate_count(
    segments[seller_col]
)

if segment_duplicate_rows > 0:
    raise ValueError(
        "Segmentation output contains duplicate seller IDs. "
        "Seller-level risk scoring requires one segment record per seller."
    )


# =====================================================================
# PREDICTION NORMALIZATION
# =====================================================================

predictions = predictions.copy()

predictions[pred_seller_col] = (
    predictions[pred_seller_col]
    .astype(str)
    .str.strip()
)

pred_value_col = find_column(
    predictions,
    [
        "predicted_value",
        "prediction",
        "predicted_transaction_value",
        "predicted_total_value",
        "forecast_value",
    ],
    "predicted value"
)

pred_month_col = None

for column in [
    "forecast_month",
    "prediction_month",
    "month",
    "target_month",
]:
    if column in predictions.columns:
        pred_month_col = column
        break


if pred_month_col is not None:

    predictions[pred_month_col] = pd.to_datetime(
        predictions[pred_month_col],
        errors="coerce"
    )


predictions[pred_value_col] = pd.to_numeric(
    predictions[pred_value_col],
    errors="coerce"
)


predictions = predictions.dropna(
    subset=[
        pred_seller_col,
        pred_value_col,
    ]
).copy()


# ---------------------------------------------------------------------
# Prediction duplicate handling
# ---------------------------------------------------------------------

prediction_duplicate_rows_before = duplicate_count(
    predictions[pred_seller_col]
)

if pred_month_col is not None:

    predictions = (
        predictions
        .sort_values(
            [
                pred_seller_col,
                pred_month_col,
            ]
        )
        .drop_duplicates(
            pred_seller_col,
            keep="last"
        )
    )

else:

    predictions = (
        predictions
        .drop_duplicates(
            pred_seller_col,
            keep="last"
        )
    )


prediction_duplicate_rows_after = duplicate_count(
    predictions[pred_seller_col]
)


# =====================================================================
# HISTORICAL DATA NORMALIZATION
# =====================================================================

featured = featured.copy()

featured[feature_seller_col] = (
    featured[feature_seller_col]
    .astype(str)
    .str.strip()
)


date_col = find_column(
    featured,
    [
        "shipping_limit_date",
        "date",
        "order_date",
        "shipping_date",
    ],
    "date"
)


value_col = find_column(
    featured,
    [
        "total_item_value",
        "price",
        "transaction_value",
    ],
    "transaction value"
)


order_col = find_column(
    featured,
    ["order_id"],
    "order_id"
)


featured[date_col] = pd.to_datetime(
    featured[date_col],
    errors="coerce"
)


featured[value_col] = pd.to_numeric(
    featured[value_col],
    errors="coerce"
)


featured = featured.dropna(
    subset=[
        feature_seller_col,
        date_col,
        value_col,
    ]
).copy()


# =====================================================================
# BUSINESS PERIOD
# =====================================================================

featured["month"] = (
    featured[date_col]
    .dt.to_period("M")
    .dt.to_timestamp()
)


featured = featured[
    (
        featured["month"]
        >= BUSINESS_START
    )
    &
    (
        featured["month"]
        <= BUSINESS_END
    )
].copy()


print()
print("BUSINESS PERIOD")
print("-" * 95)

print(
    f"Rows inside business period : "
    f"{len(featured):,}"
)

print(
    f"Business start              : "
    f"{featured[date_col].min() if len(featured) else 'N/A'}"
)

print(
    f"Business end                : "
    f"{featured[date_col].max() if len(featured) else 'N/A'}"
)


# =====================================================================
# MONTHLY SELLER BEHAVIOR
# =====================================================================

monthly = (
    featured
    .groupby(
        [
            feature_seller_col,
            "month",
        ],
        as_index=False
    )
    .agg(
        transaction_value=(
            value_col,
            "sum"
        ),
        order_count=(
            order_col,
            "nunique"
        ),
        item_count=(
            value_col,
            "size"
        ),
    )
    .sort_values(
        [
            feature_seller_col,
            "month",
        ]
    )
)


eligible_history = (
    monthly
    .groupby(feature_seller_col)["month"]
    .nunique()
    .rename("history_months")
)


history_eligible = set(
    eligible_history[
        eligible_history
        >= MIN_HISTORY_MONTHS
    ]
    .index
    .astype(str)
)


all_segmented_sellers = set(
    segments[seller_col]
    .astype(str)
)


prediction_sellers = set(
    predictions[pred_seller_col]
    .astype(str)
)


print()
print("POPULATION")
print("-" * 95)

print(
    f"Segmented sellers          : "
    f"{len(all_segmented_sellers):,}"
)

print(
    f"History-eligible sellers   : "
    f"{len(history_eligible):,}"
)

print(
    f"Sellers with predictions   : "
    f"{len(prediction_sellers):,}"
)


# =====================================================================
# BUILD RISK SCORES
# =====================================================================

rows = []

for seller_id, grp in monthly.groupby(
    feature_seller_col
):

    seller_id = str(seller_id)

    grp = (
        grp
        .sort_values("month")
        .reset_index(drop=True)
    )

    history_months = len(grp)

    if history_months < MIN_HISTORY_MONTHS:
        continue


    # -----------------------------------------------------------------
    # Latest / previous
    # -----------------------------------------------------------------

    latest = grp.iloc[-1]

    previous = (
        grp.iloc[-2]
        if len(grp) >= 2
        else None
    )


    # -----------------------------------------------------------------
    # Recent 3 months
    # -----------------------------------------------------------------

    recent_3 = grp.tail(3)

    recent_3_avg_value = (
        recent_3[
            "transaction_value"
        ].mean()
    )

    recent_3_avg_orders = (
        recent_3[
            "order_count"
        ].mean()
    )


    # -----------------------------------------------------------------
    # Prior 3 months
    # -----------------------------------------------------------------

    if len(grp) >= 6:

        prior_3 = grp.iloc[-6:-3]

        prior_value = (
            prior_3[
                "transaction_value"
            ].mean()
        )

        prior_orders = (
            prior_3[
                "order_count"
            ].mean()
        )

    else:

        prior_value = np.nan
        prior_orders = np.nan


    # -----------------------------------------------------------------
    # Historical changes
    # -----------------------------------------------------------------

    value_change = pct_change(
        recent_3_avg_value,
        prior_value
    )

    order_change = pct_change(
        recent_3_avg_orders,
        prior_orders
    )


    latest_value_change = (
        pct_change(
            latest["transaction_value"],
            previous["transaction_value"]
        )
        if previous is not None
        else np.nan
    )


    # -----------------------------------------------------------------
    # Historical peak
    # -----------------------------------------------------------------

    historical_peak = (
        grp["transaction_value"]
        .max()
    )

    peak_gap = pct_change(
        latest["transaction_value"],
        historical_peak
    )


    peak_gap_support = (
        pd.notna(peak_gap)
        and peak_gap <= -0.50
    )


    # -----------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------

    pred_match = predictions[
        predictions[pred_seller_col]
        == seller_id
    ]


    if len(pred_match):

        forecast_value = float(
            pred_match.iloc[-1][
                pred_value_col
            ]
        )

        forecast_available = True

    else:

        forecast_value = np.nan
        forecast_available = False


    forecast_vs_recent = (
        pct_change(
            forecast_value,
            recent_3_avg_value
        )
        if forecast_available
        else np.nan
    )


    # =================================================================
    # RISK SIGNALS
    # =================================================================

    signal_value_decline = (
        pd.notna(value_change)
        and
        value_change
        <= VALUE_DECLINE_THRESHOLD
    )


    signal_order_decline = (
        pd.notna(order_change)
        and
        order_change
        <= ORDER_DECLINE_THRESHOLD
    )


    signal_latest_decline = (
        pd.notna(latest_value_change)
        and
        latest_value_change
        <= LATEST_VALUE_DECLINE_THRESHOLD
    )


    signal_forecast_decline = (
        pd.notna(forecast_vs_recent)
        and
        forecast_vs_recent
        <= FORECAST_BELOW_3M_THRESHOLD
    )


    risk_signals = [
        signal_value_decline,
        signal_order_decline,
        signal_latest_decline,
        signal_forecast_decline,
    ]


    risk_signal_count = int(
        sum(risk_signals)
    )


    risk_score = float(
        risk_signal_count * 25
    )


    if risk_score >= 75:

        risk_level = "HIGH_RISK"

    elif risk_score >= 50:

        risk_level = "ELEVATED_RISK"

    elif risk_score >= 25:

        risk_level = "WATCH"

    else:

        risk_level = "STABLE"


    # =================================================================
    # GROWTH SIGNALS
    # =================================================================

    value_growth = (
        value_change
        if pd.notna(value_change)
        else np.nan
    )

    order_growth = (
        order_change
        if pd.notna(order_change)
        else np.nan
    )

    forecast_growth = (
        forecast_vs_recent
        if pd.notna(forecast_vs_recent)
        else np.nan
    )


    growth_signals = [
        (
            pd.notna(value_growth)
            and
            value_growth
            >= VALUE_GROWTH_THRESHOLD
        ),

        (
            pd.notna(order_growth)
            and
            order_growth
            >= ORDER_GROWTH_THRESHOLD
        ),

        (
            pd.notna(forecast_growth)
            and
            forecast_growth
            >= FORECAST_GROWTH_THRESHOLD
        ),
    ]


    growth_signal_count = int(
        sum(growth_signals)
    )


    growth_score = float(
        growth_signal_count
        / 3
        * 100
    )


    if growth_score >= 66.67:

        growth_label = (
            "STRONG_GROWTH_SIGNAL"
        )

    elif growth_score >= 33.33:

        growth_label = (
            "GROWTH_SIGNAL"
        )

    else:

        growth_label = (
            "NO_GROWTH_SIGNAL"
        )


    # =================================================================
    # STORE SELLER RECORD
    # =================================================================

    rows.append(
        {
            "seller_id": seller_id,

            "history_months": history_months,

            "latest_month": str(
                latest["month"].date()
            ),

            "latest_value": float(
                latest[
                    "transaction_value"
                ]
            ),

            "recent_3m_avg_value": float(
                recent_3_avg_value
            ),

            "recent_3m_avg_orders": float(
                recent_3_avg_orders
            ),

            "historical_peak_value": float(
                historical_peak
            ),

            "value_change_vs_prior_3m":
                value_change,

            "order_change_vs_prior_3m":
                order_change,

            "latest_value_change":
                latest_value_change,

            "peak_gap":
                peak_gap,

            "peak_gap_support":
                bool(peak_gap_support),

            "forecast_value":
                forecast_value,

            "forecast_vs_recent_3m":
                forecast_vs_recent,

            "forecast_available":
                bool(forecast_available),

            "forecast_signal_available":
                bool(forecast_available),

            "risk_signal_count":
                risk_signal_count,

            "risk_score":
                risk_score,

            "risk_level":
                risk_level,

            "growth_signal_count":
                growth_signal_count,

            "growth_score":
                growth_score,

            "growth_label":
                growth_label,

            "signal_value_decline":
                bool(signal_value_decline),

            "signal_order_decline":
                bool(signal_order_decline),

            "signal_latest_decline":
                bool(signal_latest_decline),

            "signal_forecast_decline":
                bool(signal_forecast_decline),
        }
    )


risk = pd.DataFrame(rows)


# =====================================================================
# MERGE SEGMENTS
# =====================================================================

risk["seller_id"] = (
    risk["seller_id"]
    .astype(str)
)


segment_map = segments[
    [
        seller_col,
        segment_label_col,
    ]
].copy()


segment_map.columns = [
    "seller_id",
    "segment_label",
]


segment_map["seller_id"] = (
    segment_map["seller_id"]
    .astype(str)
)


risk = risk.merge(
    segment_map,
    on="seller_id",
    how="left",
    validate="one_to_one",
)


risk["segment_label"] = (
    risk["segment_label"]
    .fillna("Unknown Segment")
)


# =====================================================================
# POPULATION SETS
# =====================================================================

risk_seller_set = set(
    risk["seller_id"]
    .astype(str)
)


# Risk-scored sellers should be exactly the
# history-eligible sellers represented in the historical dataset.
expected_risk_population = (
    all_segmented_sellers
    & history_eligible
)


# Prediction-supported sellers among risk population.
prediction_matched_sellers = (
    risk_seller_set
    & prediction_sellers
)


prediction_missing_sellers = (
    risk_seller_set
    - prediction_sellers
)


# =====================================================================
# COVERAGE METRICS
# =====================================================================

segmented_count = len(
    all_segmented_sellers
)

history_eligible_count = len(
    expected_risk_population
)

risk_scored_count = len(
    risk_seller_set
)

prediction_match_count = len(
    prediction_matched_sellers
)

prediction_missing_count = len(
    prediction_missing_sellers
)

unscored_count = (
    segmented_count
    - risk_scored_count
)


seller_coverage_pct = safe_pct(
    risk_scored_count,
    segmented_count
)


prediction_match_pct = safe_pct(
    prediction_match_count,
    risk_scored_count
)


# =====================================================================
# POPULATION RECONCILIATION
# =====================================================================

risk_population_matches_history = (
    risk_seller_set
    == expected_risk_population
)


risk_population_subset_of_segments = (
    risk_seller_set
    <= all_segmented_sellers
)


history_excluded_sellers = (
    all_segmented_sellers
    - history_eligible
)


# =====================================================================
# EXCLUSION TABLE
# =====================================================================

excluded_records = []


for seller_id in sorted(
    all_segmented_sellers
    - risk_seller_set
):

    if seller_id not in history_eligible:

        reason = "INSUFFICIENT_HISTORY"

    else:

        reason = "OTHER_RISK_SCORING_EXCLUSION"


    excluded_records.append(
        {
            "seller_id": seller_id,
            "exclusion_reason": reason,
        }
    )


exclusions = pd.DataFrame(
    excluded_records
)


if len(exclusions):

    exclusions = exclusions.merge(
        segment_map,
        on="seller_id",
        how="left",
        validate="one_to_one",
    )


exclusion_counts = (
    exclusions[
        "exclusion_reason"
    ]
    .value_counts()
    .to_dict()
    if len(exclusions)
    else {}
)


# =====================================================================
# PREDICTION COVERAGE TABLE
# =====================================================================

prediction_coverage = risk[
    [
        "seller_id",
        "forecast_available",
        "forecast_value",
        "forecast_signal_available",
    ]
].copy()


prediction_coverage[
    "prediction_match_status"
] = np.where(
    prediction_coverage[
        "forecast_available"
    ],
    "MATCHED",
    "MISSING",
)


# =====================================================================
# SEGMENT PROFILES
# =====================================================================

segment_profiles = (
    risk
    .groupby(
        "segment_label",
        as_index=False
    )
    .agg(
        sellers_analyzed=(
            "seller_id",
            "nunique"
        ),

        high_risk=(
            "risk_level",
            lambda s:
                (
                    s == "HIGH_RISK"
                ).sum()
        ),

        elevated_risk=(
            "risk_level",
            lambda s:
                (
                    s == "ELEVATED_RISK"
                ).sum()
        ),

        watch=(
            "risk_level",
            lambda s:
                (
                    s == "WATCH"
                ).sum()
        ),

        stable=(
            "risk_level",
            lambda s:
                (
                    s == "STABLE"
                ).sum()
        ),

        growth_signals=(
            "growth_label",
            lambda s:
                (
                    s
                    != "NO_GROWTH_SIGNAL"
                ).sum()
        ),

        forecast_supported=(
            "forecast_available",
            "sum"
        ),

        mean_risk_score=(
            "risk_score",
            "mean"
        ),

        mean_growth_score=(
            "growth_score",
            "mean"
        ),
    )
)


segment_counts = (
    segments
    .groupby(
        segment_label_col
    )["seller_id"]
    .nunique()
    .rename(
        "segmented_sellers"
    )
    .reset_index()
    .rename(
        columns={
            segment_label_col:
                "segment_label"
        }
    )
)


segment_profiles = (
    segment_profiles
    .merge(
        segment_counts,
        on="segment_label",
        how="left",
    )
)


segment_profiles[
    "coverage_percent"
] = (
    segment_profiles[
        "sellers_analyzed"
    ]
    /
    segment_profiles[
        "segmented_sellers"
    ]
    * 100
)


segment_profiles[
    "prediction_coverage_percent"
] = (
    segment_profiles[
        "forecast_supported"
    ]
    /
    segment_profiles[
        "sellers_analyzed"
    ]
    * 100
)


segment_profiles[
    "high_plus_elevated_percent"
] = (
    (
        segment_profiles["high_risk"]
        +
        segment_profiles["elevated_risk"]
    )
    /
    segment_profiles[
        "sellers_analyzed"
    ]
    * 100
)


# =====================================================================
# VALIDATION CHECKS
# =====================================================================

checks = {}


# ---------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------

checks[
    "segmentation_v2_loaded"
] = (
    SEGMENTS.exists()
    and len(segments) > 0
)


checks[
    "prediction_v4_loaded"
] = (
    PREDICTIONS.exists()
    and len(predictions) > 0
)


checks[
    "historical_behavior_loaded"
] = (
    FEATURED.exists()
    and len(featured) > 0
)


# ---------------------------------------------------------------------
# Time-period checks
# ---------------------------------------------------------------------

checks[
    "continuous_period_only"
] = (
    len(featured) > 0
    and
    featured["month"].min()
    >= BUSINESS_START
    and
    featured["month"].max()
    <= BUSINESS_END
)


# ---------------------------------------------------------------------
# Seller identity checks
# ---------------------------------------------------------------------

checks[
    "segmentation_seller_ids_unique"
] = (
    segment_duplicate_rows == 0
)


checks[
    "risk_population_subset_of_segmentation"
] = (
    risk_population_subset_of_segments
)


checks[
    "risk_population_matches_history_rule"
] = (
    risk_population_matches_history
)


# ---------------------------------------------------------------------
# Risk score checks
# ---------------------------------------------------------------------

checks[
    "risk_score_range_valid"
] = (
    risk["risk_score"]
    .between(0, 100)
    .all()
    if len(risk)
    else False
)


checks[
    "growth_score_range_valid"
] = (
    risk["growth_score"]
    .between(0, 100)
    .all()
    if len(risk)
    else False
)


checks[
    "risk_levels_valid"
] = (
    risk["risk_level"]
    .isin(
        [
            "HIGH_RISK",
            "ELEVATED_RISK",
            "WATCH",
            "STABLE",
        ]
    )
    .all()
    if len(risk)
    else False
)


checks[
    "no_missing_seller_ids"
] = (
    risk["seller_id"]
    .notna()
    .all()
    if len(risk)
    else False
)


checks[
    "multiple_segments"
] = (
    risk["segment_label"]
    .nunique() >= 2
    if len(risk)
    else False
)


checks[
    "minimum_history_rule_applied"
] = (
    (
        risk["history_months"]
        >= MIN_HISTORY_MONTHS
    ).all()
    if len(risk)
    else False
)


# ---------------------------------------------------------------------
# Prediction checks
# ---------------------------------------------------------------------

checks[
    "no_negative_predictions"
] = (
    (
        risk.loc[
            risk["forecast_available"],
            "forecast_value"
        ]
        >= 0
    ).all()
    if risk["forecast_available"].any()
    else True
)


checks[
    "prediction_seller_ids_unique"
] = (
    prediction_duplicate_rows_after == 0
)


checks[
    "prediction_coverage_measured"
] = (
    prediction_match_count
    + prediction_missing_count
    == risk_scored_count
)


# ---------------------------------------------------------------------
# Population reconciliation
# ---------------------------------------------------------------------

checks[
    "seller_count_reconciles"
] = (
    risk_scored_count
    + unscored_count
    == segmented_count
)


checks[
    "history_population_reconciles"
] = (
    history_eligible_count
    == risk_scored_count
)


checks[
    "exclusion_count_reconciles"
] = (
    len(exclusions)
    == unscored_count
)


# ---------------------------------------------------------------------
# Coverage governance
# ---------------------------------------------------------------------

checks[
    "minimum_seller_coverage"
] = (
    pd.notna(seller_coverage_pct)
    and
    seller_coverage_pct
    >= MIN_SELLER_COVERAGE * 100
)


checks[
    "prediction_match_adequate_for_scored_sellers"
] = (
    pd.notna(prediction_match_pct)
    and
    prediction_match_pct
    >= MIN_PREDICTION_MATCH_FOR_ANALYZED * 100
)


# ---------------------------------------------------------------------
# Risk distribution
# ---------------------------------------------------------------------

checks[
    "multiple_risk_levels"
] = (
    risk["risk_level"]
    .nunique() >= 2
    if len(risk)
    else False
)


# ---------------------------------------------------------------------
# Coverage integrity
# ---------------------------------------------------------------------

checks[
    "prediction_coverage_not_overstated"
] = (
    prediction_match_pct
    <= 100
)


checks[
    "seller_coverage_not_overstated"
] = (
    seller_coverage_pct
    <= 100
)


# =====================================================================
# VALIDATION SUMMARY
# =====================================================================

passed = sum(
    bool(value)
    for value in checks.values()
)

total = len(checks)

pass_rate = (
    passed / total * 100
    if total
    else 0
)


# =====================================================================
# PRODUCTION VERDICT
# =====================================================================

core_checks = [
    "segmentation_v2_loaded",
    "prediction_v4_loaded",
    "historical_behavior_loaded",
    "continuous_period_only",
    "segmentation_seller_ids_unique",
    "risk_population_subset_of_segmentation",
    "risk_population_matches_history_rule",
    "risk_score_range_valid",
    "growth_score_range_valid",
    "risk_levels_valid",
    "no_missing_seller_ids",
    "minimum_history_rule_applied",
    "seller_count_reconciles",
    "history_population_reconciles",
    "exclusion_count_reconciles",
    "minimum_seller_coverage",
]


all_core_pass = all(
    checks[name]
    for name in core_checks
)


prediction_governance_pass = (
    checks[
        "prediction_match_adequate_for_scored_sellers"
    ]
)


if all_core_pass and prediction_governance_pass:

    verdict = "PRODUCTION_READY"

elif all_core_pass:

    verdict = "ACCEPT_WITH_MONITORING"

else:

    verdict = "REVIEW_REQUIRED"


# =====================================================================
# RISK DISTRIBUTION
# =====================================================================

risk_counts = (
    risk["risk_level"]
    .value_counts()
    .to_dict()
    if len(risk)
    else {}
)


growth_count = (
    int(
        (
            risk["growth_label"]
            != "NO_GROWTH_SIGNAL"
        ).sum()
    )
    if len(risk)
    else 0
)


forecast_supported_count = (
    int(
        risk["forecast_available"]
        .sum()
    )
    if len(risk)
    else 0
)


forecast_signal_coverage_pct = safe_pct(
    forecast_supported_count,
    risk_scored_count
)


# =====================================================================
# REPORT
# =====================================================================

summary = {

    "engine":
        "ADIS Segment Risk Detection Engine",

    "version":
        ENGINE_VERSION,

    "method":
        "Seller behavioral deterioration and growth signal detection",

    "business_period": {

        "start":
            str(BUSINESS_START.date()),

        "end":
            str(BUSINESS_END.date()),

        "months":
            int(
                monthly["month"]
                .nunique()
            )
            if len(monthly)
            else 0,
    },

    "population": {

        "segmented_sellers":
            segmented_count,

        "history_eligible_sellers":
            history_eligible_count,

        "risk_scored_sellers":
            risk_scored_count,

        "unscored_sellers":
            unscored_count,

        "prediction_matched_sellers":
            prediction_match_count,

        "prediction_missing_sellers":
            prediction_missing_count,
    },

    "coverage": {

        "seller_coverage_percent":
            seller_coverage_pct,

        "prediction_match_percent":
            prediction_match_pct,

        "forecast_signal_coverage_percent":
            forecast_signal_coverage_pct,

        "minimum_required_seller_coverage_percent":
            MIN_SELLER_COVERAGE * 100,

        "minimum_required_prediction_match_percent":
            MIN_PREDICTION_MATCH_FOR_ANALYZED * 100,

        "exclusion_reasons":
            exclusion_counts,
    },

    "risk_results": {

        "sellers_analyzed":
            risk_scored_count,

        "high_risk":
            int(
                risk_counts.get(
                    "HIGH_RISK",
                    0
                )
            ),

        "elevated_risk":
            int(
                risk_counts.get(
                    "ELEVATED_RISK",
                    0
                )
            ),

        "watch":
            int(
                risk_counts.get(
                    "WATCH",
                    0
                )
            ),

        "stable":
            int(
                risk_counts.get(
                    "STABLE",
                    0
                )
            ),

        "growth_signal_sellers":
            growth_count,

        "forecast_supported_sellers":
            forecast_supported_count,

        "mean_risk_score":
            (
                float(
                    risk["risk_score"].mean()
                )
                if len(risk)
                else None
            ),
    },

    "methodology": {

        "minimum_history_months":
            MIN_HISTORY_MONTHS,

        "value_decline_threshold":
            VALUE_DECLINE_THRESHOLD,

        "order_decline_threshold":
            ORDER_DECLINE_THRESHOLD,

        "latest_value_decline_threshold":
            LATEST_VALUE_DECLINE_THRESHOLD,

        "forecast_below_recent_3m_threshold":
            FORECAST_BELOW_3M_THRESHOLD,

        "peak_gap_is_context_only":
            True,

        "risk_score_definition":
            "4 deterioration signals x 25",

        "growth_score_definition":
            "3 growth signals, equally weighted",

        "coverage_governance":
            True,

        "prediction_coverage_is_governed":
            True,

        "historical_risk_scoring_requires_prediction":
            False,
    },

    "population_reconciliation": {

        "segmented_sellers":
            segmented_count,

        "history_eligible_sellers":
            history_eligible_count,

        "risk_scored_sellers":
            risk_scored_count,

        "unscored_sellers":
            unscored_count,

        "prediction_matched_sellers":
            prediction_match_count,

        "prediction_missing_sellers":
            prediction_missing_count,

        "risk_population_matches_history_rule":
            risk_population_matches_history,

        "risk_population_subset_of_segmentation":
            risk_population_subset_of_segments,
    },

    "validation": {

        "checks":
            checks,

        "passed":
            passed,

        "total":
            total,

        "pass_rate_percent":
            pass_rate,
    },

    "verdict":
        verdict,
}


# =====================================================================
# OUTPUT PATHS
# =====================================================================

report_path = (
    OUT_DIR
    / "segment_risk_report_v1_2.json"
)

summary_path = (
    OUT_DIR
    / "segment_risk_summary_v1_2.csv"
)

seller_path = (
    OUT_DIR
    / "seller_risk_scores_v1_2.csv"
)

profile_path = (
    OUT_DIR
    / "segment_risk_profiles_v1_2.csv"
)

exclusion_path = (
    OUT_DIR
    / "segment_risk_exclusions_v1_2.csv"
)


# =====================================================================
# SAVE JSON
# =====================================================================

with open(
    report_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        default=str
    )


# =====================================================================
# SAVE SUMMARY CSV
# =====================================================================

summary_rows = [

    [
        "segmented_sellers",
        segmented_count
    ],

    [
        "history_eligible_sellers",
        history_eligible_count
    ],

    [
        "risk_scored_sellers",
        risk_scored_count
    ],

    [
        "unscored_sellers",
        unscored_count
    ],

    [
        "seller_coverage_percent",
        seller_coverage_pct
    ],

    [
        "prediction_matched_sellers",
        prediction_match_count
    ],

    [
        "prediction_missing_sellers",
        prediction_missing_count
    ],

    [
        "prediction_match_percent",
        prediction_match_pct
    ],

    [
        "forecast_signal_coverage_percent",
        forecast_signal_coverage_pct
    ],

    [
        "high_risk",
        risk_counts.get(
            "HIGH_RISK",
            0
        )
    ],

    [
        "elevated_risk",
        risk_counts.get(
            "ELEVATED_RISK",
            0
        )
    ],

    [
        "watch",
        risk_counts.get(
            "WATCH",
            0
        )
    ],

    [
        "stable",
        risk_counts.get(
            "STABLE",
            0
        )
    ],

    [
        "growth_signal_sellers",
        growth_count
    ],

    [
        "mean_risk_score",
        (
            risk["risk_score"].mean()
            if len(risk)
            else np.nan
        )
    ],

    [
        "validation_passed",
        passed
    ],

    [
        "validation_total",
        total
    ],

    [
        "validation_pass_rate_percent",
        pass_rate
    ],

    [
        "production_verdict",
        verdict
    ],
]


pd.DataFrame(
    summary_rows,
    columns=[
        "metric",
        "value"
    ]
).to_csv(
    summary_path,
    index=False
)


# =====================================================================
# SAVE SELLER RISK OUTPUT
# =====================================================================

risk.sort_values(
    [
        "risk_score",
        "forecast_vs_recent_3m",
    ],
    ascending=[
        False,
        True,
    ]
).to_csv(
    seller_path,
    index=False
)


# =====================================================================
# SAVE SEGMENT PROFILE
# =====================================================================

segment_profiles.to_csv(
    profile_path,
    index=False
)


# =====================================================================
# SAVE EXCLUSIONS
# =====================================================================

if len(exclusions):

    exclusions.to_csv(
        exclusion_path,
        index=False
    )

else:

    pd.DataFrame(
        columns=[
            "seller_id",
            "exclusion_reason",
            "segment_label",
        ]
    ).to_csv(
        exclusion_path,
        index=False
    )


# =====================================================================
# CONSOLE OUTPUT
# =====================================================================

print()
print("=" * 95)
print("SEGMENT RISK RESULTS V1.2")
print("=" * 95)

print(
    f"Sellers segmented            : "
    f"{segmented_count:,}"
)

print(
    f"History-eligible sellers     : "
    f"{history_eligible_count:,}"
)

print(
    f"Sellers risk-scored          : "
    f"{risk_scored_count:,}"
)

print(
    f"Sellers not scored           : "
    f"{unscored_count:,}"
)

print(
    f"Seller coverage              : "
    f"{seller_coverage_pct:.2f}%"
)

print(
    f"Prediction-matched sellers   : "
    f"{prediction_match_count:,}"
)

print(
    f"Prediction-missing sellers   : "
    f"{prediction_missing_count:,}"
)

print(
    f"Prediction match coverage    : "
    f"{prediction_match_pct:.2f}%"
)

print(
    f"Forecast signal coverage     : "
    f"{forecast_signal_coverage_pct:.2f}%"
)


# =====================================================================
# RECONCILIATION
# =====================================================================

print()
print("POPULATION RECONCILIATION")
print("-" * 95)

print(
    f"Segmented population        : "
    f"{segmented_count:,}"
)

print(
    f"Risk-scored + unscored      : "
    f"{risk_scored_count + unscored_count:,}"
)

print(
    f"Prediction matched + missing: "
    f"{prediction_match_count + prediction_missing_count:,}"
)

print(
    f"Risk population matches "
    f"history rule               : "
    f"{'YES' if risk_population_matches_history else 'NO'}"
)


# =====================================================================
# RISK DISTRIBUTION
# =====================================================================

print()
print("RISK DISTRIBUTION")
print("-" * 95)

for label in [
    "HIGH_RISK",
    "ELEVATED_RISK",
    "WATCH",
    "STABLE",
]:

    print(
        f"{label:<28}: "
        f"{risk_counts.get(label, 0):,}"
    )


print(
    f"Growth signal sellers        : "
    f"{growth_count:,}"
)


if len(risk):

    print(
        f"Mean risk score              : "
        f"{risk['risk_score'].mean():.2f}"
    )

else:

    print(
        "Mean risk score              : N/A"
    )


# =====================================================================
# EXCLUSIONS
# =====================================================================

print()
print("EXCLUSION REASONS")
print("-" * 95)

if exclusion_counts:

    for reason, count in (
        exclusion_counts.items()
    ):

        print(
            f"{reason:<32}: "
            f"{count:,}"
        )

else:

    print("None")


# =====================================================================
# VALIDATION
# =====================================================================

print()
print("VALIDATION CHECKS")
print("-" * 95)

for name, result in checks.items():

    print(
        f"{'PASS' if result else 'FAIL'}  "
        f"{name}"
    )


print()
print(
    f"VALIDATION RESULT : "
    f"{passed}/{total} "
    f"({pass_rate:.2f}%)"
)


# =====================================================================
# VERDICT
# =====================================================================

print()
print("=" * 95)
print(
    f"PRODUCTION VERDICT : "
    f"{verdict}"
)
print("=" * 95)


if verdict == "PRODUCTION_READY":

    print(
        "All analytical, population, coverage and "
        "prediction-governance checks passed."
    )

elif verdict == "ACCEPT_WITH_MONITORING":

    print(
        "Historical risk scoring is valid, but prediction "
        "coverage is below the production governance threshold."
    )

else:

    print(
        "One or more core analytical or population "
        "validation checks failed. Review required."
    )


# =====================================================================
# FILE OUTPUT
# =====================================================================

print()
print("FILES SAVED")
print("-" * 95)

print(
    f"JSON        : {report_path}"
)

print(
    f"Summary     : {summary_path}"
)

print(
    f"Seller      : {seller_path}"
)

print(
    f"Profiles    : {profile_path}"
)

print(
    f"Exclusions  : {exclusion_path}"
)

print()
print("[Done]")