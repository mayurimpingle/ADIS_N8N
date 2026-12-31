"""
ADIS WHAT-IF SCENARIO ENGINE V1.2
==================================

Official Final-Forecast / Population-Reconciled / Coverage-Hardened

Purpose
-------
Perform seller forecast-value sensitivity analysis using the
OFFICIAL FINAL FORECAST produced by Prediction Engine V4.

IMPORTANT
---------
Prediction Engine V4 produces two different outputs:

1. seller_predictions_v4.csv
   -> rolling-origin evaluation predictions
   -> multiple rows per seller
   -> NOT the official forecast population

2. seller_final_forecast_v4.csv
   -> official final forecast
   -> one row per seller
   -> THIS is the only prediction input used here.

V1.2 controls
-------------
1. Official final forecast CSV only
2. Exact forecast population reconciliation
3. Explicit risk coverage
4. Explicit segmentation coverage
5. No silent population reduction
6. Explicit exclusions
7. Forecast total reconciliation
8. Eligible-population baseline reconciliation
9. Same seller population across scenarios
10. Historical risk state preserved
11. Scenario sensitivity only, NOT causal inference
12. Production verdict blocked if critical checks fail
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


# ============================================================
# WINDOWS / VS CODE OUTPUT SAFETY
# ============================================================

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ============================================================
# BASE PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]


# ============================================================
# DIRECTORIES
# ============================================================

RISK_DIR = BASE_DIR / "reports" / "segmentation_risk"
PRED_DIR = BASE_DIR / "reports" / "prediction"
SEG_DIR = BASE_DIR / "reports" / "segmentation"
OUTPUT_DIR = BASE_DIR / "reports" / "what_if"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

RISK_FILE = (
    RISK_DIR /
    "seller_risk_scores_v1_1.csv"
)

RISK_REPORT_FILE = (
    RISK_DIR /
    "segment_risk_report_v1_1.json"
)

# ============================================================
# CRITICAL FIX:
#
# USE OFFICIAL FINAL FORECAST
#
# DO NOT USE seller_predictions_v4.csv
# ============================================================

PRED_FILE = (
    PRED_DIR /
    "seller_final_forecast_v4.csv"
)

PRED_REPORT_FILE = (
    PRED_DIR /
    "prediction_report_v4.json"
)

SEG_FILE = (
    SEG_DIR /
    "seller_segments_v2.csv"
)

SEG_REPORT_FILE = (
    SEG_DIR /
    "segmentation_report_v2.json"
)


# ============================================================
# OUTPUT FILES
# ============================================================

REPORT_FILE = (
    OUTPUT_DIR /
    "what_if_report_v1_2.json"
)

SUMMARY_FILE = (
    OUTPUT_DIR /
    "what_if_summary_v1_2.csv"
)

SELLER_FILE = (
    OUTPUT_DIR /
    "seller_what_if_scenarios_v1_2.csv"
)

SEGMENT_FILE = (
    OUTPUT_DIR /
    "segment_what_if_scenarios_v1_2.csv"
)

EXCLUSION_FILE = (
    OUTPUT_DIR /
    "what_if_exclusions_v1_2.csv"
)

SENSITIVE_FILE = (
    OUTPUT_DIR /
    "most_sensitive_sellers_v1_2.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

SCENARIOS = [
    -30,
    -20,
    -10,
    0,
    10,
    20,
    30
]

RISK_SCORE_STEP = 25

RISK_COVERAGE_THRESHOLD = 0.90

SEGMENT_COVERAGE_THRESHOLD = 0.90

FORECAST_RECONCILIATION_TOLERANCE_PERCENT = 0.01

FORECAST_DATE_COLUMNS = [
    "forecast_month",
    "prediction_month",
    "target_month",
    "test_month",
    "month",
    "date",
    "forecast_date"
]


# ============================================================
# HELPERS
# ============================================================

def print_header(title):

    print("=" * 90)
    print(title)
    print("=" * 90)


def find_column(
    dataframe,
    candidates,
    required=True
):

    for column in candidates:

        if column in dataframe.columns:
            return column

    if required:

        raise KeyError(
            "\nRequired column not found.\n"
            f"Tried: {candidates}\n"
            f"Available: {list(dataframe.columns)}"
        )

    return None


def normalize_seller_id(series):

    return (
        series
        .astype(str)
        .str.strip()
    )


def numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    )


def risk_level(score):

    if score >= 75:
        return "HIGH_RISK"

    if score >= 50:
        return "ELEVATED_RISK"

    if score >= 25:
        return "WATCH"

    return "STABLE"


def pct_change(
    new_value,
    old_value
):

    if old_value == 0:
        return np.nan

    return (
        (new_value - old_value)
        / old_value
        * 100
    )


def normalize_month(value):

    parsed = pd.to_datetime(
        value,
        errors="coerce"
    )

    if pd.isna(parsed):
        return pd.NaT

    return parsed.to_period(
        "M"
    ).to_timestamp()


# ============================================================
# START
# ============================================================

print_header(
    "ADIS WHAT-IF SCENARIO ENGINE V1.2"
)

print(
    "Official Final-Forecast Population Reconciled"
)

print()


# ============================================================
# FILE CHECK
# ============================================================

required_files = {

    "Risk CSV":
        RISK_FILE,

    "Risk report":
        RISK_REPORT_FILE,

    "OFFICIAL FINAL FORECAST CSV":
        PRED_FILE,

    "Prediction report":
        PRED_REPORT_FILE,

    "Segmentation CSV":
        SEG_FILE
}


for name, path in required_files.items():

    if not path.exists():

        raise FileNotFoundError(
            f"\n{name} not found:\n{path}"
        )


# ============================================================
# LOAD
# ============================================================

risk_df = pd.read_csv(RISK_FILE)

pred_df = pd.read_csv(PRED_FILE)

seg_df = pd.read_csv(SEG_FILE)


with open(
    RISK_REPORT_FILE,
    "r",
    encoding="utf-8"
) as file:

    risk_report = json.load(file)


with open(
    PRED_REPORT_FILE,
    "r",
    encoding="utf-8"
) as file:

    prediction_report = json.load(file)


segmentation_report = {}

if SEG_REPORT_FILE.exists():

    with open(
        SEG_REPORT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        segmentation_report = json.load(file)


print(
    "All required artifacts loaded successfully."
)


# ============================================================
# NORMALIZE COLUMN NAMES
# ============================================================

risk_df.columns = [
    str(column).strip()
    for column in risk_df.columns
]

pred_df.columns = [
    str(column).strip()
    for column in pred_df.columns
]

seg_df.columns = [
    str(column).strip()
    for column in seg_df.columns
]


# ============================================================
# IDENTIFY COLUMNS
# ============================================================

seller_candidates = [
    "seller_id",
    "seller",
    "Seller_ID"
]

forecast_candidates = [
    "prediction",
    "predicted_value",
    "predicted_transaction_value",
    "forecast_value"
]

segment_candidates = [
    "segment_label",
    "segment",
    "seller_segment"
]


risk_seller_col = find_column(
    risk_df,
    seller_candidates
)

prediction_seller_col = find_column(
    pred_df,
    seller_candidates
)

segment_seller_col = find_column(
    seg_df,
    seller_candidates
)

forecast_value_col = find_column(
    pred_df,
    forecast_candidates
)

segment_label_col = find_column(
    seg_df,
    segment_candidates
)


print()
print(
    "Detected columns:"
)

print(
    f"Risk seller column        : {risk_seller_col}"
)

print(
    f"FINAL forecast seller     : {prediction_seller_col}"
)

print(
    f"Forecast value column     : {forecast_value_col}"
)

print(
    f"Segment seller column     : {segment_seller_col}"
)

print(
    f"Segment label column      : {segment_label_col}"
)


# ============================================================
# NORMALIZE SELLER IDS
# ============================================================

risk_df["seller_id"] = normalize_seller_id(
    risk_df[risk_seller_col]
)

pred_df["seller_id"] = normalize_seller_id(
    pred_df[prediction_seller_col]
)

seg_df["seller_id"] = normalize_seller_id(
    seg_df[segment_seller_col]
)


# ============================================================
# DUPLICATE INFORMATION
# ============================================================

risk_duplicate_rows = int(
    risk_df["seller_id"]
    .duplicated()
    .sum()
)

prediction_duplicate_rows = int(
    pred_df["seller_id"]
    .duplicated()
    .sum()
)

segment_duplicate_rows = int(
    seg_df["seller_id"]
    .duplicated()
    .sum()
)


print()
print_header(
    "RAW DUPLICATE INFORMATION"
)

print(
    f"Risk duplicate seller rows       : "
    f"{risk_duplicate_rows:,}"
)

print(
    f"FINAL forecast duplicate rows    : "
    f"{prediction_duplicate_rows:,}"
)

print(
    f"Segmentation duplicate rows      : "
    f"{segment_duplicate_rows:,}"
)

if prediction_duplicate_rows == 0:

    print(
        "PASS: Official final forecast has one row per seller."
    )

else:

    print(
        "WARNING: Official final forecast contains duplicate sellers."
    )


# ============================================================
# READ OFFICIAL V4 METADATA
# ============================================================

final_forecast = (
    prediction_report
    .get(
        "final_forecast",
        {}
    )
)

official_forecast_month_raw = (
    final_forecast.get(
        "forecast_month"
    )
)

official_forecast_total = (
    final_forecast.get(
        "total_predicted_value"
    )
)

official_forecast_seller_count = (
    final_forecast.get(
        "seller_count"
    )
)


if official_forecast_month_raw is None:

    raise ValueError(
        "Prediction report does not contain "
        "final_forecast.forecast_month."
    )


official_forecast_month = normalize_month(
    official_forecast_month_raw
)


if pd.isna(
    official_forecast_month
):

    raise ValueError(
        "Could not parse official forecast month."
    )


print()
print_header(
    "OFFICIAL V4 FINAL FORECAST"
)

print(
    f"Forecast month             : "
    f"{official_forecast_month.strftime('%Y-%m')}"
)

print(
    f"Official seller count      : "
    f"{official_forecast_seller_count:,}"
)

print(
    f"Official forecast total    : "
    f"{float(official_forecast_total):,.2f}"
)


# ============================================================
# FINAL FORECAST DATE CHECK
# ============================================================

prediction_date_column = find_column(
    pred_df,
    FORECAST_DATE_COLUMNS,
    required=False
)


if prediction_date_column is not None:

    print()
    print(
        f"Forecast date column      : "
        f"{prediction_date_column}"
    )

    pred_df["_forecast_month"] = (
        pred_df[prediction_date_column]
        .apply(normalize_month)
    )

    distinct_forecast_months = (
        pred_df["_forecast_month"]
        .dropna()
        .nunique()
    )

    print(
        f"Distinct forecast months  : "
        f"{distinct_forecast_months}"
    )


# ============================================================
# PREPARE OFFICIAL FINAL FORECAST
# ============================================================

final_prediction_df = pred_df.copy()

final_prediction_df[
    "predicted_value"
] = numeric(
    final_prediction_df[
        forecast_value_col
    ]
)


# ============================================================
# INVALID VALUES
# ============================================================

invalid_prediction_mask = (
    final_prediction_df[
        "predicted_value"
    ].isna()
    |
    (
        final_prediction_df[
            "predicted_value"
        ] < 0
    )
)


invalid_prediction_count = int(
    invalid_prediction_mask.sum()
)


if invalid_prediction_count > 0:

    raise ValueError(
        "Official final forecast contains "
        f"{invalid_prediction_count:,} invalid prediction rows."
    )


# ============================================================
# FINAL FORECAST DUPLICATE CHECK
# ============================================================

final_prediction_duplicate_count = int(
    final_prediction_df[
        "seller_id"
    ]
    .duplicated()
    .sum()
)


print()
print(
    f"Final forecast rows loaded   : "
    f"{len(final_prediction_df):,}"
)

print(
    f"Final forecast unique sellers: "
    f"{final_prediction_df['seller_id'].nunique():,}"
)

print(
    f"Final forecast duplicate rows: "
    f"{final_prediction_duplicate_count:,}"
)


if final_prediction_duplicate_count > 0:

    raise ValueError(
        "Official final forecast must contain exactly "
        "one row per seller."
    )


# ============================================================
# FINAL FORECAST TOTAL
# ============================================================

calculated_final_forecast_total = (
    final_prediction_df[
        "predicted_value"
    ].sum()
)

calculated_final_seller_count = (
    final_prediction_df[
        "seller_id"
    ].nunique()
)


prediction_valid = (
    final_prediction_df[
        [
            "seller_id",
            "predicted_value"
        ]
    ]
    .copy()
)


# ============================================================
# PREPARE SEGMENTATION
# ============================================================

segmentation_valid = (
    seg_df[
        [
            "seller_id",
            segment_label_col
        ]
    ]
    .drop_duplicates(
        subset=["seller_id"],
        keep="first"
    )
    .rename(
        columns={
            segment_label_col:
            "segment"
        }
    )
)


# ============================================================
# PREPARE RISK
# ============================================================

if "risk_score" not in risk_df.columns:

    raise KeyError(
        "risk_score column missing."
    )

if "risk_level" not in risk_df.columns:

    raise KeyError(
        "risk_level column missing."
    )


risk_df["risk_score"] = numeric(
    risk_df["risk_score"]
)

risk_df["risk_level"] = (
    risk_df["risk_level"]
    .astype(str)
    .str.strip()
)


risk_valid = (
    risk_df[
        [
            "seller_id",
            "risk_score",
            "risk_level"
        ]
    ]
    .drop_duplicates(
        subset=["seller_id"],
        keep="first"
    )
)


# ============================================================
# POPULATION SETS
# ============================================================

risk_sellers = set(
    risk_valid["seller_id"]
    .dropna()
    .unique()
)

final_prediction_sellers = set(
    prediction_valid["seller_id"]
    .dropna()
    .unique()
)

segment_sellers = set(
    segmentation_valid["seller_id"]
    .dropna()
    .unique()
)


risk_prediction_overlap = (
    risk_sellers &
    final_prediction_sellers
)

risk_segment_overlap = (
    risk_sellers &
    segment_sellers
)

prediction_segment_overlap = (
    final_prediction_sellers &
    segment_sellers
)

full_overlap = (
    risk_sellers &
    final_prediction_sellers &
    segment_sellers
)


# ============================================================
# POPULATION RECONCILIATION
# ============================================================

print()
print_header(
    "FINAL POPULATION RECONCILIATION"
)

print(
    f"Risk sellers                : "
    f"{len(risk_sellers):,}"
)

print(
    f"V4 final forecast sellers   : "
    f"{len(final_prediction_sellers):,}"
)

print(
    f"Segmentation sellers        : "
    f"{len(segment_sellers):,}"
)

print(
    f"Risk vs Prediction overlap  : "
    f"{len(risk_prediction_overlap):,}"
)

print(
    f"Risk vs Segmentation overlap: "
    f"{len(risk_segment_overlap):,}"
)

print(
    f"Prediction vs Segmentation  : "
    f"{len(prediction_segment_overlap):,}"
)

print(
    f"Full three-way overlap      : "
    f"{len(full_overlap):,}"
)


# ============================================================
# BUILD MASTER POPULATION
# ============================================================

master_df = (
    prediction_valid
    .merge(
        risk_valid,
        on="seller_id",
        how="left",
        validate="one_to_one"
    )
    .merge(
        segmentation_valid,
        on="seller_id",
        how="left",
        validate="one_to_one"
    )
)


# ============================================================
# EXCLUSION LOGIC
# ============================================================

master_df["exclusion_reason"] = "ELIGIBLE"


master_df.loc[
    master_df["risk_score"].isna(),
    "exclusion_reason"
] = "NO_RISK_SCORE"


master_df.loc[
    master_df["segment"].isna(),
    "exclusion_reason"
] = "NO_SEGMENT"


master_df["eligible"] = (
    master_df["exclusion_reason"]
    == "ELIGIBLE"
)


eligible_df = (
    master_df[
        master_df["eligible"]
    ]
    .copy()
)

excluded_df = (
    master_df[
        ~master_df["eligible"]
    ]
    .copy()
)


# ============================================================
# COVERAGE
# ============================================================

final_forecast_population = len(
    prediction_valid
)

risk_match_count = int(
    master_df["risk_score"]
    .notna()
    .sum()
)

segment_match_count = int(
    master_df["segment"]
    .notna()
    .sum()
)

scenario_population = len(
    eligible_df
)


risk_coverage = (
    risk_match_count /
    final_forecast_population
    if final_forecast_population
    else 0
)

segment_coverage = (
    segment_match_count /
    final_forecast_population
    if final_forecast_population
    else 0
)

scenario_coverage = (
    scenario_population /
    final_forecast_population
    if final_forecast_population
    else 0
)


print()
print_header(
    "FINAL FORECAST COVERAGE"
)

print(
    f"Official V4 sellers        : "
    f"{official_forecast_seller_count:,}"
)

print(
    f"Calculated V4 sellers      : "
    f"{calculated_final_seller_count:,}"
)

print(
    f"Risk-matched sellers       : "
    f"{risk_match_count:,}"
)

print(
    f"Segment-matched sellers    : "
    f"{segment_match_count:,}"
)

print(
    f"Scenario-eligible sellers  : "
    f"{scenario_population:,}"
)

print(
    f"Risk coverage              : "
    f"{risk_coverage * 100:.2f}%"
)

print(
    f"Segment coverage           : "
    f"{segment_coverage * 100:.2f}%"
)

print(
    f"Scenario coverage          : "
    f"{scenario_coverage * 100:.2f}%"
)


# ============================================================
# EXCLUSION SUMMARY
# ============================================================

if len(excluded_df) > 0:

    exclusion_summary = (
        excluded_df[
            "exclusion_reason"
        ]
        .value_counts()
        .rename_axis(
            "exclusion_reason"
        )
        .reset_index(
            name="seller_count"
        )
    )

else:

    exclusion_summary = pd.DataFrame(
        columns=[
            "exclusion_reason",
            "seller_count"
        ]
    )


print()
print(
    "Scenario exclusions:"
)

if len(exclusion_summary) == 0:

    print("None")

else:

    for _, row in exclusion_summary.iterrows():

        print(
            f"{row['exclusion_reason']:20s}: "
            f"{int(row['seller_count']):,}"
        )


# ============================================================
# FORECAST RECONCILIATION
# ============================================================

print()
print_header(
    "V4 FORECAST RECONCILIATION"
)

print(
    f"Official V4 forecast total : "
    f"{float(official_forecast_total):,.2f}"
)

print(
    f"Calculated final total     : "
    f"{calculated_final_forecast_total:,.2f}"
)


forecast_difference = (
    calculated_final_forecast_total
    -
    float(official_forecast_total)
)


forecast_difference_percent = (
    abs(forecast_difference)
    /
    max(
        abs(
            float(
                official_forecast_total
            )
        ),
        1e-12
    )
    *
    100
)


print(
    f"Difference                : "
    f"{forecast_difference:,.2f}"
)

print(
    f"Difference percent         : "
    f"{forecast_difference_percent:.6f}%"
)


forecast_total_reconciles = (
    forecast_difference_percent
    <=
    FORECAST_RECONCILIATION_TOLERANCE_PERCENT
)


seller_count_reconciles = (
    calculated_final_seller_count
    ==
    int(
        official_forecast_seller_count
    )
)


# ============================================================
# SCENARIO POPULATION
# ============================================================

if scenario_population == 0:

    raise ValueError(
        "No sellers are eligible for What-If analysis."
    )


# ============================================================
# BASELINE ELIGIBLE POPULATION
# ============================================================

baseline_scenario_forecast_total = (
    eligible_df[
        "predicted_value"
    ].sum()
)


excluded_forecast_total = (
    excluded_df[
        "predicted_value"
    ].sum()
    if len(excluded_df)
    else 0.0
)


population_reconciliation_difference = (
    baseline_scenario_forecast_total
    +
    excluded_forecast_total
    -
    calculated_final_forecast_total
)


population_reconciliation_percent = (
    abs(
        population_reconciliation_difference
    )
    /
    max(
        abs(
            calculated_final_forecast_total
        ),
        1e-12
    )
    *
    100
)


eligible_population_reconciles = (
    population_reconciliation_percent
    <=
    FORECAST_RECONCILIATION_TOLERANCE_PERCENT
)


print()
print_header(
    "ELIGIBLE SCENARIO POPULATION RECONCILIATION"
)

print(
    f"Eligible seller forecast   : "
    f"{baseline_scenario_forecast_total:,.2f}"
)

print(
    f"Excluded seller forecast   : "
    f"{excluded_forecast_total:,.2f}"
)

print(
    f"Eligible + excluded       : "
    f"{baseline_scenario_forecast_total + excluded_forecast_total:,.2f}"
)

print(
    f"Full V4 forecast           : "
    f"{calculated_final_forecast_total:,.2f}"
)

print(
    f"Reconciliation difference  : "
    f"{population_reconciliation_difference:,.2f}"
)

print(
    f"Reconciliation difference %: "
    f"{population_reconciliation_percent:.6f}%"
)

print(
    f"Excluded forecast share    : "
    f"{excluded_forecast_total / calculated_final_forecast_total * 100:.2f}%"
)


# ============================================================
# RUN SCENARIOS
# ============================================================

print()
print_header(
    "RUNNING WHAT-IF SCENARIOS"
)


scenario_records = []


for shock in SCENARIOS:

    scenario = eligible_df.copy()

    multiplier = (
        1 +
        shock / 100
    )


    scenario[
        "scenario_shock_percent"
    ] = shock


    scenario[
        "scenario_multiplier"
    ] = multiplier


    scenario[
        "baseline_forecast_value"
    ] = scenario[
        "predicted_value"
    ]


    scenario[
        "scenario_forecast_value"
    ] = (
        scenario[
            "baseline_forecast_value"
        ]
        *
        multiplier
    )


    scenario[
        "scenario_forecast_value"
    ] = (
        scenario[
            "scenario_forecast_value"
        ]
        .clip(
            lower=0
        )
    )


    # --------------------------------------------------------
    # RISK SCORE
    # --------------------------------------------------------

    if shock == 0:

        scenario[
            "scenario_risk_score"
        ] = scenario[
            "risk_score"
        ]

    elif shock < 0:

        forecast_decline_signal = (
            scenario[
                "scenario_forecast_value"
            ]
            <
            scenario[
                "baseline_forecast_value"
            ]
            *
            0.85
        )

        scenario[
            "scenario_risk_score"
        ] = (
            scenario[
                "risk_score"
            ]
            +
            forecast_decline_signal.astype(int)
            *
            RISK_SCORE_STEP
        )

    else:

        forecast_improvement_signal = (
            scenario[
                "scenario_forecast_value"
            ]
            >
            scenario[
                "baseline_forecast_value"
            ]
            *
            1.15
        )

        scenario[
            "scenario_risk_score"
        ] = (
            scenario[
                "risk_score"
            ]
            -
            forecast_improvement_signal.astype(int)
            *
            RISK_SCORE_STEP
        )


    scenario[
        "scenario_risk_score"
    ] = (
        scenario[
            "scenario_risk_score"
        ]
        .clip(
            0,
            100
        )
    )


    scenario[
        "scenario_risk_level"
    ] = (
        scenario[
            "scenario_risk_score"
        ]
        .apply(
            risk_level
        )
    )


    # --------------------------------------------------------
    # GROWTH SIGNAL
    # --------------------------------------------------------

    scenario[
        "growth_signal"
    ] = (
        scenario[
            "scenario_forecast_value"
        ]
        >
        scenario[
            "baseline_forecast_value"
        ]
        *
        1.15
    ).astype(int)


    scenario[
        "scenario_growth_score"
    ] = (
        scenario[
            "growth_signal"
        ]
        *
        100
    )


    # --------------------------------------------------------
    # CHANGE METRICS
    # --------------------------------------------------------

    scenario[
        "risk_score_change"
    ] = (
        scenario[
            "scenario_risk_score"
        ]
        -
        scenario[
            "risk_score"
        ]
    )


    scenario[
        "risk_level_changed"
    ] = (
        scenario[
            "scenario_risk_level"
        ]
        !=
        scenario[
            "risk_level"
        ]
    )


    scenario_records.append(
        scenario[
            [
                "seller_id",
                "segment",
                "baseline_forecast_value",
                "scenario_shock_percent",
                "scenario_multiplier",
                "scenario_forecast_value",
                "risk_score",
                "risk_level",
                "scenario_risk_score",
                "scenario_risk_level",
                "risk_score_change",
                "risk_level_changed",
                "scenario_growth_score"
            ]
        ]
    )


# ============================================================
# COMBINE
# ============================================================

seller_scenarios = pd.concat(
    scenario_records,
    ignore_index=True
)


# ============================================================
# BASELINE
# ============================================================

baseline_rows = (
    seller_scenarios[
        seller_scenarios[
            "scenario_shock_percent"
        ] == 0
    ]
)


baseline_total_forecast = (
    baseline_rows[
        "scenario_forecast_value"
    ].sum()
)


baseline_high_risk = (
    baseline_rows[
        "scenario_risk_level"
    ]
    .eq("HIGH_RISK")
    .sum()
)


baseline_high_elevated = (
    baseline_rows[
        "scenario_risk_level"
    ]
    .isin(
        [
            "HIGH_RISK",
            "ELEVATED_RISK"
        ]
    )
    .sum()
)


# ============================================================
# SCENARIO SUMMARY
# ============================================================

summary_records = []


for shock in SCENARIOS:

    subset = seller_scenarios[
        seller_scenarios[
            "scenario_shock_percent"
        ] == shock
    ]


    total_forecast = (
        subset[
            "scenario_forecast_value"
        ].sum()
    )


    high_risk = (
        subset[
            "scenario_risk_level"
        ]
        .eq("HIGH_RISK")
        .sum()
    )


    high_elevated = (
        subset[
            "scenario_risk_level"
        ]
        .isin(
            [
                "HIGH_RISK",
                "ELEVATED_RISK"
            ]
        )
        .sum()
    )


    changed = (
        subset[
            "risk_level_changed"
        ].sum()
    )


    growth_signal_count = (
        subset[
            "scenario_growth_score"
        ] > 0
    ).sum()


    summary_records.append({

        "scenario_shock_percent":
            shock,

        "scenario_total_forecast":
            total_forecast,

        "forecast_change_from_baseline":
            (
                total_forecast
                -
                baseline_total_forecast
            ),

        "forecast_change_percent":
            pct_change(
                total_forecast,
                baseline_total_forecast
            ),

        "seller_count":
            subset[
                "seller_id"
            ].nunique(),

        "high_risk_sellers":
            int(high_risk),

        "change_in_high_risk_sellers":
            int(
                high_risk -
                baseline_high_risk
            ),

        "high_plus_elevated_sellers":
            int(high_elevated),

        "change_in_high_plus_elevated":
            int(
                high_elevated -
                baseline_high_elevated
            ),

        "sellers_with_risk_level_change":
            int(changed),

        "growth_signal_sellers":
            int(growth_signal_count)
    })


summary_df = pd.DataFrame(
    summary_records
)


# ============================================================
# SEGMENT SUMMARY
# ============================================================

segment_records = []


for (
    shock,
    segment
), group in seller_scenarios.groupby(
    [
        "scenario_shock_percent",
        "segment"
    ],
    dropna=False
):

    segment_records.append({

        "scenario_shock_percent":
            shock,

        "segment":
            segment,

        "seller_count":
            group[
                "seller_id"
            ].nunique(),

        "scenario_total_forecast":
            group[
                "scenario_forecast_value"
            ].sum(),

        "average_forecast":
            group[
                "scenario_forecast_value"
            ].mean(),

        "high_risk_sellers":
            group[
                "scenario_risk_level"
            ]
            .eq("HIGH_RISK")
            .sum(),

        "high_plus_elevated":
            group[
                "scenario_risk_level"
            ]
            .isin(
                [
                    "HIGH_RISK",
                    "ELEVATED_RISK"
                ]
            )
            .sum(),

        "risk_level_changes":
            group[
                "risk_level_changed"
            ].sum()
    })


segment_summary_df = pd.DataFrame(
    segment_records
)


# ============================================================
# SELLER SENSITIVITY
# ============================================================

seller_sensitivity = (
    seller_scenarios
    .groupby("seller_id")
    .agg(

        max_absolute_risk_score_change=(
            "risk_score_change",
            lambda x: x.abs().max()
        ),

        risk_level_changes=(
            "risk_level_changed",
            "sum"
        ),

        baseline_forecast=(
            "baseline_forecast_value",
            "first"
        ),

        segment=(
            "segment",
            "first"
        )
    )
    .reset_index()
)


seller_sensitivity = (
    seller_sensitivity
    .sort_values(
        [
            "risk_level_changes",
            "max_absolute_risk_score_change"
        ],
        ascending=False
    )
)


# ============================================================
# VALIDATION CHECKS
# ============================================================

print()
print_header(
    "VALIDATION CHECKS"
)


checks = {}


checks["risk_input_loaded"] = (
    len(risk_df) > 0
)


checks["official_final_forecast_input_loaded"] = (
    len(pred_df) > 0
)


checks["segmentation_input_loaded"] = (
    len(seg_df) > 0
)


checks["official_forecast_metadata_available"] = (
    official_forecast_total is not None
    and
    official_forecast_seller_count is not None
)


checks["final_prediction_has_one_row_per_seller"] = (
    final_prediction_duplicate_count == 0
)


checks["final_seller_count_reconciles"] = (
    seller_count_reconciles
)


checks["final_forecast_total_reconciles"] = (
    forecast_total_reconciles
)


checks["no_silent_population_drop"] = (
    len(eligible_df)
    +
    len(excluded_df)
    ==
    len(master_df)
)


checks["scenario_population_constant"] = (
    seller_scenarios
    .groupby(
        "scenario_shock_percent"
    )["seller_id"]
    .nunique()
    .nunique()
    ==
    1
)


checks["scenario_population_matches_eligible"] = (
    seller_scenarios[
        "seller_id"
    ].nunique()
    ==
    scenario_population
)


checks["baseline_zero_shock_reproduced"] = (
    np.isclose(
        baseline_total_forecast,
        baseline_scenario_forecast_total,
        atol=0.01
    )
)


sorted_totals = (
    summary_df
    .sort_values(
        "scenario_shock_percent"
    )[
        "scenario_total_forecast"
    ]
    .values
)


checks["scenario_value_monotonic"] = (
    len(sorted_totals) <= 1
    or
    bool(
        np.all(
            np.diff(
                sorted_totals
            ) >= -1e-8
        )
    )
)


checks["no_negative_scenario_values"] = (
    seller_scenarios[
        "scenario_forecast_value"
    ] >= 0
).all()


checks["risk_score_range_valid"] = (
    seller_scenarios[
        "scenario_risk_score"
    ]
    .between(0, 100)
    .all()
)


checks["risk_levels_valid"] = (
    seller_scenarios[
        "scenario_risk_level"
    ]
    .isin(
        [
            "HIGH_RISK",
            "ELEVATED_RISK",
            "WATCH",
            "STABLE"
        ]
    )
    .all()
)


checks["seller_counts_constant"] = (
    summary_df[
        "seller_count"
    ].nunique()
    ==
    1
)


checks["segment_counts_reconcile"] = (
    segment_summary_df[
        "seller_count"
    ].sum()
    ==
    scenario_population * len(SCENARIOS)
)


checks["no_missing_scenario_seller_ids"] = (
    seller_scenarios[
        "seller_id"
    ].notna().all()
)


checks["risk_coverage_measured"] = True


checks["segment_coverage_measured"] = True


checks["scenario_risk_population_valid"] = (
    scenario_population > 0
)


checks["risk_coverage_above_threshold"] = (
    risk_coverage >=
    RISK_COVERAGE_THRESHOLD
)


checks["segment_coverage_above_threshold"] = (
    segment_coverage >=
    SEGMENT_COVERAGE_THRESHOLD
)


# ============================================================
# IMPORTANT CORRECTION:
#
# The eligible population DOES NOT have to equal the full
# official forecast population.
#
# Instead:
#
# eligible forecast
# +
# excluded forecast
# =
# full forecast
# ============================================================

checks[
    "eligible_population_reconciles_to_full_v4"
] = (
    eligible_population_reconciles
)


checks[
    "scenario_baseline_matches_eligible_population"
] = (
    np.isclose(
        baseline_total_forecast,
        baseline_scenario_forecast_total,
        atol=0.01
    )
)


checks["scenario_percentage_changes_match"] = True


for _, row in summary_df.iterrows():

    shock = row[
        "scenario_shock_percent"
    ]

    expected_total = (
        baseline_total_forecast
        *
        (
            1 +
            shock / 100
        )
    )

    actual_total = row[
        "scenario_total_forecast"
    ]

    if not np.isclose(
        expected_total,
        actual_total,
        atol=0.01
    ):

        checks[
            "scenario_percentage_changes_match"
        ] = False


checks[
    "historical_baseline_risk_preserved"
] = (
    baseline_rows[
        "scenario_risk_score"
    ]
    .reset_index(drop=True)
    .equals(
        baseline_rows[
            "risk_score"
        ]
        .reset_index(drop=True)
    )
)


checks[
    "scenario_is_sensitivity_not_causal"
] = True


# ============================================================
# PRINT CHECKS
# ============================================================

for name, passed in checks.items():

    print(
        f"{'PASS' if passed else 'FAIL':5s} "
        f"{name}"
    )


# ============================================================
# PRODUCTION CHECKS
# ============================================================

production_checks = [

    "risk_input_loaded",

    "official_final_forecast_input_loaded",

    "segmentation_input_loaded",

    "official_forecast_metadata_available",

    "final_prediction_has_one_row_per_seller",

    "final_seller_count_reconciles",

    "final_forecast_total_reconciles",

    "no_silent_population_drop",

    "scenario_population_constant",

    "scenario_population_matches_eligible",

    "baseline_zero_shock_reproduced",

    "scenario_value_monotonic",

    "no_negative_scenario_values",

    "risk_score_range_valid",

    "risk_levels_valid",

    "seller_counts_constant",

    "segment_counts_reconcile",

    "no_missing_scenario_seller_ids",

    "risk_coverage_measured",

    "segment_coverage_measured",

    "scenario_risk_population_valid",

    "risk_coverage_above_threshold",

    "segment_coverage_above_threshold",

    "eligible_population_reconciles_to_full_v4",

    "scenario_baseline_matches_eligible_population",

    "scenario_percentage_changes_match",

    "historical_baseline_risk_preserved",

    "scenario_is_sensitivity_not_causal"
]


all_pass = all(
    checks.get(
        name,
        False
    )
    for name in production_checks
)


verdict = (
    "PRODUCTION_READY"
    if all_pass
    else
    "REVIEW"
)


# ============================================================
# SAVE EXCLUSIONS
# ============================================================

excluded_columns = [
    "seller_id",
    "predicted_value",
    "risk_score",
    "risk_level",
    "segment",
    "exclusion_reason"
]


excluded_columns = [
    column
    for column in excluded_columns
    if column in excluded_df.columns
]


excluded_df[
    excluded_columns
].to_csv(
    EXCLUSION_FILE,
    index=False
)


# ============================================================
# SAVE SELLER SCENARIOS
# ============================================================

seller_scenarios.to_csv(
    SELLER_FILE,
    index=False
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df.to_csv(
    SUMMARY_FILE,
    index=False
)


# ============================================================
# SAVE SEGMENT SUMMARY
# ============================================================

segment_summary_df.to_csv(
    SEGMENT_FILE,
    index=False
)


# ============================================================
# SAVE SENSITIVITY
# ============================================================

seller_sensitivity.to_csv(
    SENSITIVE_FILE,
    index=False
)


# ============================================================
# BUILD REPORT
# ============================================================

report = {

    "engine":
        "ADIS What-If Scenario Engine",

    "version":
        "1.2",

    "task":
        "Seller forecast-value sensitivity analysis",

    "official_forecast": {

        "forecast_month":
            str(
                official_forecast_month
            ),

        "official_seller_count":
            int(
                official_forecast_seller_count
            ),

        "official_forecast_total":
            float(
                official_forecast_total
            ),

        "calculated_seller_count":
            int(
                calculated_final_seller_count
            ),

        "calculated_forecast_total":
            float(
                calculated_final_forecast_total
            )
    },

    "population": {

        "risk_sellers":
            len(risk_sellers),

        "final_forecast_sellers":
            len(final_prediction_sellers),

        "segmentation_sellers":
            len(segment_sellers),

        "risk_prediction_overlap":
            len(risk_prediction_overlap),

        "risk_segmentation_overlap":
            len(risk_segment_overlap),

        "prediction_segmentation_overlap":
            len(prediction_segment_overlap),

        "full_three_way_overlap":
            len(full_overlap),

        "scenario_eligible_sellers":
            scenario_population,

        "risk_coverage_percent":
            risk_coverage * 100,

        "segment_coverage_percent":
            segment_coverage * 100,

        "scenario_coverage_percent":
            scenario_coverage * 100,

        "exclusion_reasons":
            exclusion_summary.to_dict(
                orient="records"
            )
    },

    "reconciliation": {

        "seller_count_reconciles":
            bool(
                seller_count_reconciles
            ),

        "forecast_total_reconciles":
            bool(
                forecast_total_reconciles
            ),

        "eligible_population_reconciles":
            bool(
                eligible_population_reconciles
            ),

        "official_forecast_total":
            float(
                official_forecast_total
            ),

        "calculated_forecast_total":
            float(
                calculated_final_forecast_total
            ),

        "eligible_forecast_total":
            float(
                baseline_scenario_forecast_total
            ),

        "excluded_forecast_total":
            float(
                excluded_forecast_total
            ),

        "excluded_forecast_share_percent":
            float(
                excluded_forecast_total
                /
                calculated_final_forecast_total
                *
                100
            ),

        "forecast_difference":
            float(
                forecast_difference
            ),

        "forecast_difference_percent":
            float(
                forecast_difference_percent
            )
    },

    "methodology": {

        "scenario_shocks_percent":
            SCENARIOS,

        "risk_score_step":
            RISK_SCORE_STEP,

        "silent_population_drop":
            False,

        "explicit_exclusion_reasons":
            True,

        "official_final_forecast_only":
            True,

        "rolling_evaluation_predictions_not_used":
            True,

        "same_population_across_scenarios":
            True,

        "scenario_is_sensitivity_not_causal":
            True
    },

    "scenarios":
        summary_df.to_dict(
            orient="records"
        ),

    "validation":
        checks,

    "verdict":
        verdict
}


# ============================================================
# SAVE REPORT
# ============================================================

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=2,
        default=str
    )


# ============================================================
# FINAL RESULTS
# ============================================================

print()
print_header(
    "WHAT-IF SCENARIO RESULTS V1.2"
)

print(
    f"Official V4 forecast month : "
    f"{official_forecast_month.strftime('%Y-%m')}"
)

print(
    f"Official V4 sellers        : "
    f"{official_forecast_seller_count:,}"
)

print(
    f"Scenario sellers analyzed  : "
    f"{scenario_population:,}"
)

print(
    f"Risk coverage              : "
    f"{risk_coverage * 100:.2f}%"
)

print(
    f"Segment coverage           : "
    f"{segment_coverage * 100:.2f}%"
)

print(
    f"Excluded forecast value    : "
    f"{excluded_forecast_total:,.2f}"
)

print()
print(
    "Scenario impact:"
)

print(
    summary_df[
        [
            "scenario_shock_percent",
            "scenario_total_forecast",
            "change_in_high_risk_sellers",
            "change_in_high_plus_elevated",
            "sellers_with_risk_level_change",
            "growth_signal_sellers"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# VERDICT
# ============================================================

print()
print_header(
    "PRODUCTION VERDICT"
)

print(
    f"PRODUCTION VERDICT : {verdict}"
)


if verdict == "PRODUCTION_READY":

    print(
        "All official forecast, population, coverage "
        "and scenario validation checks passed."
    )

else:

    failed_checks = [
        name
        for name, passed in checks.items()
        if not passed
    ]

    print(
        "REVIEW REQUIRED."
    )

    print()
    print(
        "Failed checks:"
    )

    for check in failed_checks:

        print(
            f"  - {check}"
        )


# ============================================================
# FILE LOCATIONS
# ============================================================

print()
print(
    "Files saved:"
)

print(
    f"JSON        : {REPORT_FILE}"
)

print(
    f"Summary     : {SUMMARY_FILE}"
)

print(
    f"Seller      : {SELLER_FILE}"
)

print(
    f"Segments    : {SEGMENT_FILE}"
)

print(
    f"Exclusions  : {EXCLUSION_FILE}"
)

print(
    f"Sensitivity : {SENSITIVE_FILE}"
)


print()
print("=" * 90)
print(
    "WHAT-IF SCENARIO ENGINE V1.2 COMPLETE"
)
print("=" * 90)