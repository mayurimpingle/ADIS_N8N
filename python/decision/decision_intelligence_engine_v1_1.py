"""
ADIS — Decision Intelligence Engine V1.2
=========================================

Purpose
-------
Convert upstream analytical evidence into seller-level decisions.

Upstream sources:
    1. Seller Segmentation V2
    2. Segment Risk Detection V1.3
    3. Prediction Engine V4.1
    4. What-If Scenario Engine V1.3

Design principles
-----------------
- Python determines evidence and decisions.
- Risk V1.3 signal columns are authoritative.
- No reconstruction of risk signals.
- No numerical findings are invented.
- No causal claims are made.
- Human approval is required for high/elevated risk.
- What-If is treated as scenario evidence, not prediction.
- Upstream governance is preserved.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(r"C:\Users\jyoti\OneDrive\Desktop\ADIS")

REPORTS_DIR = BASE_DIR / "reports"

SEGMENTATION_DIR = REPORTS_DIR / "segmentation"
RISK_DIR = REPORTS_DIR / "segmentation_risk"
PREDICTION_DIR = REPORTS_DIR / "prediction"
WHAT_IF_DIR = REPORTS_DIR / "what_if"
DECISION_DIR = REPORTS_DIR / "decision_intelligence"

DECISION_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

SEGMENTATION_FILE = (
    SEGMENTATION_DIR / "seller_segments_v2.csv"
)

RISK_FILE = (
    RISK_DIR / "seller_risk_scores_v1_3.csv"
)

PREDICTION_FILE = (
    PREDICTION_DIR / "seller_final_forecast_v4.csv"
)

WHAT_IF_FILE = (
    WHAT_IF_DIR / "seller_what_if_scenarios_v1_3.csv"
)


# ============================================================
# OUTPUT FILES
# ============================================================

SELLER_DECISIONS_FILE = (
    DECISION_DIR / "seller_decisions_v1_2.csv"
)

DECISION_SUMMARY_FILE = (
    DECISION_DIR / "decision_summary_v1_2.csv"
)

ACTION_SUMMARY_FILE = (
    DECISION_DIR / "action_summary_v1_2.csv"
)

TOP_DECISIONS_FILE = (
    DECISION_DIR / "top_decisions_v1_2.csv"
)

REPORT_FILE = (
    DECISION_DIR / "decision_intelligence_report_v1_2.json"
)


# ============================================================
# CONSTANTS
# ============================================================

VERSION = "V1.2"

EXPECTED_SEGMENTATION_ROWS = 3095
EXPECTED_RISK_ROWS = 2000
EXPECTED_FORECAST_ROWS = 719
EXPECTED_WHAT_IF_ROWS = 4879

EXPECTED_DECISION_POPULATION = 3095

RISK_LEVELS = [
    "HIGH_RISK",
    "ELEVATED_RISK",
    "WATCH",
    "STABLE",
    "UNKNOWN",
]

SIGNAL_COLUMNS = [
    "value_decline_signal",
    "order_decline_signal",
    "latest_month_decline_signal",
    "forecast_decline_signal",
]

PERCENTAGE_COLUMNS = [
    "value_change_pct",
    "order_change_pct",
    "latest_month_change_pct",
    "forecast_vs_recent3_pct",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def fail(message):
    """Stop execution with a clear error."""
    print()
    print("=" * 72)
    print("ERROR")
    print("=" * 72)
    print(message)
    sys.exit(1)


def safe_float(value):
    """Convert a value to float safely."""
    if pd.isna(value):
        return np.nan

    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def bool_value(value):
    """
    Robust conversion to Python bool.

    Handles:
        True / False
        numpy.bool_
        strings
        NaN
        nullable pandas values
    """
    if pd.isna(value):
        return False

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, str):
        return value.strip().lower() in {
            "true",
            "1",
            "yes",
            "y",
        }

    try:
        return bool(value)
    except Exception:
        return False


def evidence_strength(evidence_count):
    if evidence_count >= 3:
        return "STRONG"

    if evidence_count == 2:
        return "MODERATE"

    if evidence_count == 1:
        return "LIMITED"

    return "NONE"


def calculate_priority_score(risk_score, evidence_count):
    """
    Priority score:
        risk_score + evidence bonus

    Evidence bonus:
        0 signals -> 0
        1 signal  -> 5
        2 signals -> 10
        3 signals -> 15
        4 signals -> 20

    Maximum = 100
    """
    risk_score = safe_float(risk_score)

    if np.isnan(risk_score):
        risk_score = 0.0

    evidence_bonus = min(int(evidence_count), 4) * 5

    return min(
        100.0,
        max(0.0, risk_score + evidence_bonus),
    )


def determine_action(risk_level, evidence_count):
    """
    Decision policy.

    The policy converts documented risk/evidence into an action.
    """

    if risk_level == "HIGH_RISK":

        if evidence_count >= 3:
            return "IMMEDIATE_SELLER_REVIEW"

        return "PRIORITY_SELLER_REVIEW"

    if risk_level == "ELEVATED_RISK":

        if evidence_count >= 2:
            return "TARGETED_PERFORMANCE_REVIEW"

        if evidence_count == 1:
            return "ENHANCED_MONITORING"

        return "MONITOR_SELLER"

    if risk_level == "WATCH":

        if evidence_count >= 2:
            return "EARLY_WARNING_REVIEW"

        if evidence_count == 1:
            return "EARLY_WARNING_MONITORING"

        return "ROUTINE_MONITORING"

    if risk_level == "STABLE":

        if evidence_count >= 3:
            return "STABILITY_CHECK"

        return "MAINTAIN_MONITORING"

    return "DATA_REVIEW_REQUIRED"


def determine_confidence(risk_level, evidence_count):

    if evidence_count >= 3:
        return "HIGH"

    if evidence_count == 2:
        return "MEDIUM_HIGH"

    if evidence_count == 1:
        return "MEDIUM"

    if risk_level in {
        "HIGH_RISK",
        "ELEVATED_RISK",
    }:
        return "MEDIUM"

    return "LOW"


def determine_governance(risk_level, confidence, action):

    if action == "DATA_REVIEW_REQUIRED":
        return "HUMAN_REVIEW"

    if risk_level in {
        "HIGH_RISK",
        "ELEVATED_RISK",
    }:
        return "HUMAN_APPROVAL"

    if confidence == "LOW":
        return "HUMAN_REVIEW"

    return "MONITOR"


def load_csv(path, name):

    if not path.exists():
        fail(
            f"{name} file was not found:\n"
            f"{path}"
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        fail(
            f"Could not read {name}:\n"
            f"{path}\n\n"
            f"Error: {exc}"
        )

    return df


def validate_required_columns(
    df,
    required_columns,
    dataset_name,
):

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:
        fail(
            f"{dataset_name} is missing required columns:\n"
            + "\n".join(f"  - {c}" for c in missing)
        )


# ============================================================
# LOAD UPSTREAM INTELLIGENCE
# ============================================================

print("=" * 72)
print("ADIS DECISION INTELLIGENCE ENGINE V1.2")
print("Risk-Signal Aligned / Evidence-Based Action Recommendation")
print("=" * 72)

print()
print("Loading upstream intelligence...")


segmentation = load_csv(
    SEGMENTATION_FILE,
    "Segmentation V2",
)

risk = load_csv(
    RISK_FILE,
    "Risk V1.3",
)

forecast = load_csv(
    PREDICTION_FILE,
    "Prediction V4.1",
)

what_if = load_csv(
    WHAT_IF_FILE,
    "What-If V1.3",
)


print(f"Segmentation rows : {len(segmentation):,}")
print(f"Risk rows         : {len(risk):,}")
print(f"Forecast rows     : {len(forecast):,}")
print(f"What-If rows      : {len(what_if):,}")


# ============================================================
# BASIC UPSTREAM VALIDATION
# ============================================================

validate_required_columns(
    segmentation,
    ["seller_id"],
    "Segmentation V2",
)

validate_required_columns(
    risk,
    [
        "seller_id",
        "risk_score",
        "risk_level",
        *SIGNAL_COLUMNS,
        *PERCENTAGE_COLUMNS,
    ],
    "Risk V1.3",
)

validate_required_columns(
    forecast,
    ["seller_id"],
    "Prediction V4.1",
)

validate_required_columns(
    what_if,
    ["seller_id"],
    "What-If V1.3",
)


# ============================================================
# NORMALIZE SELLER IDs
# ============================================================

for df in [
    segmentation,
    risk,
    forecast,
    what_if,
]:

    df["seller_id"] = (
        df["seller_id"]
        .astype(str)
        .str.strip()
    )


# ============================================================
# DUPLICATE VALIDATION
# ============================================================

if segmentation["seller_id"].duplicated().any():
    fail(
        "Segmentation V2 contains duplicate seller_id values."
    )

if risk["seller_id"].duplicated().any():
    fail(
        "Risk V1.3 contains duplicate seller_id values."
    )

if forecast["seller_id"].duplicated().any():
    fail(
        "Prediction V4.1 contains duplicate seller_id values."
    )


# ============================================================
# AUTHORITATIVE RISK SIGNAL PREPARATION
# ============================================================

# IMPORTANT:
# We DO NOT reconstruct these signals.
# Risk V1.3 is the authoritative source.

for column in SIGNAL_COLUMNS:

    risk[column] = risk[column].map(bool_value)


for column in PERCENTAGE_COLUMNS:

    risk[column] = pd.to_numeric(
        risk[column],
        errors="coerce",
    )


risk["risk_score"] = pd.to_numeric(
    risk["risk_score"],
    errors="coerce",
)


risk["risk_level"] = (
    risk["risk_level"]
    .astype(str)
    .str.strip()
)


# ============================================================
# CREATE DECISION POPULATION
# ============================================================

# Decision population = ALL segmented sellers.
#
# This is important:
# sellers without a Risk V1.3 row are not silently removed.
# They remain in the decision population and receive
# DATA_REVIEW_REQUIRED / UNKNOWN governance where appropriate.

decision_output = segmentation.copy()


# ============================================================
# MERGE RISK
# ============================================================

risk_columns_to_merge = [
    "seller_id",
    "risk_score",
    "risk_level",
    *SIGNAL_COLUMNS,
    *PERCENTAGE_COLUMNS,
]

risk_subset = risk[
    risk_columns_to_merge
].copy()


decision_output = decision_output.merge(
    risk_subset,
    on="seller_id",
    how="left",
    validate="one_to_one",
)


# ============================================================
# MERGE OFFICIAL FORECAST COVERAGE
# ============================================================

forecast_sellers = set(
    forecast["seller_id"]
)

decision_output["official_forecast_available"] = (
    decision_output["seller_id"]
    .isin(forecast_sellers)
)


# ============================================================
# MERGE WHAT-IF COVERAGE
# ============================================================

what_if_sellers = set(
    what_if["seller_id"]
)

decision_output["what_if_available"] = (
    decision_output["seller_id"]
    .isin(what_if_sellers)
)


# ============================================================
# NORMALIZE MISSING RISK SIGNALS
# ============================================================

for column in SIGNAL_COLUMNS:

    decision_output[column] = (
        decision_output[column]
        .fillna(False)
        .map(bool_value)
    )


# ============================================================
# RISK LEVEL NORMALIZATION
# ============================================================

decision_output["risk_level"] = (
    decision_output["risk_level"]
    .replace(
        {
            "nan": np.nan,
            "None": np.nan,
            "": np.nan,
        }
    )
)

decision_output["risk_level"] = (
    decision_output["risk_level"]
    .fillna("UNKNOWN")
)


# ============================================================
# EVIDENCE COUNT
# ============================================================

decision_output["evidence_count"] = (
    decision_output[SIGNAL_COLUMNS]
    .astype(bool)
    .sum(axis=1)
    .astype(int)
)


# ============================================================
# EVIDENCE STRENGTH
# ============================================================

decision_output["evidence_strength"] = (
    decision_output["evidence_count"]
    .map(evidence_strength)
)


# ============================================================
# PRIORITY SCORE
# ============================================================

decision_output["priority_score"] = (
    decision_output.apply(
        lambda row: calculate_priority_score(
            row["risk_score"],
            row["evidence_count"],
        ),
        axis=1,
    )
)


# ============================================================
# ACTION
# ============================================================

decision_output["recommended_action"] = (
    decision_output.apply(
        lambda row: determine_action(
            row["risk_level"],
            row["evidence_count"],
        ),
        axis=1,
    )
)


# ============================================================
# CONFIDENCE
# ============================================================

decision_output["decision_confidence"] = (
    decision_output.apply(
        lambda row: determine_confidence(
            row["risk_level"],
            row["evidence_count"],
        ),
        axis=1,
    )
)


# ============================================================
# GOVERNANCE
# ============================================================

decision_output["governance"] = (
    decision_output.apply(
        lambda row: determine_governance(
            row["risk_level"],
            row["decision_confidence"],
            row["recommended_action"],
        ),
        axis=1,
    )
)


# ============================================================
# DECISION PRIORITY CLASS
# ============================================================

def priority_class(score):

    if score >= 75:
        return "CRITICAL"

    if score >= 50:
        return "HIGH"

    if score >= 25:
        return "MEDIUM"

    return "MONITOR"


decision_output["priority_class"] = (
    decision_output["priority_score"]
    .map(priority_class)
)


# ============================================================
# DECISION ID
# ============================================================

decision_output["decision_id"] = (
    "DI_V1_2_"
    + decision_output["seller_id"]
)


# ============================================================
# EVIDENCE DESCRIPTION
# ============================================================

def build_evidence_description(row):

    evidence = []

    if row["value_decline_signal"]:
        evidence.append(
            "value_decline"
        )

    if row["order_decline_signal"]:
        evidence.append(
            "order_decline"
        )

    if row["latest_month_decline_signal"]:
        evidence.append(
            "latest_month_decline"
        )

    if row["forecast_decline_signal"]:
        evidence.append(
            "forecast_decline"
        )

    if not evidence:
        return "No deterioration signal"

    return "; ".join(evidence)


decision_output["evidence_description"] = (
    decision_output.apply(
        build_evidence_description,
        axis=1,
    )
)


# ============================================================
# DECISION RATIONALE
# ============================================================

def build_rationale(row):

    risk_level = row["risk_level"]
    evidence_count = row["evidence_count"]
    evidence_strength_value = row["evidence_strength"]
    action = row["recommended_action"]

    if risk_level == "UNKNOWN":

        return (
            "Seller is present in the segmentation population "
            "but does not have a Risk V1.3 score. "
            "Further data review is required before applying "
            "a risk-based decision."
        )

    if evidence_count == 0:

        return (
            f"Risk level is {risk_level}. "
            "No deterioration signals are active in the "
            "authoritative Risk V1.3 signal set. "
            f"Recommended action: {action}."
        )

    return (
        f"Risk level is {risk_level} with "
        f"{evidence_count} active deterioration signal(s). "
        f"Evidence strength is {evidence_strength_value}. "
        f"Recommended action: {action}."
    )


decision_output["decision_rationale"] = (
    decision_output.apply(
        build_rationale,
        axis=1,
    )
)


# ============================================================
# SUMMARY COUNTS
# ============================================================

high_risk_count = int(
    (
        decision_output["risk_level"]
        == "HIGH_RISK"
    ).sum()
)

elevated_risk_count = int(
    (
        decision_output["risk_level"]
        == "ELEVATED_RISK"
    ).sum()
)

watch_count = int(
    (
        decision_output["risk_level"]
        == "WATCH"
    ).sum()
)

stable_count = int(
    (
        decision_output["risk_level"]
        == "STABLE"
    ).sum()
)

strong_evidence_count = int(
    (
        decision_output["evidence_strength"]
        == "STRONG"
    ).sum()
)

moderate_evidence_count = int(
    (
        decision_output["evidence_strength"]
        == "MODERATE"
    ).sum()
)

limited_evidence_count = int(
    (
        decision_output["evidence_strength"]
        == "LIMITED"
    ).sum()
)

no_evidence_count = int(
    (
        decision_output["evidence_strength"]
        == "NONE"
    ).sum()
)

critical_actions = int(
    (
        decision_output["priority_class"]
        == "CRITICAL"
    ).sum()
)

high_priority_actions = int(
    (
        decision_output["priority_class"]
        == "HIGH"
    ).sum()
)

medium_priority_actions = int(
    (
        decision_output["priority_class"]
        == "MEDIUM"
    ).sum()
)

monitor_actions = int(
    (
        decision_output["priority_class"]
        == "MONITOR"
    ).sum()
)

human_approval_required = int(
    (
        decision_output["governance"]
        == "HUMAN_APPROVAL"
    ).sum()
)

human_review_required = int(
    (
        decision_output["governance"]
        == "HUMAN_REVIEW"
    ).sum()
)

official_forecast_coverage = int(
    decision_output[
        "official_forecast_available"
    ].sum()
)

what_if_coverage = int(
    decision_output[
        "what_if_available"
    ].sum()
)


# ============================================================
# DISPLAY SUMMARY
# ============================================================

print()
print("=" * 72)
print("DECISION INTELLIGENCE SUMMARY")
print("=" * 72)

print(
    f"Decision population       : "
    f"{len(decision_output):,}"
)

print(
    f"High-risk sellers         : "
    f"{high_risk_count:,}"
)

print(
    f"Elevated-risk sellers     : "
    f"{elevated_risk_count:,}"
)

print(
    f"Watch sellers             : "
    f"{watch_count:,}"
)

print(
    f"Stable sellers            : "
    f"{stable_count:,}"
)

print(
    f"Strong evidence           : "
    f"{strong_evidence_count:,}"
)

print(
    f"Moderate evidence         : "
    f"{moderate_evidence_count:,}"
)

print(
    f"Limited evidence          : "
    f"{limited_evidence_count:,}"
)

print(
    f"No evidence               : "
    f"{no_evidence_count:,}"
)

print(
    f"Critical actions          : "
    f"{critical_actions:,}"
)

print(
    f"High-priority actions     : "
    f"{high_priority_actions:,}"
)

print(
    f"Medium-priority actions   : "
    f"{medium_priority_actions:,}"
)

print(
    f"Monitor actions           : "
    f"{monitor_actions:,}"
)

print(
    f"Human approval required   : "
    f"{human_approval_required:,}"
)

print(
    f"Human review required     : "
    f"{human_review_required:,}"
)

print(
    f"Official forecast coverage: "
    f"{official_forecast_coverage:,}"
)

print(
    f"What-If coverage          : "
    f"{what_if_coverage:,}"
)


# ============================================================
# VALIDATION
# ============================================================

checks = {}


# ------------------------------------------------------------
# Population checks
# ------------------------------------------------------------

checks[
    "segmentation_population_3095"
] = (
    len(segmentation)
    == EXPECTED_SEGMENTATION_ROWS
)

checks[
    "risk_population_2000"
] = (
    len(risk)
    == EXPECTED_RISK_ROWS
)

checks[
    "official_forecast_population_719"
] = (
    len(forecast)
    == EXPECTED_FORECAST_ROWS
)

checks[
    "what_if_rows_4879"
] = (
    len(what_if)
    == EXPECTED_WHAT_IF_ROWS
)

checks[
    "decision_population_3095"
] = (
    len(decision_output)
    == EXPECTED_DECISION_POPULATION
)


# ------------------------------------------------------------
# Unique seller checks
# ------------------------------------------------------------

checks[
    "unique_sellers"
] = (
    decision_output["seller_id"]
    .is_unique
)


checks[
    "unique_decision_ids"
] = (
    decision_output["decision_id"]
    .is_unique
)


# ------------------------------------------------------------
# BOOLEAN SIGNAL VALIDATION
# ------------------------------------------------------------

# IMPORTANT FIX:
#
# Do NOT use:
#
#     dtype == bool
#
# because pandas/numpy/nullable boolean columns can have
# different internal dtype representations.
#
# is_bool_dtype() correctly recognises boolean columns.

checks[
    "risk_signals_boolean"
] = all(
    is_bool_dtype(
        decision_output[column]
    )
    for column in SIGNAL_COLUMNS
)


# ------------------------------------------------------------
# Evidence count validation
# ------------------------------------------------------------

recalculated_evidence = (
    decision_output[SIGNAL_COLUMNS]
    .astype(bool)
    .sum(axis=1)
    .astype(int)
)

checks[
    "evidence_count_valid"
] = (
    decision_output["evidence_count"]
    .equals(recalculated_evidence)
)


# ------------------------------------------------------------
# Priority score validation
# ------------------------------------------------------------

recalculated_priority = (
    decision_output.apply(
        lambda row: calculate_priority_score(
            row["risk_score"],
            row["evidence_count"],
        ),
        axis=1,
    )
)

checks[
    "priority_score_valid"
] = np.allclose(
    decision_output["priority_score"]
    .astype(float),
    recalculated_priority.astype(float),
    equal_nan=True,
)


# ------------------------------------------------------------
# Action validation
# ------------------------------------------------------------

checks[
    "actions_present"
] = (
    decision_output["recommended_action"]
    .notna()
    .all()
)


# ------------------------------------------------------------
# Confidence validation
# ------------------------------------------------------------

checks[
    "confidence_present"
] = (
    decision_output["decision_confidence"]
    .notna()
    .all()
)


# ------------------------------------------------------------
# Governance validation
# ------------------------------------------------------------

checks[
    "governance_present"
] = (
    decision_output["governance"]
    .notna()
    .all()
)


# ------------------------------------------------------------
# Deterioration evidence validation
# ------------------------------------------------------------

risk_scored_output = decision_output[
    decision_output["risk_level"].isin(
        [
            "HIGH_RISK",
            "ELEVATED_RISK",
            "WATCH",
        ]
    )
]

checks[
    "deterioration_evidence_detected"
] = (
    len(risk_scored_output) > 0
    and
    (
        risk_scored_output["evidence_count"]
        > 0
    ).all()
)


# ------------------------------------------------------------
# Strong evidence validation
# ------------------------------------------------------------

checks[
    "strong_evidence_detected"
] = (
    (
        decision_output["evidence_count"]
        >= 3
    ).sum()
    > 0
)


# ------------------------------------------------------------
# What-If validation
# ------------------------------------------------------------

what_if_production_ready = False

what_if_report_file = (
    WHAT_IF_DIR /
    "what_if_report_v1_3.json"
)

if what_if_report_file.exists():

    try:

        with open(
            what_if_report_file,
            "r",
            encoding="utf-8",
        ) as f:

            what_if_report = json.load(f)

        what_if_verdict = str(
            what_if_report.get(
                "verdict",
                ""
            )
        ).upper()

        what_if_production_ready = (
            what_if_verdict
            == "PRODUCTION_READY"
        )

    except Exception:

        what_if_production_ready = False


checks[
    "what_if_production_ready"
] = what_if_production_ready


# ------------------------------------------------------------
# Risk methodology validation
# ------------------------------------------------------------

risk_methodology_valid = (
    len(risk) == 2000
    and
    all(
        is_bool_dtype(risk[column])
        for column in SIGNAL_COLUMNS
    )
    and
    risk["risk_score"].notna().all()
    and
    risk["risk_level"].notna().all()
)

checks[
    "risk_methodology_validated"
] = risk_methodology_valid


# ============================================================
# VALIDATION OUTPUT
# ============================================================

print()
print("VALIDATION")

for check_name, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(
        f"{status} {check_name}"
    )


passed_checks = sum(
    bool(value)
    for value in checks.values()
)

total_checks = len(checks)

all_pass = (
    passed_checks
    == total_checks
)


# ============================================================
# VERDICT
# ============================================================

if all_pass:

    verdict = "PRODUCTION_READY"

else:

    verdict = "REVIEW_REQUIRED"


print()
print(
    f"Validation : "
    f"{passed_checks}/{total_checks}"
)

print(
    f"VERDICT    : "
    f"{verdict}"
)


# ============================================================
# CREATE DECISION SUMMARY
# ============================================================

summary_rows = [

    {
        "metric": "decision_population",
        "value": len(decision_output),
    },

    {
        "metric": "high_risk_sellers",
        "value": high_risk_count,
    },

    {
        "metric": "elevated_risk_sellers",
        "value": elevated_risk_count,
    },

    {
        "metric": "watch_sellers",
        "value": watch_count,
    },

    {
        "metric": "stable_sellers",
        "value": stable_count,
    },

    {
        "metric": "strong_evidence",
        "value": strong_evidence_count,
    },

    {
        "metric": "moderate_evidence",
        "value": moderate_evidence_count,
    },

    {
        "metric": "limited_evidence",
        "value": limited_evidence_count,
    },

    {
        "metric": "no_evidence",
        "value": no_evidence_count,
    },

    {
        "metric": "critical_actions",
        "value": critical_actions,
    },

    {
        "metric": "high_priority_actions",
        "value": high_priority_actions,
    },

    {
        "metric": "medium_priority_actions",
        "value": medium_priority_actions,
    },

    {
        "metric": "monitor_actions",
        "value": monitor_actions,
    },

    {
        "metric": "human_approval_required",
        "value": human_approval_required,
    },

    {
        "metric": "human_review_required",
        "value": human_review_required,
    },

    {
        "metric": "official_forecast_coverage",
        "value": official_forecast_coverage,
    },

    {
        "metric": "what_if_coverage",
        "value": what_if_coverage,
    },

    {
        "metric": "validation_passed",
        "value": passed_checks,
    },

    {
        "metric": "validation_total",
        "value": total_checks,
    },

    {
        "metric": "verdict",
        "value": verdict,
    },
]

decision_summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# ACTION SUMMARY
# ============================================================

action_summary = (
    decision_output
    .groupby(
        [
            "recommended_action",
            "priority_class",
            "governance",
        ],
        dropna=False,
    )
    .size()
    .reset_index(
        name="seller_count"
    )
    .sort_values(
        "seller_count",
        ascending=False,
    )
)


# ============================================================
# TOP DECISIONS
# ============================================================

top_decisions = (
    decision_output
    .sort_values(
        [
            "priority_score",
            "evidence_count",
            "risk_score",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    )
    .head(100)
    .copy()
)


# ============================================================
# COLUMN ORDER
# ============================================================

preferred_columns = [

    "decision_id",
    "seller_id",

    "segment_id",
    "segment_label",

    "risk_level",
    "risk_score",

    "value_decline_signal",
    "order_decline_signal",
    "latest_month_decline_signal",
    "forecast_decline_signal",

    "value_change_pct",
    "order_change_pct",
    "latest_month_change_pct",
    "forecast_vs_recent3_pct",

    "evidence_count",
    "evidence_strength",
    "evidence_description",

    "priority_score",
    "priority_class",

    "recommended_action",
    "decision_confidence",
    "governance",

    "official_forecast_available",
    "what_if_available",

    "decision_rationale",
]


remaining_columns = [
    column
    for column in decision_output.columns
    if column not in preferred_columns
]


decision_output = decision_output[
    preferred_columns
    + remaining_columns
]


# ============================================================
# SAVE CSV OUTPUTS
# ============================================================

decision_output.to_csv(
    SELLER_DECISIONS_FILE,
    index=False,
)

decision_summary.to_csv(
    DECISION_SUMMARY_FILE,
    index=False,
)

action_summary.to_csv(
    ACTION_SUMMARY_FILE,
    index=False,
)

top_decisions.to_csv(
    TOP_DECISIONS_FILE,
    index=False,
)


# ============================================================
# BUILD JSON REPORT
# ============================================================

report = {

    "engine": "ADIS Decision Intelligence Engine",

    "version": VERSION,

    "verdict": verdict,

    "decision_population": int(
        len(decision_output)
    ),

    "upstream": {

        "segmentation_rows": int(
            len(segmentation)
        ),

        "risk_rows": int(
            len(risk)
        ),

        "forecast_rows": int(
            len(forecast)
        ),

        "what_if_rows": int(
            len(what_if)
        ),

    },

    "risk_distribution": {

        "HIGH_RISK": high_risk_count,

        "ELEVATED_RISK": elevated_risk_count,

        "WATCH": watch_count,

        "STABLE": stable_count,

        "UNKNOWN": int(
            (
                decision_output["risk_level"]
                == "UNKNOWN"
            ).sum()
        ),

    },

    "evidence_distribution": {

        "STRONG": strong_evidence_count,

        "MODERATE": moderate_evidence_count,

        "LIMITED": limited_evidence_count,

        "NONE": no_evidence_count,

    },

    "action_distribution": {

        "CRITICAL": critical_actions,

        "HIGH": high_priority_actions,

        "MEDIUM": medium_priority_actions,

        "MONITOR": monitor_actions,

    },

    "governance_distribution": {

        "HUMAN_APPROVAL": human_approval_required,

        "HUMAN_REVIEW": human_review_required,

        "MONITOR": int(
            (
                decision_output["governance"]
                == "MONITOR"
            ).sum()
        ),

    },

    "coverage": {

        "official_forecast_sellers":
            official_forecast_coverage,

        "what_if_sellers":
            what_if_coverage,

    },

    "methodology": {

        "authoritative_risk_signals":
            SIGNAL_COLUMNS,

        "evidence_rule":
            "Count active Risk V1.3 deterioration signals.",

        "strong_evidence":
            "3 or more active signals.",

        "moderate_evidence":
            "2 active signals.",

        "limited_evidence":
            "1 active signal.",

        "priority_rule":
            "Risk score plus up to 20 evidence points, capped at 100.",

        "high_risk_governance":
            "Human approval required.",

        "elevated_risk_governance":
            "Human approval required.",

        "unknown_risk_governance":
            "Human review required.",

        "what_if_interpretation":
            "Scenario evidence only; not a forecast.",

    },

    "validation": {

        "passed": int(
            passed_checks
        ),

        "total": int(
            total_checks
        ),

        "all_pass": bool(
            all_pass
        ),

        "checks": {
            key: bool(value)
            for key, value
            in checks.items()
        },

    },

    "outputs": {

        "seller_decisions":
            str(SELLER_DECISIONS_FILE),

        "decision_summary":
            str(DECISION_SUMMARY_FILE),

        "action_summary":
            str(ACTION_SUMMARY_FILE),

        "top_decisions":
            str(TOP_DECISIONS_FILE),

        "report":
            str(REPORT_FILE),

    },

}


# ============================================================
# SAVE JSON REPORT
# ============================================================

with open(
    REPORT_FILE,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 72)
print("OUTPUTS")
print("=" * 72)

print(
    SELLER_DECISIONS_FILE
)

print(
    DECISION_SUMMARY_FILE
)

print(
    ACTION_SUMMARY_FILE
)

print(
    TOP_DECISIONS_FILE
)

print(
    REPORT_FILE
)

print()
print("=" * 72)

if verdict == "PRODUCTION_READY":

    print(
        "DECISION INTELLIGENCE ENGINE V1.2 "
        "PRODUCTION READY"
    )

else:

    print(
        "DECISION INTELLIGENCE ENGINE V1.2 "
        "REQUIRES REVIEW"
    )

print("=" * 72)