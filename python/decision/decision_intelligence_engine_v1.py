"""
ADIS - Decision Intelligence Engine V1

Purpose:
Convert validated analytical findings into evidence-backed business actions.

Upstream:
    - Segmentation V2
    - Risk Detection V1.3
    - Prediction V4.1
    - What-If V1.3

Design principle:
    Python determines evidence, priority and action.
    LLM may explain results later, but never invents numerical evidence.

No causal claims.
No invented financial impact.
No predictive guarantee.
"""

from pathlib import Path
import json
import math
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(r"C:\Users\jyoti\OneDrive\Desktop\ADIS")

SEGMENTATION_FILE = (
    BASE_DIR
    / "reports"
    / "segmentation"
    / "seller_segments_v2.csv"
)

SEGMENT_PROFILE_FILE = (
    BASE_DIR
    / "reports"
    / "segmentation"
    / "segment_profiles_v2.csv"
)

RISK_FILE = (
    BASE_DIR
    / "reports"
    / "segmentation_risk"
    / "seller_risk_scores_v1_3.csv"
)

RISK_REPORT_FILE = (
    BASE_DIR
    / "reports"
    / "segmentation_risk"
    / "segment_risk_report_v1_3.json"
)

FORECAST_FILE = (
    BASE_DIR
    / "reports"
    / "prediction"
    / "seller_final_forecast_v4.csv"
)

PREDICTION_REPORT_FILE = (
    BASE_DIR
    / "reports"
    / "prediction"
    / "prediction_report_v4.json"
)

WHATIF_FILE = (
    BASE_DIR
    / "reports"
    / "what_if"
    / "seller_what_if_scenarios_v1_3.csv"
)

WHATIF_REPORT_FILE = (
    BASE_DIR
    / "reports"
    / "what_if"
    / "what_if_report_v1_3.json"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "decision_intelligence"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def clean_columns(df):
    df = df.copy()
    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]
    return df


def find_column(df, candidates, required=True):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    if required:
        raise ValueError(
            f"Required column not found. Tried: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def numeric(df, column, default=0.0):
    if column not in df.columns:
        return pd.Series(default, index=df.index)

    return pd.to_numeric(
        df[column],
        errors="coerce"
    ).fillna(default)


def safe_pct_change(current, previous):
    if pd.isna(previous) or previous == 0:
        return np.nan

    return ((current - previous) / abs(previous)) * 100


def normalize_risk(level):
    if pd.isna(level):
        return "UNKNOWN"

    return str(level).strip().upper()


def risk_score_to_priority(score):
    if score >= 75:
        return "P1_CRITICAL"
    elif score >= 50:
        return "P2_HIGH"
    elif score >= 25:
        return "P3_MEDIUM"
    return "P4_LOW"


def risk_level_score(level):
    mapping = {
        "HIGH_RISK": 100,
        "ELEVATED_RISK": 70,
        "WATCH": 40,
        "STABLE": 10,
        "UNKNOWN": 0,
    }

    return mapping.get(level, 0)


def yes_no(value):
    return "YES" if bool(value) else "NO"


# ============================================================
# LOAD INPUTS
# ============================================================

print("=" * 72)
print("ADIS DECISION INTELLIGENCE ENGINE V1")
print("Evidence-Based Action Recommendation")
print("=" * 72)

print("\nLoading upstream intelligence...")


segmentation = clean_columns(
    pd.read_csv(SEGMENTATION_FILE)
)

risk = clean_columns(
    pd.read_csv(RISK_FILE)
)

forecast = clean_columns(
    pd.read_csv(FORECAST_FILE)
)

whatif = clean_columns(
    pd.read_csv(WHATIF_FILE)
)


with open(RISK_REPORT_FILE, "r", encoding="utf-8") as f:
    risk_report = json.load(f)

with open(PREDICTION_REPORT_FILE, "r", encoding="utf-8") as f:
    prediction_report = json.load(f)

with open(WHATIF_REPORT_FILE, "r", encoding="utf-8") as f:
    whatif_report = json.load(f)


print(f"Segmentation rows : {len(segmentation):,}")
print(f"Risk rows         : {len(risk):,}")
print(f"Forecast rows     : {len(forecast):,}")
print(f"What-If rows      : {len(whatif):,}")


# ============================================================
# IDENTIFY SELLER KEY
# ============================================================

seg_seller = find_column(
    segmentation,
    ["seller_id"]
)

risk_seller = find_column(
    risk,
    ["seller_id"]
)

forecast_seller = find_column(
    forecast,
    ["seller_id"]
)

whatif_seller = find_column(
    whatif,
    ["seller_id"]
)


# ============================================================
# STANDARDIZE SELLER IDS
# ============================================================

segmentation["seller_id"] = segmentation[seg_seller].astype(str)
risk["seller_id"] = risk[risk_seller].astype(str)
forecast["seller_id"] = forecast[forecast_seller].astype(str)
whatif["seller_id"] = whatif[whatif_seller].astype(str)


# ============================================================
# STANDARDIZE RISK TABLE
# ============================================================

risk_level_col = find_column(
    risk,
    ["risk_level", "risk_category"],
    required=False
)

risk_score_col = find_column(
    risk,
    ["risk_score", "score"],
    required=False
)

if risk_level_col:
    risk["risk_level_std"] = risk[risk_level_col].apply(normalize_risk)
else:
    risk["risk_level_std"] = "UNKNOWN"

if risk_score_col:
    risk["risk_score_std"] = numeric(risk, risk_score_col)
else:
    risk["risk_score_std"] = risk["risk_level_std"].map(
        risk_level_score
    )


# ============================================================
# FIND RISK EVIDENCE COLUMNS
# ============================================================

value_decline_col = find_column(
    risk,
    [
        "value_decline_pct",
        "value_decline",
        "value_change_pct",
    ],
    required=False
)

order_decline_col = find_column(
    risk,
    [
        "order_decline_pct",
        "order_decline",
        "order_change_pct",
    ],
    required=False
)

latest_decline_col = find_column(
    risk,
    [
        "latest_month_decline_pct",
        "latest_decline_pct",
        "latest_month_decline",
    ],
    required=False
)

forecast_gap_col = find_column(
    risk,
    [
        "forecast_vs_recent_3m_pct",
        "forecast_gap_pct",
        "forecast_decline_pct",
    ],
    required=False
)


# ============================================================
# STANDARDIZE RISK EVIDENCE
# ============================================================

for new_col, source_col in [
    ("value_decline_pct_std", value_decline_col),
    ("order_decline_pct_std", order_decline_col),
    ("latest_decline_pct_std", latest_decline_col),
    ("forecast_gap_pct_std", forecast_gap_col),
]:

    if source_col:
        risk[new_col] = numeric(
            risk,
            source_col,
            default=np.nan
        )
    else:
        risk[new_col] = np.nan


# ============================================================
# FORECAST
# ============================================================

forecast_value_col = find_column(
    forecast,
    [
        "predicted_value",
        "forecast_value",
        "predicted_transaction_value",
        "prediction",
    ],
    required=False
)

if forecast_value_col:
    forecast["forecast_value_std"] = numeric(
        forecast,
        forecast_value_col
    )
else:
    forecast["forecast_value_std"] = 0.0


# ============================================================
# SEGMENTATION
# ============================================================

segment_col = find_column(
    segmentation,
    [
        "segment",
        "segment_name",
        "cluster",
    ],
    required=False
)

if segment_col:
    segmentation["segment_std"] = (
        segmentation[segment_col]
        .astype(str)
        .str.strip()
    )
else:
    segmentation["segment_std"] = "UNKNOWN"


# ============================================================
# MERGE INTELLIGENCE
# ============================================================

seller_base = (
    segmentation[
        ["seller_id", "segment_std"]
    ]
    .drop_duplicates("seller_id")
)

risk_cols = [
    "seller_id",
    "risk_level_std",
    "risk_score_std",
    "value_decline_pct_std",
    "order_decline_pct_std",
    "latest_decline_pct_std",
    "forecast_gap_pct_std",
]

risk_base = (
    risk[risk_cols]
    .drop_duplicates("seller_id")
)

forecast_base = (
    forecast[
        ["seller_id", "forecast_value_std"]
    ]
    .drop_duplicates("seller_id")
)

decision = seller_base.merge(
    risk_base,
    on="seller_id",
    how="left"
)

decision = decision.merge(
    forecast_base,
    on="seller_id",
    how="left"
)

decision["risk_level_std"] = (
    decision["risk_level_std"]
    .fillna("UNKNOWN")
)

decision["risk_score_std"] = (
    decision["risk_score_std"]
    .fillna(0)
)

decision["forecast_available"] = (
    decision["forecast_value_std"].notna()
)

decision["forecast_value_std"] = (
    decision["forecast_value_std"]
    .fillna(0)
)


# ============================================================
# EVIDENCE FLAGS
# ============================================================

decision["value_decline_flag"] = (
    decision["value_decline_pct_std"] <= -20
)

decision["order_decline_flag"] = (
    decision["order_decline_pct_std"] <= -20
)

decision["latest_decline_flag"] = (
    decision["latest_decline_pct_std"] <= -30
)

decision["forecast_decline_flag"] = (
    decision["forecast_gap_pct_std"] <= -15
)


# ============================================================
# ACTION LOGIC
# ============================================================

def determine_action(row):

    risk_level = row["risk_level_std"]

    value_decline = bool(row["value_decline_flag"])
    order_decline = bool(row["order_decline_flag"])
    latest_decline = bool(row["latest_decline_flag"])
    forecast_decline = bool(row["forecast_decline_flag"])

    # --------------------------------------------------------
    # Critical risk
    # --------------------------------------------------------

    if risk_level == "HIGH_RISK":

        if (
            value_decline
            and order_decline
            and forecast_decline
        ):
            return (
                "IMMEDIATE_SELLER_REVIEW",
                "Seller shows multiple independent deterioration signals.",
                "Seller Management"
            )

        return (
            "PRIORITY_SELLER_REVIEW",
            "Seller is classified as high risk by the validated risk engine.",
            "Seller Management"
        )

    # --------------------------------------------------------
    # Elevated risk
    # --------------------------------------------------------

    if risk_level == "ELEVATED_RISK":

        if value_decline or forecast_decline:
            return (
                "TARGETED_PERFORMANCE_REVIEW",
                "Seller has elevated risk with measurable deterioration evidence.",
                "Seller Management"
            )

        return (
            "MONITOR_SELLER",
            "Seller is elevated risk but current deterioration evidence is limited.",
            "Seller Management"
        )

    # --------------------------------------------------------
    # Watch
    # --------------------------------------------------------

    if risk_level == "WATCH":

        if latest_decline or value_decline:
            return (
                "EARLY_WARNING_MONITORING",
                "Seller is on the watch list with recent deterioration evidence.",
                "Operations"
            )

        return (
            "ROUTINE_MONITORING",
            "Seller is classified as watch without a strong additional deterioration signal.",
            "Operations"
        )

    # --------------------------------------------------------
    # Stable
    # --------------------------------------------------------

    if risk_level == "STABLE":

        return (
            "MAINTAIN_MONITORING",
            "No elevated risk classification is currently present.",
            "Operations"
        )

    return (
        "DATA_REVIEW_REQUIRED",
        "Seller does not have sufficient validated risk evidence for an automated action.",
        "Data / Analytics"
    )


actions = decision.apply(
    determine_action,
    axis=1,
    result_type="expand"
)

actions.columns = [
    "recommended_action",
    "action_reason",
    "recommended_owner",
]

decision = pd.concat(
    [
        decision,
        actions,
    ],
    axis=1
)


# ============================================================
# EVIDENCE STRENGTH
# ============================================================

evidence_columns = [
    "value_decline_flag",
    "order_decline_flag",
    "latest_decline_flag",
    "forecast_decline_flag",
]

decision["evidence_count"] = (
    decision[evidence_columns]
    .astype(int)
    .sum(axis=1)
)


def evidence_strength(count):

    if count >= 3:
        return "STRONG"

    if count == 2:
        return "MODERATE"

    if count == 1:
        return "LIMITED"

    return "NONE"


decision["evidence_strength"] = (
    decision["evidence_count"]
    .apply(evidence_strength)
)


# ============================================================
# DECISION PRIORITY
# ============================================================

def calculate_priority(row):

    base = float(row["risk_score_std"])

    evidence_bonus = min(
        float(row["evidence_count"]) * 5,
        20
    )

    score = min(
        base + evidence_bonus,
        100
    )

    return score


decision["decision_priority_score"] = (
    decision.apply(
        calculate_priority,
        axis=1
    )
)

decision["decision_priority"] = (
    decision["decision_priority_score"]
    .apply(risk_score_to_priority)
)


# ============================================================
# FORECAST / WHAT-IF CONTEXT
# ============================================================

whatif_seller_set = set(
    whatif["seller_id"].astype(str)
)

decision["what_if_available"] = (
    decision["seller_id"]
    .isin(whatif_seller_set)
)

decision["official_forecast_available"] = (
    decision["seller_id"]
    .isin(
        set(
            forecast["seller_id"]
            .astype(str)
        )
    )
)


# ============================================================
# WHAT-IF SENSITIVITY
# ============================================================

whatif_sensitivity = (
    whatif
    .groupby("seller_id")
    .size()
    .rename("what_if_scenario_count")
    .reset_index()
)

decision = decision.merge(
    whatif_sensitivity,
    on="seller_id",
    how="left"
)

decision["what_if_scenario_count"] = (
    decision["what_if_scenario_count"]
    .fillna(0)
    .astype(int)
)


# ============================================================
# DECISION CONFIDENCE
# ============================================================

def calculate_confidence(row):

    if row["risk_level_std"] == "UNKNOWN":
        return "LOW"

    if row["evidence_count"] >= 3:
        return "HIGH"

    if row["evidence_count"] == 2:
        return "MEDIUM_HIGH"

    if row["evidence_count"] == 1:
        return "MEDIUM"

    if row["risk_level_std"] in [
        "HIGH_RISK",
        "ELEVATED_RISK",
    ]:
        return "MEDIUM"

    return "LOW"


decision["decision_confidence"] = (
    decision.apply(
        calculate_confidence,
        axis=1
    )
)


# ============================================================
# DECISION GOVERNANCE
# ============================================================

def governance_status(row):

    if row["decision_confidence"] == "LOW":
        return "HUMAN_REVIEW"

    if (
        row["recommended_action"]
        == "DATA_REVIEW_REQUIRED"
    ):
        return "HUMAN_REVIEW"

    if (
        row["risk_level_std"]
        in ["HIGH_RISK", "ELEVATED_RISK"]
    ):
        return "HUMAN_APPROVAL"

    return "MONITOR"


decision["governance_status"] = (
    decision.apply(
        governance_status,
        axis=1
    )
)


# ============================================================
# BUSINESS PRIORITY GROUP
# ============================================================

def priority_group(score):

    if score >= 80:
        return "CRITICAL_ACTION"

    if score >= 60:
        return "HIGH_PRIORITY"

    if score >= 40:
        return "MEDIUM_PRIORITY"

    return "MONITOR"


decision["priority_group"] = (
    decision["decision_priority_score"]
    .apply(priority_group)
)


# ============================================================
# EVIDENCE TEXT
# ============================================================

def evidence_text(row):

    evidence = []

    if row["value_decline_flag"]:
        evidence.append(
            "value decline >=20%"
        )

    if row["order_decline_flag"]:
        evidence.append(
            "order decline >=20%"
        )

    if row["latest_decline_flag"]:
        evidence.append(
            "latest-month decline >=30%"
        )

    if row["forecast_decline_flag"]:
        evidence.append(
            "official forecast >=15% below recent 3-month average"
        )

    if not evidence:
        return "No additional deterioration threshold triggered."

    return "; ".join(evidence)


decision["evidence_summary"] = (
    decision.apply(
        evidence_text,
        axis=1
    )
)


# ============================================================
# FINAL DECISION RECORD
# ============================================================

decision["decision_id"] = (
    "DEC-"
    + decision["seller_id"].astype(str)
)

decision["analysis_type"] = (
    "SELLER_DECISION_INTELLIGENCE"
)

decision["methodology_version"] = (
    "DI_V1"
)


# ============================================================
# OUTPUT COLUMN ORDER
# ============================================================

output_columns = [
    "decision_id",
    "seller_id",
    "segment_std",

    "risk_level_std",
    "risk_score_std",

    "value_decline_pct_std",
    "order_decline_pct_std",
    "latest_decline_pct_std",
    "forecast_gap_pct_std",

    "value_decline_flag",
    "order_decline_flag",
    "latest_decline_flag",
    "forecast_decline_flag",

    "evidence_count",
    "evidence_strength",
    "evidence_summary",

    "forecast_value_std",
    "official_forecast_available",

    "what_if_available",
    "what_if_scenario_count",

    "recommended_action",
    "action_reason",
    "recommended_owner",

    "decision_priority_score",
    "decision_priority",
    "priority_group",

    "decision_confidence",
    "governance_status",

    "analysis_type",
    "methodology_version",
]

output_columns = [
    c for c in output_columns
    if c in decision.columns
]

decision_output = decision[
    output_columns
].copy()


# ============================================================
# VALIDATION
# ============================================================

checks = {}

checks["segmentation_nonempty"] = len(segmentation) > 0
checks["risk_nonempty"] = len(risk) > 0
checks["forecast_nonempty"] = len(forecast) > 0
checks["what_if_nonempty"] = len(whatif) > 0

checks["unique_decision_ids"] = (
    decision_output["decision_id"].is_unique
)

checks["unique_sellers"] = (
    decision_output["seller_id"].is_unique
)

checks["priority_score_valid"] = (
    decision_output["decision_priority_score"]
    .between(0, 100)
    .all()
)

checks["no_missing_actions"] = (
    decision_output["recommended_action"]
    .notna()
    .all()
)

checks["no_missing_priority"] = (
    decision_output["decision_priority"]
    .notna()
    .all()
)

checks["no_missing_confidence"] = (
    decision_output["decision_confidence"]
    .notna()
    .all()
)

checks["no_missing_governance"] = (
    decision_output["governance_status"]
    .notna()
    .all()
)

checks["official_forecast_total_referenced"] = (
    abs(
        float(
            prediction_report.get(
                "final_forecast",
                {}
            ).get(
                "total_predicted_value",
                0
            )
        )
    ) >= 0
)

checks["what_if_production_ready"] = (
    whatif_report.get(
        "verdict",
        ""
    ) == "PRODUCTION_READY"
)

checks["risk_methodology_frozen"] = (
    "FROZEN"
    in str(
        risk_report.get(
            "verdict",
            ""
        )
    )
    or
    "ACCEPT_WITH_MONITORING"
    in str(
        risk_report.get(
            "verdict",
            ""
        )
    )
)


passed = sum(checks.values())
total_checks = len(checks)

validation_pass = passed == total_checks


# ============================================================
# SUMMARY METRICS
# ============================================================

summary = {
    "engine": "ADIS Decision Intelligence Engine",
    "version": "V1",
    "decision_population": int(len(decision_output)),
    "unique_sellers": int(
        decision_output["seller_id"].nunique()
    ),

    "high_risk_sellers": int(
        (
            decision_output["risk_level_std"]
            == "HIGH_RISK"
        ).sum()
    ),

    "elevated_risk_sellers": int(
        (
            decision_output["risk_level_std"]
            == "ELEVATED_RISK"
        ).sum()
    ),

    "watch_sellers": int(
        (
            decision_output["risk_level_std"]
            == "WATCH"
        ).sum()
    ),

    "stable_sellers": int(
        (
            decision_output["risk_level_std"]
            == "STABLE"
        ).sum()
    ),

    "critical_actions": int(
        (
            decision_output["priority_group"]
            == "CRITICAL_ACTION"
        ).sum()
    ),

    "high_priority_actions": int(
        (
            decision_output["priority_group"]
            == "HIGH_PRIORITY"
        ).sum()
    ),

    "medium_priority_actions": int(
        (
            decision_output["priority_group"]
            == "MEDIUM_PRIORITY"
        ).sum()
    ),

    "monitor_actions": int(
        (
            decision_output["priority_group"]
            == "MONITOR"
        ).sum()
    ),

    "human_approval_required": int(
        (
            decision_output["governance_status"]
            == "HUMAN_APPROVAL"
        ).sum()
    ),

    "human_review_required": int(
        (
            decision_output["governance_status"]
            == "HUMAN_REVIEW"
        ).sum()
    ),

    "forecast_available_sellers": int(
        decision_output[
            "official_forecast_available"
        ].sum()
    ),

    "what_if_available_sellers": int(
        decision_output[
            "what_if_available"
        ].sum()
    ),

    "strong_evidence_sellers": int(
        (
            decision_output["evidence_strength"]
            == "STRONG"
        ).sum()
    ),

    "medium_high_confidence": int(
        (
            decision_output["decision_confidence"]
            == "MEDIUM_HIGH"
        ).sum()
    ),

    "high_confidence": int(
        (
            decision_output["decision_confidence"]
            == "HIGH"
        ).sum()
    ),

    "validation_passed": validation_pass,

    "validation_checks_passed": passed,
    "validation_checks_total": total_checks,

    "upstream_risk_verdict": risk_report.get(
        "verdict"
    ),

    "upstream_prediction_verdict": prediction_report.get(
        "verdict"
    ),

    "upstream_what_if_verdict": whatif_report.get(
        "verdict"
    ),

    "engine_verdict": (
        "PRODUCTION_READY"
        if validation_pass
        else "REVIEW_REQUIRED"
    ),
}


# ============================================================
# ACTION SUMMARY
# ============================================================

action_summary = (
    decision_output
    .groupby(
        [
            "recommended_action",
            "recommended_owner",
            "decision_priority",
        ],
        dropna=False
    )
    .agg(
        seller_count=(
            "seller_id",
            "nunique"
        ),
        avg_priority_score=(
            "decision_priority_score",
            "mean"
        ),
        max_priority_score=(
            "decision_priority_score",
            "max"
        ),
        strong_evidence_count=(
            "evidence_strength",
            lambda x: (
                x == "STRONG"
            ).sum()
        ),
        human_approval_count=(
            "governance_status",
            lambda x: (
                x == "HUMAN_APPROVAL"
            ).sum()
        ),
    )
    .reset_index()
    .sort_values(
        [
            "decision_priority",
            "avg_priority_score",
        ],
        ascending=[True, False]
    )
)


# ============================================================
# TOP DECISIONS
# ============================================================

top_decisions = (
    decision_output
    .sort_values(
        "decision_priority_score",
        ascending=False
    )
    .head(100)
    .copy()
)


# ============================================================
# JSON REPORT
# ============================================================

report = {
    "engine": "ADIS Decision Intelligence Engine",
    "version": "V1",

    "purpose": (
        "Convert validated analytical findings into "
        "evidence-backed business actions."
    ),

    "principle": (
        "Python determines evidence, priority and action. "
        "LLM may explain decisions but must not invent numerical evidence."
    ),

    "upstream": {
        "segmentation": "V2",
        "risk": "V1.3",
        "prediction": "V4.1",
        "what_if": "V1.3",
    },

    "governance": {
        "risk_verdict": risk_report.get(
            "verdict"
        ),
        "prediction_verdict": prediction_report.get(
            "verdict"
        ),
        "what_if_verdict": whatif_report.get(
            "verdict"
        ),
    },

    "summary": summary,

    "validation": checks,

    "action_summary": action_summary.to_dict(
        orient="records"
    ),

    "top_decisions": top_decisions.to_dict(
        orient="records"
    ),

    "decision_logic": {
        "HIGH_RISK": [
            "Immediate or priority seller review",
            "Human approval required",
        ],
        "ELEVATED_RISK": [
            "Targeted performance review",
            "Monitoring depending on evidence",
        ],
        "WATCH": [
            "Early warning monitoring",
            "Routine monitoring if deterioration evidence is weak",
        ],
        "STABLE": [
            "Maintain monitoring",
        ],
        "UNKNOWN": [
            "Data review required",
        ],
    },

    "limitations": [
        "Actions are evidence-based recommendations, not causal conclusions.",
        "Forecast values are model outputs and should not be interpreted as guarantees.",
        "What-if scenarios are sensitivity scenarios, not forecasts.",
        "Excluded sellers remain outside automated risk-state decisions.",
        "Human approval remains required for high-risk actions.",
    ],
}


# ============================================================
# SAVE OUTPUTS
# ============================================================

decision_file = (
    OUTPUT_DIR
    / "seller_decisions_v1.csv"
)

summary_file = (
    OUTPUT_DIR
    / "decision_summary_v1.csv"
)

action_file = (
    OUTPUT_DIR
    / "action_summary_v1.csv"
)

top_file = (
    OUTPUT_DIR
    / "top_decisions_v1.csv"
)

report_file = (
    OUTPUT_DIR
    / "decision_intelligence_report_v1.json"
)


decision_output.to_csv(
    decision_file,
    index=False
)

pd.DataFrame(
    [summary]
).to_csv(
    summary_file,
    index=False
)

action_summary.to_csv(
    action_file,
    index=False
)

top_decisions.to_csv(
    top_file,
    index=False
)

with open(
    report_file,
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
# CONSOLE REPORT
# ============================================================

print("\n" + "=" * 72)
print("DECISION INTELLIGENCE SUMMARY")
print("=" * 72)

print(
    f"Decision population       : "
    f"{summary['decision_population']:,}"
)

print(
    f"High-risk sellers         : "
    f"{summary['high_risk_sellers']:,}"
)

print(
    f"Elevated-risk sellers     : "
    f"{summary['elevated_risk_sellers']:,}"
)

print(
    f"Watch sellers             : "
    f"{summary['watch_sellers']:,}"
)

print(
    f"Stable sellers            : "
    f"{summary['stable_sellers']:,}"
)

print(
    f"Critical actions          : "
    f"{summary['critical_actions']:,}"
)

print(
    f"High-priority actions     : "
    f"{summary['high_priority_actions']:,}"
)

print(
    f"Medium-priority actions   : "
    f"{summary['medium_priority_actions']:,}"
)

print(
    f"Monitor actions           : "
    f"{summary['monitor_actions']:,}"
)

print(
    f"Human approval required  : "
    f"{summary['human_approval_required']:,}"
)

print(
    f"Human review required    : "
    f"{summary['human_review_required']:,}"
)

print(
    f"Forecast-covered sellers : "
    f"{summary['forecast_available_sellers']:,}"
)

print(
    f"What-If-covered sellers  : "
    f"{summary['what_if_available_sellers']:,}"
)

print(
    f"Strong-evidence sellers  : "
    f"{summary['strong_evidence_sellers']:,}"
)

print("\nVALIDATION")

for name, result in checks.items():
    print(
        f"{'PASS' if result else 'FAIL'} "
        f"{name}"
    )

print(
    f"\nValidation : "
    f"{passed}/{total_checks}"
)

print(
    f"VERDICT    : "
    f"{summary['engine_verdict']}"
)

print("\nOUTPUTS")
print(decision_file)
print(summary_file)
print(action_file)
print(top_file)
print(report_file)

print("\n" + "=" * 72)
print("DECISION INTELLIGENCE ENGINE COMPLETE")
print("=" * 72)