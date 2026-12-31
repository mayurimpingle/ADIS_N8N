"""
ADIS — Segment Risk Detection Engine V1.3
Official Forecast Aligned / Population Reconciled / Coverage Governed

Purpose
-------
Detect seller risk from historical business behavior while optionally enriching
that risk profile with the OFFICIAL V4.1 final forecast.

Important architecture rule
---------------------------
Historical risk scoring does NOT require a prediction.

Forecast signal uses:
    reports/prediction/seller_final_forecast_v4.csv

It does NOT use:
    reports/prediction/seller_predictions_v4.csv

This keeps the risk engine aligned with the production forecast artifact used
by the What-If engine.

Outputs
-------
reports/segmentation_risk/
    segment_risk_report_v1_3.json
    segment_risk_summary_v1_3.csv
    seller_risk_scores_v1_3.csv
    segment_risk_profiles_v1_3.csv
    segment_risk_exclusions_v1_3.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

SEGMENT_FILE = ROOT / "reports" / "segmentation" / "seller_segments_v2.csv"
FORECAST_FILE = ROOT / "reports" / "prediction" / "seller_final_forecast_v4.csv"
FEATURED_FILE = ROOT / "data" / "processed" / "featured_dataset.csv"
PREDICTION_REPORT = ROOT / "reports" / "prediction" / "prediction_report_v4.json"

OUT_DIR = ROOT / "reports" / "segmentation_risk"
OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = OUT_DIR / "segment_risk_report_v1_3.json"
SUMMARY_FILE = OUT_DIR / "segment_risk_summary_v1_3.csv"
RISK_FILE = OUT_DIR / "seller_risk_scores_v1_3.csv"
PROFILE_FILE = OUT_DIR / "segment_risk_profiles_v1_3.csv"
EXCLUSION_FILE = OUT_DIR / "segment_risk_exclusions_v1_3.csv"

VERSION = "1.3"
MIN_HISTORY_MONTHS = 3
MIN_PREDICTION_MATCH_FOR_ANALYZED = 0.90

# Business period discovered from the source data.
BUSINESS_END = pd.Timestamp("2018-12-09 13:24:27")


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def fail(msg: str) -> None:
    raise RuntimeError(msg)


def load_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        fail(f"Missing {name}: {path}")
    df = pd.read_csv(path)
    print(f"{name:24s}: {len(df):,} rows | {len(df.columns):,} columns")
    return df


def clean_id_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip()


def first_existing(df: pd.DataFrame, names: List[str]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def require_columns(df: pd.DataFrame, cols: List[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        fail(f"{name} missing columns: {missing}")


def safe_pct(a: float, b: float) -> float:
    return float(a / b * 100) if b else 0.0


def pct_change(old: float, new: float) -> float:
    if old is None or pd.isna(old) or old == 0:
        return np.nan
    return float((new - old) / abs(old) * 100)


def risk_level(score: int) -> str:
    if score >= 75:
        return "HIGH_RISK"
    if score >= 50:
        return "ELEVATED_RISK"
    if score >= 25:
        return "WATCH"
    return "STABLE"


# ---------------------------------------------------------------------
# LOAD INPUTS
# ---------------------------------------------------------------------

print("\nADIS SEGMENT RISK DETECTION ENGINE V1.3")
print("Official Forecast Aligned / Population Reconciled / Coverage Governed")
print("=" * 76)

segments = load_csv(SEGMENT_FILE, "Segmentation")
forecast = load_csv(FORECAST_FILE, "Official forecast")
featured = load_csv(FEATURED_FILE, "Historical dataset")

prediction_meta = {}
if PREDICTION_REPORT.exists():
    try:
        prediction_meta = json.loads(PREDICTION_REPORT.read_text(encoding="utf-8"))
    except Exception:
        prediction_meta = {}

require_columns(segments, ["seller_id"], "Segmentation")
require_columns(featured, ["seller_id"], "Historical dataset")
require_columns(forecast, ["seller_id"], "Official forecast")

segments["seller_id"] = clean_id_series(segments["seller_id"])
featured["seller_id"] = clean_id_series(featured["seller_id"])
forecast["seller_id"] = clean_id_series(forecast["seller_id"])

# Duplicate seller governance.
if segments["seller_id"].duplicated().any():
    fail("Segmentation contains duplicate seller_id values.")

if forecast["seller_id"].duplicated().any():
    fail("Official final forecast must contain exactly one row per seller.")

# ---------------------------------------------------------------------
# IDENTIFY HISTORICAL FIELDS
# ---------------------------------------------------------------------

date_col = first_existing(
    featured,
    ["shipping_limit_date", "shipping_limit_datetime", "date"]
)
value_col = first_existing(
    featured,
    ["total_item_value", "price", "transaction_value"]
)
order_col = first_existing(featured, ["order_id"])
item_col = first_existing(featured, ["order_item_id"])

require_columns(featured, ["seller_id"], "Historical dataset")

if date_col is None:
    fail("Could not identify the historical date column.")

if value_col is None:
    fail("Could not identify the historical transaction-value column.")

featured[date_col] = pd.to_datetime(featured[date_col], errors="coerce")
featured[value_col] = pd.to_numeric(featured[value_col], errors="coerce").fillna(0)

if order_col:
    featured[order_col] = clean_id_series(featured[order_col])

if item_col:
    featured[item_col] = clean_id_series(featured[item_col])

featured = featured.dropna(subset=[date_col]).copy()

# Business period = continuous core period ending in 2018-12.
business = featured[featured[date_col] <= BUSINESS_END].copy()

business["month"] = business[date_col].dt.to_period("M").dt.to_timestamp()

business_start = business[date_col].min()
business_end = business[date_col].max()

print(f"\nRows inside business period : {len(business):,}")
print(f"Business start              : {business_start}")
print(f"Business end                : {business_end}")

# ---------------------------------------------------------------------
# HISTORY ELIGIBILITY
# ---------------------------------------------------------------------
# Historical risk scoring is independent of forecast availability.
# Sellers need at least MIN_HISTORY_MONTHS active months.

seller_month_counts = (
    business.groupby("seller_id")["month"]
    .nunique()
    .rename("active_months")
)

history_eligible = seller_month_counts[
    seller_month_counts >= MIN_HISTORY_MONTHS
].index

segmented_sellers = set(segments["seller_id"])
history_eligible = set(history_eligible)

risk_sellers = segmented_sellers & history_eligible
unscored_sellers = segmented_sellers - risk_sellers

print(f"\nSegmented sellers          : {len(segmented_sellers):,}")
print(f"History-eligible sellers   : {len(history_eligible):,}")
print(f"Sellers risk-scored        : {len(risk_sellers):,}")
print(f"Sellers not scored         : {len(unscored_sellers):,}")

# ---------------------------------------------------------------------
# OFFICIAL FORECAST VALIDATION
# ---------------------------------------------------------------------

forecast_id_set = set(forecast["seller_id"])

forecast_value_col = first_existing(
    forecast,
    ["predicted_value", "forecast_value", "prediction", "predicted_transaction_value"]
)

if forecast_value_col is None:
    numeric_candidates = [
        c for c in forecast.columns
        if c != "seller_id" and pd.api.types.is_numeric_dtype(forecast[c])
    ]
    if len(numeric_candidates) == 1:
        forecast_value_col = numeric_candidates[0]
    else:
        fail(
            "Could not identify the official forecast value column. "
            f"Numeric candidates: {numeric_candidates}"
        )

forecast[forecast_value_col] = pd.to_numeric(
    forecast[forecast_value_col], errors="coerce"
)

if forecast[forecast_value_col].isna().any():
    fail("Official forecast contains missing/non-numeric prediction values.")

if (forecast[forecast_value_col] < 0).any():
    fail("Official forecast contains negative predicted values.")

# Identify forecast month if available.
forecast_month_col = first_existing(
    forecast,
    ["forecast_month", "target_month", "prediction_month"]
)

if forecast_month_col:
    forecast_months = (
        pd.to_datetime(forecast[forecast_month_col], errors="coerce")
        .dt.to_period("M")
        .astype(str)
        .dropna()
        .unique()
        .tolist()
    )
else:
    forecast_months = []

official_forecast_total = float(forecast[forecast_value_col].sum())
official_forecast_sellers = len(forecast_id_set)

risk_forecast_overlap = risk_sellers & forecast_id_set
seg_forecast_overlap = segmented_sellers & forecast_id_set

print(f"\nOfficial forecast sellers  : {official_forecast_sellers:,}")
print(f"Official forecast total    : {official_forecast_total:,.2f}")
print(f"Forecast month(s)          : {forecast_months or 'not explicitly stored'}")
print(f"Risk/forecast overlap      : {len(risk_forecast_overlap):,}")
print(f"Segment/forecast overlap   : {len(seg_forecast_overlap):,}")

# ---------------------------------------------------------------------
# HISTORICAL SELLER MONTH PANEL
# ---------------------------------------------------------------------

agg = {
    value_col: "sum",
}
if order_col:
    agg[order_col] = "nunique"
if item_col:
    agg[item_col] = "count"

monthly = business.groupby(["seller_id", "month"]).agg(agg).reset_index()

rename_map = {value_col: "monthly_value"}
if order_col:
    rename_map[order_col] = "monthly_orders"
else:
    monthly["monthly_orders"] = 1

if item_col:
    rename_map[item_col] = "monthly_items"
else:
    monthly["monthly_items"] = 1

monthly = monthly.rename(columns=rename_map)

# ---------------------------------------------------------------------
# RISK SCORING
# ---------------------------------------------------------------------
# Same methodology as V1.2:
#   value decline >=20%
#   order decline >=20%
#   latest-month decline >=30%
#   forecast >=15% below recent 3m average
#   peak gap >=50% as context
#
# Historical scoring never depends on forecast existence.
# 25 points per deterioration signal, capped at 100.

rows = []

for seller_id in sorted(risk_sellers):
    s = monthly[monthly["seller_id"] == seller_id].sort_values("month").copy()

    if len(s) < MIN_HISTORY_MONTHS:
        continue

    latest = s.iloc[-1]

    # Previous month.
    prev = s.iloc[-2]

    # Recent 3-month average, including latest.
    recent3 = s.tail(3)

    recent3_value_avg = float(recent3["monthly_value"].mean())
    recent3_order_avg = float(recent3["monthly_orders"].mean())

    value_change = pct_change(
        float(prev["monthly_value"]),
        float(latest["monthly_value"])
    )

    order_change = pct_change(
        float(prev["monthly_orders"]),
        float(latest["monthly_orders"])
    )

    # Compare latest month with the average of the preceding three months.
    preceding3 = s.iloc[:-1].tail(3)

    if len(preceding3):
        preceding3_value_avg = float(preceding3["monthly_value"].mean())
        latest_value_change = pct_change(
            preceding3_value_avg,
            float(latest["monthly_value"])
        )
    else:
        preceding3_value_avg = np.nan
        latest_value_change = np.nan

    peak_value = float(s["monthly_value"].max())
    peak_gap = pct_change(peak_value, float(latest["monthly_value"]))

    # Forecast signal is deliberately optional.
    forecast_available = seller_id in forecast_id_set

    if forecast_available:
        forecast_row = forecast.loc[
            forecast["seller_id"] == seller_id
        ].iloc[0]
        forecast_value = float(forecast_row[forecast_value_col])

        if recent3_value_avg > 0:
            forecast_vs_recent3 = (
                (forecast_value - recent3_value_avg)
                / recent3_value_avg
                * 100
            )
        else:
            forecast_vs_recent3 = np.nan
    else:
        forecast_value = np.nan
        forecast_vs_recent3 = np.nan

    # Signals.
    value_decline_signal = bool(
        pd.notna(value_change) and value_change <= -20
    )

    order_decline_signal = bool(
        pd.notna(order_change) and order_change <= -20
    )

    latest_month_decline_signal = bool(
        pd.notna(latest_value_change) and latest_value_change <= -30
    )

    forecast_decline_signal = bool(
        pd.notna(forecast_vs_recent3) and forecast_vs_recent3 <= -15
    )

    peak_gap_context = bool(
        pd.notna(peak_gap) and peak_gap <= -50
    )

    score = (
        25 * int(value_decline_signal)
        + 25 * int(order_decline_signal)
        + 25 * int(latest_month_decline_signal)
        + 25 * int(forecast_decline_signal)
    )

    rows.append(
        {
            "seller_id": seller_id,
            "active_months": int(len(s)),
            "latest_month": str(latest["month"].date()),
            "previous_month": str(prev["month"].date()),
            "latest_value": float(latest["monthly_value"]),
            "previous_value": float(prev["monthly_value"]),
            "latest_orders": float(latest["monthly_orders"]),
            "previous_orders": float(prev["monthly_orders"]),
            "recent_3m_value_avg": recent3_value_avg,
            "recent_3m_order_avg": recent3_order_avg,
            "preceding_3m_value_avg": preceding3_value_avg,
            "value_change_pct": value_change,
            "order_change_pct": order_change,
            "latest_month_change_pct": latest_value_change,
            "peak_value": peak_value,
            "peak_gap_pct": peak_gap,
            "official_forecast_available": forecast_available,
            "official_forecast_value": forecast_value,
            "forecast_vs_recent3_pct": forecast_vs_recent3,
            "value_decline_signal": value_decline_signal,
            "order_decline_signal": order_decline_signal,
            "latest_month_decline_signal": latest_month_decline_signal,
            "forecast_decline_signal": forecast_decline_signal,
            "peak_gap_context": peak_gap_context,
            "risk_score": int(score),
            "risk_level": risk_level(int(score)),
        }
    )

risk_df = pd.DataFrame(rows)

if risk_df.empty:
    fail("No sellers were eligible for risk scoring.")

# Add segment information.
segment_cols = [
    c for c in segments.columns
    if c != "seller_id"
]

segment_profile = segments[["seller_id"] + segment_cols].copy()

# Avoid collisions with risk columns.
collision_cols = [
    c for c in segment_profile.columns
    if c != "seller_id" and c in risk_df.columns
]
if collision_cols:
    segment_profile = segment_profile.rename(
        columns={c: f"segment_{c}" for c in collision_cols}
    )

risk_df = risk_df.merge(
    segment_profile,
    on="seller_id",
    how="left",
    validate="one_to_one",
)

# ---------------------------------------------------------------------
# EXCLUSIONS
# ---------------------------------------------------------------------

exclusions = []

for seller_id in sorted(unscored_sellers):
    exclusions.append(
        {
            "seller_id": seller_id,
            "exclusion_type": "INSUFFICIENT_HISTORY",
            "scope": "RISK_SCORING",
            "reason": f"Fewer than {MIN_HISTORY_MONTHS} active business months",
        }
    )

for seller_id in sorted(risk_sellers - forecast_id_set):
    exclusions.append(
        {
            "seller_id": seller_id,
            "exclusion_type": "NO_OFFICIAL_FORECAST",
            "scope": "FORECAST_SIGNAL",
            "reason": "Seller has valid historical risk score but is absent from official V4.1 final forecast population",
        }
    )

for seller_id in sorted(forecast_id_set - risk_sellers):
    exclusions.append(
        {
            "seller_id": seller_id,
            "exclusion_type": "NO_RISK_SCORE",
            "scope": "RISK_ANALYSIS",
            "reason": "Seller appears in official final forecast but does not meet historical risk-scoring eligibility",
        }
    )

exclusions_df = pd.DataFrame(exclusions)

# ---------------------------------------------------------------------
# COVERAGE GOVERNANCE
# ---------------------------------------------------------------------

segmented_count = len(segmented_sellers)
risk_scored_count = len(risk_sellers)
unscored_count = len(unscored_sellers)

forecast_count = len(forecast_id_set)

risk_forecast_count = len(risk_forecast_overlap)
risk_forecast_coverage = safe_pct(risk_forecast_count, risk_scored_count)

segment_forecast_coverage = safe_pct(
    len(seg_forecast_overlap), segmented_count
)

# Three-way population checks.
reconciliation_1 = (
    len(risk_sellers) + len(unscored_sellers)
    == segmented_count
)

reconciliation_2 = (
    len(risk_forecast_overlap)
    + len(risk_sellers - forecast_id_set)
    == risk_scored_count
)

reconciliation_3 = (
    len(seg_forecast_overlap)
    + len(segmented_sellers - forecast_id_set)
    == segmented_count
)

reconciliation_4 = (
    len(forecast_id_set & segmented_sellers)
    + len(forecast_id_set - segmented_sellers)
    == forecast_count
)

# Forecast total reconciliation.
forecast_total_reconciles = np.isclose(
    float(forecast[forecast_value_col].sum()),
    official_forecast_total,
    rtol=0,
    atol=0.01,
)

core_checks = {
    "segmentation_unique_seller_ids": not segments["seller_id"].duplicated().any(),
    "forecast_unique_seller_ids": not forecast["seller_id"].duplicated().any(),
    "historical_date_valid": not featured[date_col].isna().any(),
    "risk_scores_nonnegative": bool((risk_df["risk_score"] >= 0).all()),
    "risk_scores_max_100": bool((risk_df["risk_score"] <= 100).all()),
    "risk_levels_valid": bool(
        risk_df["risk_level"].isin(
            ["HIGH_RISK", "ELEVATED_RISK", "WATCH", "STABLE"]
        ).all()
    ),
    "segmentation_population_reconciles": reconciliation_1,
    "risk_population_reconciles": reconciliation_2,
    "segment_forecast_population_reconciles": reconciliation_3,
    "official_forecast_population_reconciles": reconciliation_4,
    "official_forecast_total_reconciles": forecast_total_reconciles,
}

core_pass = all(core_checks.values())
prediction_coverage_pass = (
    risk_forecast_coverage >= MIN_PREDICTION_MATCH_FOR_ANALYZED * 100
)

# ---------------------------------------------------------------------
# VERDICT
# ---------------------------------------------------------------------

if core_pass and prediction_coverage_pass:
    verdict = "PRODUCTION_READY"
elif core_pass:
    verdict = "ACCEPT_WITH_MONITORING"
else:
    verdict = "REVIEW_REQUIRED"

# ---------------------------------------------------------------------
# SUMMARY STATS
# ---------------------------------------------------------------------

risk_counts = (
    risk_df["risk_level"]
    .value_counts()
    .reindex(
        ["HIGH_RISK", "ELEVATED_RISK", "WATCH", "STABLE"],
        fill_value=0,
    )
)

growth_signal_sellers = int(
    (
        (risk_df["value_change_pct"] >= 20)
        | (risk_df["order_change_pct"] >= 20)
        | (risk_df["forecast_vs_recent3_pct"] >= 15)
    ).fillna(False).sum()
)

mean_risk_score = float(risk_df["risk_score"].mean())

# Forecast risk signal statistics only where official forecast exists.
forecast_signal_df = risk_df[
    risk_df["official_forecast_available"]
].copy()

forecast_decline_count = int(
    forecast_signal_df["forecast_decline_signal"].sum()
)

# ---------------------------------------------------------------------
# SEGMENT RISK PROFILE
# ---------------------------------------------------------------------

segment_col = first_existing(
    risk_df,
    ["segment", "cluster", "segment_id", "segment_name"]
)

if segment_col:
    profile = (
        risk_df.groupby(segment_col)
        .agg(
            sellers=("seller_id", "nunique"),
            mean_risk_score=("risk_score", "mean"),
            high_risk=("risk_level", lambda x: (x == "HIGH_RISK").sum()),
            elevated_risk=("risk_level", lambda x: (x == "ELEVATED_RISK").sum()),
            watch=("risk_level", lambda x: (x == "WATCH").sum()),
            stable=("risk_level", lambda x: (x == "STABLE").sum()),
            forecast_covered=("official_forecast_available", "sum"),
        )
        .reset_index()
    )
    profile["forecast_coverage_pct"] = (
        profile["forecast_covered"] / profile["sellers"] * 100
    )
else:
    profile = pd.DataFrame(
        [
            {
                "scope": "ALL_RISK_SCORED",
                "sellers": risk_scored_count,
                "mean_risk_score": mean_risk_score,
                "high_risk": int(risk_counts["HIGH_RISK"]),
                "elevated_risk": int(risk_counts["ELEVATED_RISK"]),
                "watch": int(risk_counts["WATCH"]),
                "stable": int(risk_counts["STABLE"]),
                "forecast_covered": risk_forecast_count,
                "forecast_coverage_pct": risk_forecast_coverage,
            }
        ]
    )

# ---------------------------------------------------------------------
# VALIDATION TABLE
# ---------------------------------------------------------------------

checks = dict(core_checks)
checks["official_forecast_coverage_adequate_for_scored_sellers"] = (
    prediction_coverage_pass
)

passed = int(sum(bool(v) for v in checks.values()))
total_checks = len(checks)

validation_df = pd.DataFrame(
    [
        {
            "check": k,
            "status": "PASS" if v else "FAIL",
        }
        for k, v in checks.items()
    ]
)

# ---------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------

report = {
    "engine": "ADIS Segment Risk Detection Engine",
    "version": VERSION,
    "methodology": {
        "history_min_active_months": MIN_HISTORY_MONTHS,
        "risk_score_points_per_signal": 25,
        "risk_thresholds": {
            "HIGH_RISK": ">=75",
            "ELEVATED_RISK": ">=50",
            "WATCH": ">=25",
            "STABLE": "<25",
        },
        "historical_signals": [
            "value decline >=20%",
            "order decline >=20%",
            "latest month decline >=30% versus preceding 3-month average",
        ],
        "forecast_signal": (
            "official forecast >=15% below seller recent 3-month average"
        ),
        "peak_gap": ">=50% retained as context, not a scored deterioration signal",
        "historical_scoring_requires_forecast": False,
    },
    "inputs": {
        "segmentation_file": str(SEGMENT_FILE),
        "official_forecast_file": str(FORECAST_FILE),
        "historical_file": str(FEATURED_FILE),
        "prediction_report": str(PREDICTION_REPORT)
        if PREDICTION_REPORT.exists()
        else None,
    },
    "business_period": {
        "start": str(business_start),
        "end": str(business_end),
        "rows": int(len(business)),
    },
    "population": {
        "segmented_sellers": segmented_count,
        "history_eligible_sellers": len(history_eligible),
        "risk_scored_sellers": risk_scored_count,
        "risk_unscored_sellers": unscored_count,
        "official_forecast_sellers": forecast_count,
        "risk_forecast_overlap": risk_forecast_count,
        "segment_forecast_overlap": len(seg_forecast_overlap),
        "official_forecast_total": official_forecast_total,
    },
    "coverage": {
        "risk_seller_coverage_pct": safe_pct(
            risk_scored_count, segmented_count
        ),
        "official_forecast_coverage_all_segmented_pct": segment_forecast_coverage,
        "official_forecast_coverage_risk_scored_pct": risk_forecast_coverage,
        "governance_threshold_pct": MIN_PREDICTION_MATCH_FOR_ANALYZED * 100,
        "forecast_signal_coverage_pct": risk_forecast_coverage,
    },
    "risk_distribution": {
        "HIGH_RISK": int(risk_counts["HIGH_RISK"]),
        "ELEVATED_RISK": int(risk_counts["ELEVATED_RISK"]),
        "WATCH": int(risk_counts["WATCH"]),
        "STABLE": int(risk_counts["STABLE"]),
        "growth_signal_sellers": growth_signal_sellers,
        "mean_risk_score": mean_risk_score,
        "forecast_decline_signal_sellers": forecast_decline_count,
    },
    "forecast": {
        "value_column": forecast_value_col,
        "forecast_months": forecast_months,
        "seller_count": forecast_count,
        "total": official_forecast_total,
        "negative_predictions": int(
            (forecast[forecast_value_col] < 0).sum()
        ),
        "missing_predictions": int(
            forecast[forecast_value_col].isna().sum()
        ),
    },
    "validation": {
        "passed": passed,
        "total": total_checks,
        "all_core_checks_pass": core_pass,
        "prediction_coverage_gate_pass": prediction_coverage_pass,
        "checks": checks,
    },
    "verdict": verdict,
    "interpretation": (
        "Historical seller risk scoring is valid when core population and "
        "data-governance checks pass. Official V4.1 forecast coverage is "
        "reported separately and is not required to calculate historical risk. "
        "Because the official final forecast contains a narrower seller "
        "population than the historical risk population, missing forecast "
        "coverage is explicitly reported rather than hidden or used to "
        "artificially shrink the risk population."
    ),
}

# ---------------------------------------------------------------------
# WRITE OUTPUTS
# ---------------------------------------------------------------------

risk_df.to_csv(RISK_FILE, index=False)
profile.to_csv(PROFILE_FILE, index=False)
exclusions_df.to_csv(EXCLUSION_FILE, index=False)

summary_rows = [
    ("engine_version", VERSION),
    ("verdict", verdict),
    ("business_rows", len(business)),
    ("segmented_sellers", segmented_count),
    ("history_eligible_sellers", len(history_eligible)),
    ("risk_scored_sellers", risk_scored_count),
    ("risk_unscored_sellers", unscored_count),
    ("official_forecast_sellers", forecast_count),
    ("risk_forecast_overlap", risk_forecast_count),
    ("segment_forecast_overlap", len(seg_forecast_overlap)),
    ("risk_seller_coverage_pct", safe_pct(risk_scored_count, segmented_count)),
    ("official_forecast_coverage_all_segmented_pct", segment_forecast_coverage),
    ("official_forecast_coverage_risk_scored_pct", risk_forecast_coverage),
    ("governance_threshold_pct", MIN_PREDICTION_MATCH_FOR_ANALYZED * 100),
    ("official_forecast_total", official_forecast_total),
    ("high_risk", int(risk_counts["HIGH_RISK"])),
    ("elevated_risk", int(risk_counts["ELEVATED_RISK"])),
    ("watch", int(risk_counts["WATCH"])),
    ("stable", int(risk_counts["STABLE"])),
    ("growth_signal_sellers", growth_signal_sellers),
    ("forecast_decline_signal_sellers", forecast_decline_count),
    ("mean_risk_score", mean_risk_score),
    ("validation_passed", passed),
    ("validation_total", total_checks),
]

summary_df = pd.DataFrame(summary_rows, columns=["metric", "value"])
summary_df.to_csv(SUMMARY_FILE, index=False)

REPORT_FILE.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8",
)

# ---------------------------------------------------------------------
# CONSOLE
# ---------------------------------------------------------------------

print("\n" + "=" * 76)
print("POPULATION RECONCILIATION")
print("=" * 76)
print(f"Segmented population          : {segmented_count:,}")
print(f"Risk-scored population        : {risk_scored_count:,}")
print(f"Risk-unscored population      : {unscored_count:,}")
print(f"Official forecast population  : {forecast_count:,}")
print(f"Risk/forecast overlap         : {risk_forecast_count:,}")
print(f"Segment/forecast overlap      : {len(seg_forecast_overlap):,}")

print("\nCOVERAGE")
print("=" * 76)
print(f"Risk scoring coverage         : {safe_pct(risk_scored_count, segmented_count):.2f}%")
print(f"Forecast / all segmented      : {segment_forecast_coverage:.2f}%")
print(f"Forecast / risk-scored        : {risk_forecast_coverage:.2f}%")
print(f"Governance threshold          : {MIN_PREDICTION_MATCH_FOR_ANALYZED * 100:.2f}%")

print("\nRISK")
print("=" * 76)
print(f"HIGH_RISK                     : {risk_counts['HIGH_RISK']:,}")
print(f"ELEVATED_RISK                 : {risk_counts['ELEVATED_RISK']:,}")
print(f"WATCH                         : {risk_counts['WATCH']:,}")
print(f"STABLE                        : {risk_counts['STABLE']:,}")
print(f"Growth signal sellers         : {growth_signal_sellers:,}")
print(f"Mean risk score               : {mean_risk_score:.2f}")

print("\nOFFICIAL FORECAST")
print("=" * 76)
print(f"Forecast sellers              : {forecast_count:,}")
print(f"Forecast total                : {official_forecast_total:,.2f}")
print(f"Forecast month(s)             : {forecast_months or 'not explicitly stored'}")

print("\nVALIDATION")
print("=" * 76)
print(f"{passed}/{total_checks} checks PASS")
for check_name, status in validation_df.itertuples(index=False):
    print(f"{status:4s} {check_name}")

print("\nVERDICT")
print("=" * 76)
print(verdict)

if verdict == "ACCEPT_WITH_MONITORING":
    print(
        "Historical risk scoring is valid, but official forecast coverage "
        "is below the production governance threshold."
    )
elif verdict == "PRODUCTION_READY":
    print("Historical risk and official forecast coverage satisfy governance.")
else:
    print("Core validation failed. Review the failed checks before downstream use.")

print("\nOUTPUTS")
print("=" * 76)
print(REPORT_FILE)
print(SUMMARY_FILE)
print(RISK_FILE)
print(PROFILE_FILE)
print(EXCLUSION_FILE)
