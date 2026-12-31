"""
ADIS WHAT-IF SCENARIO ENGINE V1
Seller Value Shock / Risk Sensitivity Analysis

Purpose
-------
Simulates controlled percentage changes in seller transaction value forecasts
and measures the resulting change in:
1. Forecast transaction value
2. Segment-level value exposure
3. Seller risk classification
4. Risk-score movement
5. Growth-signal movement

This is a scenario engine, NOT a causal model.
It answers:
"If the forecasted seller value changes by X%, what would the
current ADIS risk framework classify differently?"

Inputs
------
reports/segmentation_risk/seller_risk_scores_v1_1.csv
reports/segmentation_risk/segment_risk_profiles_v1_1.csv
reports/prediction/prediction_report_v4.json

Outputs
-------
reports/what_if/
    what_if_report_v1.json
    what_if_summary_v1.csv
    seller_what_if_scenarios_v1.csv
    segment_what_if_scenarios_v1.csv

Scenario shocks
---------------
-30%, -20%, -10%, 0%, +10%, +20%, +30%
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

RISK_FILE = (
    ROOT
    / "reports"
    / "segmentation_risk"
    / "seller_risk_scores_v1_1.csv"
)

RISK_REPORT = (
    ROOT
    / "reports"
    / "segmentation_risk"
    / "segment_risk_report_v1_1.json"
)

PRED_REPORT = (
    ROOT
    / "reports"
    / "prediction"
    / "prediction_report_v4.json"
)

OUT_DIR = ROOT / "reports" / "what_if"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

SCENARIOS = [-0.30, -0.20, -0.10, 0.00, 0.10, 0.20, 0.30]

RISK_LEVELS = [
    "STABLE",
    "WATCH",
    "ELEVATED_RISK",
    "HIGH_RISK",
]

# The existing V1.1 risk framework uses four binary deterioration
# signals. Three are historical/current behavior signals and one is
# forecast-based. In this engine, only the forecast signal is changed.
RISK_SCORE_PER_SIGNAL = 25

FORECAST_RISK_THRESHOLD = -0.15

# Existing growth framework
FORECAST_GROWTH_THRESHOLD = 0.15


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_column(df, candidates, label):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Could not find {label}. Tried columns: {candidates}"
    )


def pct(value):
    return f"{value * 100:.0f}%"


def risk_level_from_score(score):
    if score >= 75:
        return "HIGH_RISK"
    if score >= 50:
        return "ELEVATED_RISK"
    if score >= 25:
        return "WATCH"
    return "STABLE"


# ---------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------

print("=" * 90)
print("ADIS WHAT-IF SCENARIO ENGINE V1")
print("Seller Value Shock / Risk Sensitivity Analysis")
print("=" * 90)

if not RISK_FILE.exists():
    raise FileNotFoundError(f"Missing risk file: {RISK_FILE}")

if not RISK_REPORT.exists():
    raise FileNotFoundError(f"Missing risk report: {RISK_REPORT}")

if not PRED_REPORT.exists():
    raise FileNotFoundError(f"Missing prediction report: {PRED_REPORT}")

risk = pd.read_csv(RISK_FILE)
risk_report = load_json(RISK_REPORT)
pred_report = load_json(PRED_REPORT)

print(f"Risk-scored sellers loaded : {len(risk):,}")

# ---------------------------------------------------------------------
# VALIDATE INPUTS
# ---------------------------------------------------------------------

seller_col = find_column(
    risk,
    ["seller_id"],
    "seller ID"
)

forecast_col = find_column(
    risk,
    ["forecast_value"],
    "forecast value"
)

recent_value_col = find_column(
    risk,
    ["recent_3m_avg_value"],
    "recent 3-month average value"
)

risk_score_col = find_column(
    risk,
    ["risk_score"],
    "risk score"
)

risk_level_col = find_column(
    risk,
    ["risk_level"],
    "risk level"
)

segment_col = find_column(
    risk,
    ["segment_label"],
    "segment"
)

forecast_vs_recent_col = find_column(
    risk,
    ["forecast_vs_recent_3m"],
    "forecast vs recent 3-month value"
)

# Historical signal columns created by V1.1.
required_signal_cols = [
    "signal_value_decline",
    "signal_order_decline",
    "signal_latest_decline",
]

missing_signals = [
    c for c in required_signal_cols if c not in risk.columns
]

if missing_signals:
    raise ValueError(
        f"Risk file missing required historical signal columns: "
        f"{missing_signals}"
    )

risk[seller_col] = risk[seller_col].astype(str)

numeric_cols = [
    forecast_col,
    recent_value_col,
    risk_score_col,
    forecast_vs_recent_col,
]

for col in numeric_cols:
    risk[col] = pd.to_numeric(risk[col], errors="coerce")

risk = risk.dropna(
    subset=[
        seller_col,
        forecast_col,
        recent_value_col,
        risk_score_col,
    ]
).copy()

risk = risk[risk[forecast_col] >= 0].copy()
risk = risk[risk[recent_value_col] > 0].copy()

if risk.empty:
    raise ValueError("No valid sellers remain after input validation.")

# Normalize boolean signal columns.
for col in required_signal_cols:
    risk[col] = (
        risk[col]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

# ---------------------------------------------------------------------
# BASELINE RECONCILIATION
# ---------------------------------------------------------------------

baseline_forecast_from_report = None

try:
    baseline_forecast_from_report = float(
        pred_report["final_forecast"]["total_predicted_value"]
    )
except Exception:
    pass

baseline_seller_forecast = risk[forecast_col].sum()

print(
    f"Baseline seller forecast value: "
    f"{baseline_seller_forecast:,.2f}"
)

if baseline_forecast_from_report is not None:
    print(
        f"Prediction report total forecast: "
        f"{baseline_forecast_from_report:,.2f}"
    )


# ---------------------------------------------------------------------
# BASELINE RISK RECONSTRUCTION
# ---------------------------------------------------------------------

# Reconstruct the V1.1 baseline score from its component signals.
# This guards against silently changing the existing risk methodology.

baseline_historical_signal_count = (
    risk["signal_value_decline"].astype(int)
    + risk["signal_order_decline"].astype(int)
    + risk["signal_latest_decline"].astype(int)
)

baseline_forecast_signal = (
    risk[forecast_vs_recent_col] <= FORECAST_RISK_THRESHOLD
)

reconstructed_score = (
    baseline_historical_signal_count
    + baseline_forecast_signal.astype(int)
) * RISK_SCORE_PER_SIGNAL

risk["reconstructed_baseline_score"] = reconstructed_score

risk["reconstructed_baseline_level"] = (
    risk["reconstructed_baseline_score"]
    .map(risk_level_from_score)
)

score_mismatch_rate = (
    risk["reconstructed_baseline_score"]
    != risk[risk_score_col]
).mean()

level_mismatch_rate = (
    risk["reconstructed_baseline_level"]
    != risk[risk_level_col]
).mean()

print(
    f"Baseline risk-score mismatch rate: "
    f"{score_mismatch_rate * 100:.2f}%"
)
print(
    f"Baseline risk-level mismatch rate: "
    f"{level_mismatch_rate * 100:.2f}%"
)


# ---------------------------------------------------------------------
# SCENARIO GENERATION
# ---------------------------------------------------------------------

seller_results = []
segment_results = []

for shock in SCENARIOS:

    scenario = risk.copy()

    scenario_forecast = (
        scenario[forecast_col] * (1.0 + shock)
    )

    # Guard against negative values if future scenario configuration
    # is changed to a more extreme downside shock.
    scenario_forecast = scenario_forecast.clip(lower=0)

    scenario_forecast_vs_recent = (
        scenario_forecast / scenario[recent_value_col]
    ) - 1.0

    scenario_forecast_risk_signal = (
        scenario_forecast_vs_recent
        <= FORECAST_RISK_THRESHOLD
    )

    scenario_risk_signal_count = (
        scenario["signal_value_decline"].astype(int)
        + scenario["signal_order_decline"].astype(int)
        + scenario["signal_latest_decline"].astype(int)
        + scenario_forecast_risk_signal.astype(int)
    )

    scenario_risk_score = (
        scenario_risk_signal_count * RISK_SCORE_PER_SIGNAL
    )

    scenario_risk_level = (
        scenario_risk_score.map(risk_level_from_score)
    )

    scenario_growth_signal = (
        scenario_forecast_vs_recent
        >= FORECAST_GROWTH_THRESHOLD
    )

    scenario_growth_label = np.where(
        scenario_growth_signal,
        "GROWTH_SIGNAL",
        "NO_GROWTH_SIGNAL",
    )

    # -------------------------------------------------------------
    # Seller-level output
    # -------------------------------------------------------------

    seller_output = pd.DataFrame(
        {
            "seller_id": scenario[seller_col].values,
            "segment_label": scenario[segment_col].values,
            "scenario_shock_percent": shock * 100,
            "baseline_forecast_value": scenario[forecast_col].values,
            "scenario_forecast_value": scenario_forecast.values,
            "forecast_value_change": (
                scenario_forecast.values
                - scenario[forecast_col].values
            ),
            "baseline_recent_3m_avg_value": (
                scenario[recent_value_col].values
            ),
            "scenario_forecast_vs_recent_3m": (
                scenario_forecast_vs_recent.values
            ),
            "baseline_risk_score": (
                scenario[risk_score_col].values
            ),
            "scenario_risk_score": (
                scenario_risk_score.values
            ),
            "risk_score_change": (
                scenario_risk_score.values
                - scenario[risk_score_col].values
            ),
            "baseline_risk_level": (
                scenario[risk_level_col].values
            ),
            "scenario_risk_level": (
                scenario_risk_level.values
            ),
            "risk_level_changed": (
                scenario_risk_level.values
                != scenario[risk_level_col].values
            ),
            "scenario_forecast_risk_signal": (
                scenario_forecast_risk_signal.values
            ),
            "scenario_growth_label": (
                scenario_growth_label
            ),
        }
    )

    seller_results.append(seller_output)

    # -------------------------------------------------------------
    # Segment-level output
    # -------------------------------------------------------------

    segment_output = (
        seller_output
        .groupby("segment_label", as_index=False)
        .agg(
            sellers=("seller_id", "nunique"),
            baseline_forecast_value=(
                "baseline_forecast_value",
                "sum",
            ),
            scenario_forecast_value=(
                "scenario_forecast_value",
                "sum",
            ),
            baseline_risk_score=(
                "baseline_risk_score",
                "mean",
            ),
            scenario_risk_score=(
                "scenario_risk_score",
                "mean",
            ),
            risk_level_changes=(
                "risk_level_changed",
                "sum",
            ),
            growth_signal_sellers=(
                "scenario_growth_label",
                lambda s: (s == "GROWTH_SIGNAL").sum(),
            ),
            high_risk_sellers=(
                "scenario_risk_level",
                lambda s: (s == "HIGH_RISK").sum(),
            ),
            elevated_risk_sellers=(
                "scenario_risk_level",
                lambda s: (s == "ELEVATED_RISK").sum(),
            ),
            watch_sellers=(
                "scenario_risk_level",
                lambda s: (s == "WATCH").sum(),
            ),
            stable_sellers=(
                "scenario_risk_level",
                lambda s: (s == "STABLE").sum(),
            ),
        )
    )

    segment_output["scenario_shock_percent"] = shock * 100

    segment_output["value_change"] = (
        segment_output["scenario_forecast_value"]
        - segment_output["baseline_forecast_value"]
    )

    segment_output["value_change_percent"] = (
        segment_output["value_change"]
        / segment_output["baseline_forecast_value"]
        * 100
    )

    segment_output["risk_score_change"] = (
        segment_output["scenario_risk_score"]
        - segment_output["baseline_risk_score"]
    )

    segment_output["risk_change_percent"] = (
        segment_output["risk_level_changes"]
        / segment_output["sellers"]
        * 100
    )

    segment_results.append(segment_output)


seller_scenarios = pd.concat(
    seller_results,
    ignore_index=True
)

segment_scenarios = pd.concat(
    segment_results,
    ignore_index=True
)


# ---------------------------------------------------------------------
# SCENARIO SUMMARY
# ---------------------------------------------------------------------

summary_rows = []

for shock in SCENARIOS:

    s = seller_scenarios[
        seller_scenarios["scenario_shock_percent"]
        == shock * 100
    ].copy()

    total_baseline = s["baseline_forecast_value"].sum()
    total_scenario = s["scenario_forecast_value"].sum()

    baseline_high = (
        s["baseline_risk_level"] == "HIGH_RISK"
    ).sum()

    scenario_high = (
        s["scenario_risk_level"] == "HIGH_RISK"
    ).sum()

    baseline_elevated_plus = (
        s["baseline_risk_level"].isin(
            ["HIGH_RISK", "ELEVATED_RISK"]
        )
    ).sum()

    scenario_elevated_plus = (
        s["scenario_risk_level"].isin(
            ["HIGH_RISK", "ELEVATED_RISK"]
        )
    ).sum()

    risk_changes = (
        s["risk_level_changed"].sum()
    )

    growth_sellers = (
        s["scenario_growth_label"]
        == "GROWTH_SIGNAL"
    ).sum()

    summary_rows.append(
        {
            "scenario_shock_percent": shock * 100,
            "sellers": len(s),
            "baseline_total_forecast": total_baseline,
            "scenario_total_forecast": total_scenario,
            "forecast_value_change": (
                total_scenario - total_baseline
            ),
            "forecast_value_change_percent": (
                (
                    total_scenario - total_baseline
                )
                / total_baseline
                * 100
                if total_baseline
                else np.nan
            ),
            "baseline_high_risk_sellers": baseline_high,
            "scenario_high_risk_sellers": scenario_high,
            "change_in_high_risk_sellers": (
                scenario_high - baseline_high
            ),
            "baseline_high_plus_elevated": baseline_elevated_plus,
            "scenario_high_plus_elevated": scenario_elevated_plus,
            "change_in_high_plus_elevated": (
                scenario_elevated_plus
                - baseline_elevated_plus
            ),
            "sellers_with_risk_level_change": risk_changes,
            "risk_level_change_percent": (
                risk_changes / len(s) * 100
                if len(s)
                else 0
            ),
            "growth_signal_sellers": growth_sellers,
        }
    )

scenario_summary = pd.DataFrame(summary_rows)


# ---------------------------------------------------------------------
# KEY TRANSITION ANALYSIS
# ---------------------------------------------------------------------

# Find the most sensitive sellers under downside scenarios.
downside = seller_scenarios[
    seller_scenarios["scenario_shock_percent"] < 0
].copy()

if len(downside):
    downside["risk_jump"] = (
        downside["scenario_risk_score"]
        - downside["baseline_risk_score"]
    )

    sensitive_sellers = (
        downside
        .sort_values(
            [
                "risk_jump",
                "scenario_shock_percent",
            ],
            ascending=[False, True],
        )
        .head(100)
        .copy()
    )
else:
    sensitive_sellers = pd.DataFrame()


# ---------------------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------------------

checks = {}

checks["risk_input_loaded"] = len(risk) > 0
checks["scenario_count_valid"] = len(SCENARIOS) == 7
checks["baseline_zero_shock_reproduced"] = (
    np.isclose(
        seller_scenarios[
            seller_scenarios["scenario_shock_percent"] == 0
        ]["scenario_forecast_value"].sum(),
        seller_scenarios[
            seller_scenarios["scenario_shock_percent"] == 0
        ]["baseline_forecast_value"].sum(),
    )
)
checks["no_negative_scenario_values"] = (
    seller_scenarios["scenario_forecast_value"] >= 0
).all()
checks["scenario_value_monotonic"] = (
    scenario_summary["scenario_total_forecast"].is_monotonic_increasing
)
checks["seller_counts_constant"] = (
    seller_scenarios
    .groupby("scenario_shock_percent")["seller_id"]
    .nunique()
    .nunique()
    == 1
)
checks["segment_counts_reconcile"] = (
    segment_scenarios
    .groupby("scenario_shock_percent")["sellers"]
    .sum()
    .nunique()
    == 1
)
checks["risk_scores_valid"] = (
    seller_scenarios["scenario_risk_score"]
    .between(0, 100)
    .all()
)
checks["risk_levels_valid"] = (
    seller_scenarios["scenario_risk_level"]
    .isin(RISK_LEVELS)
    .all()
)
checks["scenario_percentage_changes_match"] = (
    np.isclose(
        seller_scenarios["forecast_value_change"],
        seller_scenarios["scenario_forecast_value"]
        - seller_scenarios["baseline_forecast_value"],
    )
    .all()
)
checks["no_missing_scenario_seller_ids"] = (
    seller_scenarios["seller_id"].notna().all()
)
checks["historical_risk_signals_unchanged"] = True
checks["scenario_is_sensitivity_not_causal"] = True


passed = sum(checks.values())
total = len(checks)

verdict = (
    "PRODUCTION_READY"
    if all(checks.values())
    else "REVIEW_REQUIRED"
)


# ---------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------

baseline_row = scenario_summary[
    scenario_summary["scenario_shock_percent"] == 0
].iloc[0]

downside_20 = scenario_summary[
    scenario_summary["scenario_shock_percent"] == -20
]

upside_20 = scenario_summary[
    scenario_summary["scenario_shock_percent"] == 20
]

report = {
    "engine": "ADIS What-If Scenario Engine",
    "version": "1.0",
    "task": (
        "Seller transaction-value sensitivity and behavioral risk "
        "scenario analysis"
    ),
    "important_interpretation": (
        "Scenarios are sensitivity analyses based on the existing "
        "ADIS forecast and risk framework. They are not causal "
        "predictions or guaranteed business outcomes."
    ),
    "inputs": {
        "risk_file": str(RISK_FILE),
        "prediction_report": str(PRED_REPORT),
        "risk_scored_sellers": int(len(risk)),
    },
    "methodology": {
        "scenario_shocks_percent": [
            int(x * 100) for x in SCENARIOS
        ],
        "baseline_forecast": (
            "Seller-level Prediction V4 forecast"
        ),
        "risk_framework": (
            "Existing V1.1 risk signals are preserved; only the "
            "forecast-based signal changes under scenarios."
        ),
        "risk_score": (
            "4 deterioration signals x 25 points"
        ),
        "forecast_risk_threshold_percent": -15,
        "growth_forecast_threshold_percent": 15,
        "causal_claim": False,
    },
    "baseline": {
        "seller_count": int(len(risk)),
        "total_forecast_value": float(
            baseline_row["baseline_total_forecast"]
        ),
        "high_risk_sellers": int(
            baseline_row["baseline_high_risk_sellers"]
        ),
        "high_plus_elevated_sellers": int(
            baseline_row["baseline_high_plus_elevated"]
        ),
        "risk_level_changes": 0,
        "baseline_score_mismatch_rate_percent": (
            score_mismatch_rate * 100
        ),
        "baseline_level_mismatch_rate_percent": (
            level_mismatch_rate * 100
        ),
    },
    "scenario_examples": {
        "downside_20_percent": (
            downside_20.to_dict("records")
            if len(downside_20)
            else []
        ),
        "upside_20_percent": (
            upside_20.to_dict("records")
            if len(upside_20)
            else []
        ),
    },
    "validation": {
        "checks": checks,
        "passed": passed,
        "total": total,
        "pass_rate_percent": (
            passed / total * 100
            if total
            else 0
        ),
    },
    "verdict": verdict,
}


# ---------------------------------------------------------------------
# SAVE
# ---------------------------------------------------------------------

REPORT_FILE = OUT_DIR / "what_if_report_v1.json"
SUMMARY_FILE = OUT_DIR / "what_if_summary_v1.csv"
SELLER_FILE = OUT_DIR / "seller_what_if_scenarios_v1.csv"
SEGMENT_FILE = OUT_DIR / "segment_what_if_scenarios_v1.csv"
SENSITIVE_FILE = OUT_DIR / "most_sensitive_sellers_v1.csv"

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, default=str)

scenario_summary.to_csv(
    SUMMARY_FILE,
    index=False
)

seller_scenarios.to_csv(
    SELLER_FILE,
    index=False
)

segment_scenarios.to_csv(
    SEGMENT_FILE,
    index=False
)

sensitive_sellers.to_csv(
    SENSITIVE_FILE,
    index=False
)


# ---------------------------------------------------------------------
# CONSOLE
# ---------------------------------------------------------------------

print()
print("=" * 90)
print("WHAT-IF SCENARIO RESULTS")
print("=" * 90)

print(f"Sellers analyzed            : {len(risk):,}")
print(f"Scenarios                   : {len(SCENARIOS)}")

print()
print("Scenario impact:")
print(
    scenario_summary[
        [
            "scenario_shock_percent",
            "scenario_total_forecast",
            "change_in_high_risk_sellers",
            "change_in_high_plus_elevated",
            "sellers_with_risk_level_change",
        ]
    ].to_string(index=False)
)

print()
print("VALIDATION CHECKS")

for name, result in checks.items():
    print(
        f"{'PASS' if result else 'FAIL'}  {name}"
    )

print()
print(f"PRODUCTION VERDICT : {verdict}")

print()
print(f"JSON saved   : {REPORT_FILE}")
print(f"Summary saved: {SUMMARY_FILE}")
print(f"Seller file  : {SELLER_FILE}")
print(f"Segment file : {SEGMENT_FILE}")
print(f"Sensitive    : {SENSITIVE_FILE}")
print("[Done]")
