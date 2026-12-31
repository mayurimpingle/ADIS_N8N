"""
ADIS — What-If Scenario Engine V1.3
V1.3 Risk-Aligned / Official-Forecast-Aligned / Population-Reconciled

Purpose
-------
Runs scenario analysis against the OFFICIAL V4.1 final forecast while
using the FROZEN Segment Risk V1.3 population.

Inputs
------
1. reports/segmentation_risk/seller_risk_scores_v1_3.csv
2. reports/prediction/seller_final_forecast_v4.csv
3. reports/segmentation/seller_segments_v2.csv

Frozen upstream facts
---------------------
- Segment Risk V1.3 risk population = 2,000 sellers
- Official V4.1 forecast population = 719 sellers
- Risk/forecast overlap = 697 sellers
- 22 official forecast sellers have no V1.3 risk score
- Official forecast total = 263,937.33

Scenario design
---------------
Forecast changes:
    -30%, -20%, -10%, 0%, +10%, +20%, +30%

Risk scoring is NOT recalculated from scratch using arbitrary thresholds.
Instead, the frozen V1.3 historical risk state is preserved and scenario
impact is calculated from the documented V1.3 deterioration logic.

For each seller/scenario:
    scenario_forecast = official_forecast * (1 + scenario_pct)

Scenario risk signals:
    1. historical value decline >= 20%
    2. historical order decline >= 20%
    3. latest month decline >= 30% vs preceding 3-month average
    4. scenario forecast >= 15% below recent 3-month average

Because V1.3's historical risk scores already contain the first three
historical signals, this engine uses the V1.3 score as the frozen baseline
and recalculates ONLY the forecast-dependent signal under each scenario.

Risk score:
    25 points per active deterioration signal, capped at 100.

However, historical V1.3 score already contains:
    historical_signal_count = risk_score / 25

Scenario score:
    historical score + forecast scenario signal (0 or 25), capped at 100.

Risk levels:
    >=75 HIGH_RISK
    >=50 ELEVATED_RISK
    >=25 WATCH
    else STABLE

Growth:
    scenario forecast >= 15% above recent 3-month average
    and/or historical growth signal from V1.3.

Governance
----------
The official forecast population must reconcile exactly.

For scenario calculations:
    eligible = official forecast sellers ∩ V1.3 risk sellers
    excluded = official forecast sellers - V1.3 risk sellers

The 22 excluded sellers are NOT deleted from the official forecast.
Their forecast values remain in the reconciliation totals.

Production verdict:
    PRODUCTION_READY only if all population/reconciliation checks pass.
    Otherwise REVIEW_REQUIRED.

This version intentionally does NOT alter the frozen V1.3 risk population.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RISK_FILE = ROOT / "reports" / "segmentation_risk" / "seller_risk_scores_v1_3.csv"
RISK_REPORT = ROOT / "reports" / "segmentation_risk" / "segment_risk_report_v1_3.json"
FREEZE_REPORT = ROOT / "reports" / "segmentation_risk" / "segment_risk_freeze_v1_3.json"

FORECAST_FILE = ROOT / "reports" / "prediction" / "seller_final_forecast_v4.csv"
SEGMENT_FILE = ROOT / "reports" / "segmentation" / "seller_segments_v2.csv"

OUT_DIR = ROOT / "reports" / "what_if"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_REPORT = OUT_DIR / "what_if_report_v1_3.json"
OUT_SUMMARY = OUT_DIR / "what_if_summary_v1_3.csv"
OUT_SELLER = OUT_DIR / "seller_what_if_scenarios_v1_3.csv"
OUT_SEGMENT = OUT_DIR / "segment_what_if_scenarios_v1_3.csv"
OUT_EXCLUSION = OUT_DIR / "what_if_exclusions_v1_3.csv"
OUT_SENSITIVE = OUT_DIR / "most_sensitive_sellers_v1_3.csv"

SCENARIOS = [-30, -20, -10, 0, 10, 20, 30]

EXPECTED_RISK_SELLERS = 2000
EXPECTED_FORECAST_SELLERS = 719
EXPECTED_OVERLAP = 697
EXPECTED_EXCLUDED = 22
EXPECTED_FORECAST_TOTAL = 263937.33


def fail(msg):
    raise RuntimeError(msg)


def load_csv(path, name):
    if not path.exists():
        fail(f"Missing {name}: {path}")
    return pd.read_csv(path)


def load_json(path, name):
    if not path.exists():
        fail(f"Missing {name}: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Could not read {name}: {exc}")


def clean_ids(df):
    df = df.copy()
    if "seller_id" not in df.columns:
        fail("Missing seller_id")
    df["seller_id"] = df["seller_id"].astype(str).str.strip()
    return df


def first_existing(df, candidates, label):
    for c in candidates:
        if c in df.columns:
            return c
    fail(f"Could not identify {label}. Available columns: {list(df.columns)}")


print("\nADIS WHAT-IF SCENARIO ENGINE V1.3")
print("V1.3 Risk-Aligned / Official-Forecast-Aligned / Population-Reconciled")
print("=" * 82)


# ---------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------

risk = clean_ids(load_csv(RISK_FILE, "V1.3 seller risk scores"))
forecast = clean_ids(load_csv(FORECAST_FILE, "official V4.1 final forecast"))
segments = clean_ids(load_csv(SEGMENT_FILE, "seller segmentation"))

risk_report = load_json(RISK_REPORT, "V1.3 risk report")
freeze_report = load_json(FREEZE_REPORT, "V1.3 freeze report")


# ---------------------------------------------------------------------
# UPSTREAM FREEZE VALIDATION
# ---------------------------------------------------------------------

if freeze_report.get("freeze_status") != "FROZEN_ACCEPT_WITH_MONITORING":
    fail(
        "V1.3 is not frozen with FROZEN_ACCEPT_WITH_MONITORING. "
        "Do not run downstream What-If."
    )

if len(set(risk["seller_id"])) != EXPECTED_RISK_SELLERS:
    fail("V1.3 risk population is not the frozen 2,000 sellers.")

if risk["seller_id"].duplicated().any():
    fail("Duplicate seller_id values detected in V1.3 risk scores.")

if forecast["seller_id"].duplicated().any():
    fail("Duplicate seller_id values detected in official forecast.")

if segments["seller_id"].duplicated().any():
    fail("Duplicate seller_id values detected in segmentation.")


risk_set = set(risk["seller_id"])
forecast_set = set(forecast["seller_id"])
segment_set = set(segments["seller_id"])


# ---------------------------------------------------------------------
# FORECAST VALUE COLUMN
# ---------------------------------------------------------------------

forecast_value_col = first_existing(
    forecast,
    [
        "predicted_value",
        "forecast_value",
        "prediction",
        "predicted_transaction_value",
    ],
    "official forecast value",
)

forecast["official_forecast_value"] = pd.to_numeric(
    forecast[forecast_value_col],
    errors="coerce",
)

if forecast["official_forecast_value"].isna().any():
    fail("Official forecast contains invalid forecast values.")


# ---------------------------------------------------------------------
# RISK COLUMNS
# ---------------------------------------------------------------------

risk_score_col = first_existing(
    risk,
    ["risk_score", "risk_score_v1_3"],
    "risk score",
)

risk_level_col = first_existing(
    risk,
    ["risk_level", "risk_level_v1_3"],
    "risk level",
)

risk["risk_score"] = pd.to_numeric(
    risk[risk_score_col],
    errors="coerce",
)

if risk["risk_score"].isna().any():
    fail("Risk score contains invalid values.")

risk["historical_signal_count"] = (
    (risk["risk_score"] / 25).round().astype(int).clip(0, 4)
)

# Preserve the frozen V1.3 risk state.
risk["historical_risk_level"] = risk[risk_level_col].astype(str)


# ---------------------------------------------------------------------
# RECENT 3-MONTH BASELINE
# ---------------------------------------------------------------------
# V1.3 risk output already contains the documented recent 3-month
# value average as `recent_3m_value_avg`. Use that exact upstream field
# rather than reconstructing a different historical window downstream.

recent_avg_col = first_existing(
    risk,
    [
        "recent_3m_value_avg",
        "recent_3m_avg_value",
        "recent_3_month_avg_value",
        "recent_3m_value",
        "recent_3m_avg",
        "recent_3_month_average",
    ],
    "recent 3-month average value",
)

risk["recent_3m_avg_value"] = pd.to_numeric(
    risk[recent_avg_col],
    errors="coerce",
)

if risk["recent_3m_avg_value"].isna().any():
    # Sellers without a valid recent average cannot have the forecast
    # deterioration signal recalculated. They retain historical state.
    risk["recent_avg_available"] = False
else:
    risk["recent_avg_available"] = True


# ---------------------------------------------------------------------
# MERGE OFFICIAL FORECAST WITH FROZEN RISK
# ---------------------------------------------------------------------

eligible = forecast.merge(
    risk[
        [
            "seller_id",
            "risk_score",
            "historical_signal_count",
            "historical_risk_level",
            "recent_3m_avg_value",
            "recent_avg_available",
        ]
    ],
    on="seller_id",
    how="inner",
    validate="one_to_one",
)

excluded = forecast[
    ~forecast["seller_id"].isin(risk_set)
].copy()

eligible["scenario_base_forecast"] = eligible["official_forecast_value"]

# Segmentation metadata
segment_cols = [
    c for c in [
        "seller_id",
        "segment",
        "segment_name",
        "segment_label",
    ]
    if c in segments.columns
]

if len(segment_cols) > 1:
    eligible = eligible.merge(
        segments[segment_cols],
        on="seller_id",
        how="left",
        validate="one_to_one",
    )


# ---------------------------------------------------------------------
# POPULATION RECONCILIATION
# ---------------------------------------------------------------------

official_total = float(forecast["official_forecast_value"].sum())
eligible_total = float(eligible["official_forecast_value"].sum())
excluded_total = float(excluded["official_forecast_value"].sum())

checks = {}

checks["risk_population_2000"] = len(risk_set) == EXPECTED_RISK_SELLERS
checks["official_forecast_population_719"] = (
    len(forecast_set) == EXPECTED_FORECAST_SELLERS
)
checks["segmentation_population_3095"] = len(segment_set) == 3095
checks["risk_forecast_overlap_697"] = (
    len(eligible) == EXPECTED_OVERLAP
)
checks["excluded_forecast_sellers_22"] = (
    len(excluded) == EXPECTED_EXCLUDED
)
checks["forecast_total_matches_v4"] = np.isclose(
    official_total,
    EXPECTED_FORECAST_TOTAL,
    atol=0.01,
)
checks["eligible_plus_excluded_reconciles"] = np.isclose(
    eligible_total + excluded_total,
    official_total,
    atol=0.01,
)
checks["eligible_plus_excluded_seller_count"] = (
    len(eligible) + len(excluded) == len(forecast)
)
checks["eligible_sellers_have_risk_scores"] = (
    eligible["risk_score"].notna().all()
)
checks["excluded_sellers_have_no_risk_score"] = (
    not set(excluded["seller_id"]).intersection(risk_set)
)


# ---------------------------------------------------------------------
# SCENARIO ENGINE
# ---------------------------------------------------------------------

scenario_rows = []

for pct in SCENARIOS:
    multiplier = 1 + pct / 100.0

    tmp = eligible.copy()

    tmp["scenario_pct"] = pct
    tmp["scenario_forecast_value"] = (
        tmp["official_forecast_value"] * multiplier
    )

    # Forecast deterioration signal:
    # forecast is >=15% below recent 3-month average.
    tmp["forecast_deterioration_signal"] = False

    valid_avg = (
        tmp["recent_avg_available"]
        & tmp["recent_3m_avg_value"].notna()
        & (tmp["recent_3m_avg_value"] > 0)
    )

    tmp.loc[valid_avg, "forecast_deterioration_signal"] = (
        tmp.loc[valid_avg, "scenario_forecast_value"]
        <= tmp.loc[valid_avg, "recent_3m_avg_value"] * 0.85
    )

    # Growth signal: scenario forecast >=15% above recent average.
    tmp["scenario_growth_signal"] = False
    tmp.loc[valid_avg, "scenario_growth_signal"] = (
        tmp.loc[valid_avg, "scenario_forecast_value"]
        >= tmp.loc[valid_avg, "recent_3m_avg_value"] * 1.15
    )

    tmp["scenario_signal_count"] = (
        tmp["historical_signal_count"]
        + tmp["forecast_deterioration_signal"].astype(int)
    ).clip(0, 4)

    tmp["scenario_risk_score"] = (
        tmp["scenario_signal_count"] * 25
    ).clip(0, 100)

    def risk_level(score):
        if score >= 75:
            return "HIGH_RISK"
        if score >= 50:
            return "ELEVATED_RISK"
        if score >= 25:
            return "WATCH"
        return "STABLE"

    tmp["scenario_risk_level"] = tmp["scenario_risk_score"].map(risk_level)

    tmp["historical_growth_signal"] = (
        tmp["historical_signal_count"] == 0
    )

    tmp["scenario_growth_signal_final"] = (
        tmp["scenario_growth_signal"]
        | tmp["historical_growth_signal"]
    )

    scenario_rows.append(
        tmp[
            [
                "seller_id",
                "scenario_pct",
                "official_forecast_value",
                "scenario_forecast_value",
                "risk_score",
                "historical_risk_level",
                "historical_signal_count",
                "forecast_deterioration_signal",
                "scenario_signal_count",
                "scenario_risk_score",
                "scenario_risk_level",
                "scenario_growth_signal_final",
            ]
            + [
                c for c in [
                    "segment",
                    "segment_name",
                    "segment_label",
                ]
                if c in tmp.columns
            ]
        ]
    )


seller_scenarios = pd.concat(
    scenario_rows,
    ignore_index=True,
)


# ---------------------------------------------------------------------
# SCENARIO SUMMARY
# ---------------------------------------------------------------------

summary_rows = []

base_levels = (
    seller_scenarios[seller_scenarios["scenario_pct"] == 0]
    .set_index("seller_id")["scenario_risk_level"]
)

for pct in SCENARIOS:
    s = seller_scenarios[
        seller_scenarios["scenario_pct"] == pct
    ].copy()

    level_counts = s["scenario_risk_level"].value_counts()

    high = int(level_counts.get("HIGH_RISK", 0))
    elevated = int(level_counts.get("ELEVATED_RISK", 0))
    watch = int(level_counts.get("WATCH", 0))
    stable = int(level_counts.get("STABLE", 0))

    level_change = (
        s.set_index("seller_id")["scenario_risk_level"]
        != base_levels
    ).sum()

    high_base = int((base_levels == "HIGH_RISK").sum())
    elevated_base = int(
        (
            (base_levels == "HIGH_RISK")
            | (base_levels == "ELEVATED_RISK")
        ).sum()
    )

    high_change = high - high_base
    high_elevated_change = (high + elevated) - elevated_base

    growth_count = int(
        s["scenario_growth_signal_final"].sum()
    )

    scenario_total = float(
        s["scenario_forecast_value"].sum()
    )

    summary_rows.append(
        {
            "scenario_pct": pct,
            "eligible_sellers": len(s),
            "scenario_forecast_total": scenario_total,
            "HIGH_RISK": high,
            "ELEVATED_RISK": elevated,
            "WATCH": watch,
            "STABLE": stable,
            "high_risk_change_vs_0": high_change,
            "high_plus_elevated_change_vs_0": high_elevated_change,
            "risk_level_changes_vs_0": int(level_change),
            "growth_signal_sellers": growth_count,
            "excluded_forecast_sellers": len(excluded),
            "excluded_forecast_value": excluded_total,
            "full_official_forecast_total": official_total,
            "full_reconciled_scenario_total": (
                scenario_total
                + excluded_total * (1 + pct / 100.0)
            ),
        }
    )

scenario_summary = pd.DataFrame(summary_rows)


# ---------------------------------------------------------------------
# FULL FORECAST RECONCILIATION
# ---------------------------------------------------------------------

checks["scenario_0_equals_eligible_total"] = np.isclose(
    float(
        scenario_summary.loc[
            scenario_summary["scenario_pct"] == 0,
            "scenario_forecast_total",
        ].iloc[0]
    ),
    eligible_total,
    atol=0.01,
)

for pct in SCENARIOS:
    row = scenario_summary[
        scenario_summary["scenario_pct"] == pct
    ].iloc[0]

    expected_full = official_total * (1 + pct / 100.0)

    checks[f"scenario_{pct}_full_reconciles"] = np.isclose(
        float(row["full_reconciled_scenario_total"]),
        expected_full,
        atol=0.01,
    )


# ---------------------------------------------------------------------
# MOST SENSITIVE SELLERS
# ---------------------------------------------------------------------

wide = seller_scenarios.pivot(
    index="seller_id",
    columns="scenario_pct",
    values="scenario_risk_score",
)

wide["max_risk_score"] = wide.max(axis=1)
wide["min_risk_score"] = wide.min(axis=1)
wide["risk_score_range"] = (
    wide["max_risk_score"] - wide["min_risk_score"]
)

wide["risk_sensitivity"] = wide["risk_score_range"]

sensitive = (
    wide.sort_values(
        ["risk_sensitivity", "max_risk_score"],
        ascending=[False, False],
    )
    .reset_index()
)

sensitive.to_csv(OUT_SENSITIVE, index=False)


# ---------------------------------------------------------------------
# SEGMENT SCENARIOS
# ---------------------------------------------------------------------

segment_col = next(
    (
        c for c in [
            "segment_name",
            "segment_label",
            "segment",
        ]
        if c in seller_scenarios.columns
    ),
    None,
)

if segment_col:
    segment_summary = (
        seller_scenarios
        .groupby(
            ["scenario_pct", segment_col],
            dropna=False,
        )
        .agg(
            sellers=("seller_id", "nunique"),
            forecast_total=("scenario_forecast_value", "sum"),
            avg_forecast=("scenario_forecast_value", "mean"),
            avg_risk_score=("scenario_risk_score", "mean"),
            high_risk=("scenario_risk_level", lambda x: (x == "HIGH_RISK").sum()),
            elevated_risk=("scenario_risk_level", lambda x: (x == "ELEVATED_RISK").sum()),
            watch=("scenario_risk_level", lambda x: (x == "WATCH").sum()),
            stable=("scenario_risk_level", lambda x: (x == "STABLE").sum()),
        )
        .reset_index()
    )
else:
    segment_summary = pd.DataFrame(
        columns=[
            "scenario_pct",
            "segment",
            "sellers",
            "forecast_total",
            "avg_forecast",
            "avg_risk_score",
            "high_risk",
            "elevated_risk",
            "watch",
            "stable",
        ]
    )

segment_summary.to_csv(OUT_SEGMENT, index=False)


# ---------------------------------------------------------------------
# EXCLUSIONS
# ---------------------------------------------------------------------

excluded_out = excluded[
    [
        "seller_id",
        "official_forecast_value",
    ]
].copy()

excluded_out["exclusion_reason"] = "NO_V1_3_RISK_SCORE"
excluded_out["official_forecast_month"] = (
    forecast["forecast_month"].iloc[0]
    if "forecast_month" in forecast.columns
    else "2018-12"
)

excluded_out.to_csv(OUT_EXCLUSION, index=False)


# ---------------------------------------------------------------------
# PRODUCTION VERDICT
# ---------------------------------------------------------------------

passed = sum(bool(v) for v in checks.values())
total_checks = len(checks)
all_pass = all(checks.values())

verdict = "PRODUCTION_READY" if all_pass else "REVIEW_REQUIRED"


# ---------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------

report_out = {
    "engine": "ADIS What-If Scenario Engine",
    "version": "1.3",
    "verdict": verdict,
    "upstream": {
        "risk_engine": "Segment Risk V1.3",
        "risk_freeze_status": freeze_report.get("freeze_status"),
        "forecast_engine": "Prediction Engine V4.1",
        "forecast_file": str(FORECAST_FILE),
    },
    "population": {
        "segmentation_sellers": len(segment_set),
        "risk_sellers": len(risk_set),
        "official_forecast_sellers": len(forecast_set),
        "scenario_eligible_sellers": len(eligible),
        "excluded_forecast_sellers": len(excluded),
        "risk_forecast_overlap": len(eligible),
    },
    "forecast_reconciliation": {
        "official_forecast_total": official_total,
        "eligible_forecast_total": eligible_total,
        "excluded_forecast_total": excluded_total,
        "eligible_plus_excluded": eligible_total + excluded_total,
        "reconciles": bool(
            np.isclose(
                eligible_total + excluded_total,
                official_total,
                atol=0.01,
            )
        ),
    },
    "scenario_design": {
        "scenarios_pct": SCENARIOS,
        "risk_score_points_per_signal": 25,
        "forecast_deterioration_threshold": "-15%",
        "growth_threshold": "+15%",
        "risk_levels": {
            "HIGH_RISK": ">=75",
            "ELEVATED_RISK": ">=50",
            "WATCH": ">=25",
            "STABLE": "<25",
        },
    },
    "governance": {
        "checks_passed": passed,
        "checks_total": total_checks,
        "all_checks_pass": all_pass,
        "checks": checks,
    },
    "interpretation": (
        "What-If V1.3 uses the frozen 2,000-seller V1.3 risk population "
        "without changing its eligibility rule. Only the 697 sellers that "
        "overlap the official 719-seller V4.1 forecast receive scenario risk "
        "analysis. The remaining 22 official forecast sellers are explicitly "
        "excluded from risk-state scenario analysis but remain in the full "
        "forecast reconciliation. No forecast value is silently dropped."
    ),
}

OUT_REPORT.write_text(
    json.dumps(report_out, indent=2, default=str),
    encoding="utf-8",
)

scenario_summary.to_csv(
    OUT_SUMMARY,
    index=False,
)

seller_scenarios.to_csv(
    OUT_SELLER,
    index=False,
)


# ---------------------------------------------------------------------
# CONSOLE
# ---------------------------------------------------------------------

print("\n" + "=" * 82)
print("OFFICIAL V4.1 FORECAST POPULATION")
print("=" * 82)
print(f"Official forecast sellers    : {len(forecast_set):,}")
print(f"V1.3 risk sellers           : {len(risk_set):,}")
print(f"Risk/forecast overlap       : {len(eligible):,}")
print(f"Excluded forecast sellers   : {len(excluded):,}")

print("\n" + "=" * 82)
print("FORECAST RECONCILIATION")
print("=" * 82)
print(f"Official forecast total     : {official_total:,.2f}")
print(f"Eligible forecast total     : {eligible_total:,.2f}")
print(f"Excluded forecast total     : {excluded_total:,.2f}")
print(
    f"Eligible + excluded        : "
    f"{eligible_total + excluded_total:,.2f}"
)

print("\n" + "=" * 82)
print("VALIDATION")
print("=" * 82)
print(f"{passed}/{total_checks} checks PASS")

for name, value in checks.items():
    print(f"{'PASS' if value else 'FAIL':4s} {name}")

print("\n" + "=" * 82)
print("SCENARIO SUMMARY")
print("=" * 82)

for _, row in scenario_summary.iterrows():
    print(
        f"{int(row['scenario_pct']):+4d}% | "
        f"eligible={int(row['eligible_sellers']):4d} | "
        f"eligible_total={row['scenario_forecast_total']:,.2f} | "
        f"HIGH change={int(row['high_risk_change_vs_0']):+4d} | "
        f"H+E change={int(row['high_plus_elevated_change_vs_0']):+4d} | "
        f"risk_changes={int(row['risk_level_changes_vs_0']):4d} | "
        f"growth={int(row['growth_signal_sellers']):4d}"
    )

print("\n" + "=" * 82)
print("VERDICT")
print("=" * 82)
print(verdict)

if verdict == "PRODUCTION_READY":
    print(
        "\nWhat-If V1.3 is production-ready. "
        "The frozen V1.3 risk population remains unchanged."
    )
else:
    print(
        "\nWhat-If V1.3 requires review. "
        "Do not use its scenario outputs downstream until failed checks are fixed."
    )

print("\nOUTPUTS")
print("=" * 82)
print(OUT_REPORT)
print(OUT_SUMMARY)
print(OUT_SELLER)
print(OUT_SEGMENT)
print(OUT_EXCLUSION)
print(OUT_SENSITIVE)
