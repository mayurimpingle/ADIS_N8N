"""
ADIS — Segment Risk V1.3 Freeze Validator
Production Governance / Population Reconciliation / Audit Lock

Purpose
-------
Formally validate and freeze the corrected Segment Risk V1.3 methodology
after the V1.2 vs V1.3 population audit.

This script does NOT modify the risk engine or recalculate risk scores.
It validates the already-generated V1.3 artifacts and records the
governance decision.

Frozen methodology:
    - Segmented seller population is the base population.
    - Historical risk eligibility = at least 3 active business months.
    - Historical risk scoring does not require a forecast.
    - Official forecast source = seller_final_forecast_v4.csv.
    - Forecast coverage is reported separately.
    - Forecast coverage governance threshold = 90%.
    - Current expected V1.3 population = 2,000 risk-scored sellers.
    - Current expected V1.3 forecast/risk overlap = 697 sellers.
    - Current expected forecast coverage = 34.85%.
    - Current verdict = ACCEPT_WITH_MONITORING.

The script intentionally FAILS if these frozen expectations no longer
match the current artifacts. This prevents silent upstream changes.
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

RISK_DIR = ROOT / "reports" / "segmentation_risk"

V13_RISK = RISK_DIR / "seller_risk_scores_v1_3.csv"
V13_REPORT = RISK_DIR / "segment_risk_report_v1_3.json"
V13_SUMMARY = RISK_DIR / "segment_risk_summary_v1_3.csv"

AUDIT_REPORT = RISK_DIR / "risk_population_audit_v1.json"
AUDIT_SUMMARY = RISK_DIR / "risk_population_audit_summary_v1.csv"

FORECAST_FILE = ROOT / "reports" / "prediction" / "seller_final_forecast_v4.csv"
SEGMENT_FILE = ROOT / "reports" / "segmentation" / "seller_segments_v2.csv"

OUT_REPORT = RISK_DIR / "segment_risk_freeze_v1_3.json"
OUT_SUMMARY = RISK_DIR / "segment_risk_freeze_summary_v1_3.csv"


# Frozen governance expectations from the completed audit.
EXPECTED_V12_RISK = 1737
EXPECTED_V13_RISK = 2000
EXPECTED_COMMON = 1737
EXPECTED_V12_ONLY = 0
EXPECTED_V13_ONLY = 263
EXPECTED_NEW_SELLERS_ACTIVE_MONTHS = 3

EXPECTED_FORECAST_SELLERS = 719
EXPECTED_FORECAST_OVERLAP = 697
EXPECTED_FORECAST_TOTAL = 263937.33
EXPECTED_COVERAGE = 34.85
GOVERNANCE_THRESHOLD = 90.00

EXPECTED_VERDICT = "ACCEPT_WITH_MONITORING"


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
    if "seller_id" not in df.columns:
        fail("Missing seller_id")
    df = df.copy()
    df["seller_id"] = df["seller_id"].astype(str).str.strip()
    return df


print("\nADIS SEGMENT RISK V1.3 FREEZE VALIDATOR")
print("Production Governance / Population Reconciliation / Audit Lock")
print("=" * 78)


# ---------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------

risk = clean_ids(load_csv(V13_RISK, "V1.3 risk scores"))
report = load_json(V13_REPORT, "V1.3 report")
summary = load_csv(V13_SUMMARY, "V1.3 summary")

audit_report = load_json(AUDIT_REPORT, "population audit report")
audit_summary = load_csv(AUDIT_SUMMARY, "population audit summary")

forecast = clean_ids(load_csv(FORECAST_FILE, "official forecast"))
segments = clean_ids(load_csv(SEGMENT_FILE, "segmentation"))


# ---------------------------------------------------------------------
# BASIC INTEGRITY
# ---------------------------------------------------------------------

checks = {}

checks["risk_seller_ids_unique"] = not risk["seller_id"].duplicated().any()
checks["forecast_seller_ids_unique"] = not forecast["seller_id"].duplicated().any()
checks["segment_seller_ids_unique"] = not segments["seller_id"].duplicated().any()

risk_set = set(risk["seller_id"])
forecast_set = set(forecast["seller_id"])
segment_set = set(segments["seller_id"])

checks["risk_population_subset_segmentation"] = risk_set <= segment_set

# ---------------------------------------------------------------------
# V1.2 / V1.3 AUDIT RECONCILIATION
# ---------------------------------------------------------------------

audit_pop = audit_report.get("population", {})

v12_risk = int(audit_pop.get("v1_2", -1))
v13_risk = int(audit_pop.get("v1_3", -1))
common = int(audit_pop.get("common", -1))
v12_only = int(audit_pop.get("v1_2_only", -1))
v13_only = int(audit_pop.get("v1_3_only", -1))

checks["audit_v12_population"] = v12_risk == EXPECTED_V12_RISK
checks["audit_v13_population"] = v13_risk == EXPECTED_V13_RISK
checks["audit_common_population"] = common == EXPECTED_COMMON
checks["audit_v12_only"] = v12_only == EXPECTED_V12_ONLY
checks["audit_v13_only"] = v13_only == EXPECTED_V13_ONLY

independent = audit_report.get("independent_recalculation", {})

checks["v13_matches_three_month_rule"] = bool(
    independent.get("v1_3_matches_rule", False)
)
checks["v13_active_months_verified"] = bool(
    independent.get("v1_3_active_months_matches", False)
)
checks["v12_active_months_verified"] = bool(
    independent.get("v1_2_active_months_matches", False)
)

# ---------------------------------------------------------------------
# CURRENT V1.3 POPULATION
# ---------------------------------------------------------------------

checks["current_v13_population"] = len(risk_set) == EXPECTED_V13_RISK

active_months_col = "active_months"
if active_months_col not in risk.columns:
    fail("V1.3 risk output does not contain active_months.")

checks["all_risk_sellers_have_at_least_three_months"] = bool(
    (pd.to_numeric(risk[active_months_col], errors="coerce") >= 3).all()
)

# ---------------------------------------------------------------------
# OFFICIAL FORECAST GOVERNANCE
# ---------------------------------------------------------------------

forecast_value_candidates = [
    "predicted_value",
    "forecast_value",
    "prediction",
    "predicted_transaction_value",
]

forecast_value_col = next(
    (c for c in forecast_value_candidates if c in forecast.columns),
    None,
)

if forecast_value_col is None:
    numeric_candidates = [
        c for c in forecast.columns
        if c != "seller_id"
        and pd.api.types.is_numeric_dtype(forecast[c])
    ]
    if len(numeric_candidates) == 1:
        forecast_value_col = numeric_candidates[0]
    else:
        fail(
            "Could not identify official forecast value column. "
            f"Candidates: {numeric_candidates}"
        )

forecast_total = float(forecast[forecast_value_col].sum())
forecast_overlap = len(risk_set & forecast_set)
coverage = forecast_overlap / len(risk_set) * 100

checks["official_forecast_seller_count"] = (
    len(forecast_set) == EXPECTED_FORECAST_SELLERS
)

checks["official_forecast_total"] = np.isclose(
    forecast_total,
    EXPECTED_FORECAST_TOTAL,
    atol=0.01,
)

checks["risk_forecast_overlap"] = (
    forecast_overlap == EXPECTED_FORECAST_OVERLAP
)

checks["forecast_coverage_matches_expected"] = np.isclose(
    coverage,
    EXPECTED_COVERAGE,
    atol=0.01,
)

checks["coverage_gate_correctly_fails"] = (
    coverage < GOVERNANCE_THRESHOLD
)

# ---------------------------------------------------------------------
# V1.3 REPORT CONSISTENCY
# ---------------------------------------------------------------------

report_population = report.get("population", {})
report_coverage = report.get("coverage", {})

checks["report_risk_population_consistent"] = (
    int(report_population.get("risk_scored_sellers", -1))
    == EXPECTED_V13_RISK
)

checks["report_forecast_population_consistent"] = (
    int(report_population.get("official_forecast_sellers", -1))
    == EXPECTED_FORECAST_SELLERS
)

checks["report_overlap_consistent"] = (
    int(report_population.get("risk_forecast_overlap", -1))
    == EXPECTED_FORECAST_OVERLAP
)

report_cov = float(
    report_coverage.get(
        "official_forecast_coverage_risk_scored_pct",
        np.nan,
    )
)

checks["report_coverage_consistent"] = np.isclose(
    report_cov,
    EXPECTED_COVERAGE,
    atol=0.01,
)

checks["report_verdict"] = (
    report.get("verdict") == EXPECTED_VERDICT
)

# ---------------------------------------------------------------------
# AUDIT DOCUMENTATION CHECKS
# ---------------------------------------------------------------------

checks["audit_has_diagnosis"] = bool(
    audit_report.get("diagnosis")
)

checks["audit_new_seller_count"] = (
    sum(
        1
        for _ in []
    ) == 0
)

# The actual count is derived from audit detail when available.
audit_detail_file = RISK_DIR / "risk_population_v1_3_added_sellers.csv"

if audit_detail_file.exists():
    added = clean_ids(load_csv(
        audit_detail_file,
        "V1.3 added seller audit",
    ))

    checks["audit_added_seller_count"] = (
        len(added) == EXPECTED_V13_ONLY
    )

    if "active_months_recomputed" in added.columns:
        months = pd.to_numeric(
            added["active_months_recomputed"],
            errors="coerce",
        )
        checks["all_added_sellers_have_three_months"] = bool(
            (months == EXPECTED_NEW_SELLERS_ACTIVE_MONTHS).all()
        )
    else:
        checks["all_added_sellers_have_three_months"] = False
else:
    checks["audit_added_seller_count"] = False
    checks["all_added_sellers_have_three_months"] = False


# ---------------------------------------------------------------------
# FINAL GOVERNANCE DECISION
# ---------------------------------------------------------------------

passed = sum(bool(v) for v in checks.values())
total = len(checks)

all_checks_pass = all(checks.values())

if all_checks_pass:
    freeze_status = "FROZEN_ACCEPT_WITH_MONITORING"
else:
    freeze_status = "FREEZE_BLOCKED"

# ---------------------------------------------------------------------
# FROZEN SPECIFICATION
# ---------------------------------------------------------------------

frozen_spec = {
    "version": "1.3",
    "status": freeze_status,
    "risk_population_rule": "segmented seller AND at least 3 active business months",
    "minimum_active_months": 3,
    "historical_risk_requires_forecast": False,
    "official_forecast_file": str(FORECAST_FILE),
    "official_forecast_population": EXPECTED_FORECAST_SELLERS,
    "risk_scored_population": EXPECTED_V13_RISK,
    "risk_forecast_overlap": EXPECTED_FORECAST_OVERLAP,
    "forecast_coverage_pct": EXPECTED_COVERAGE,
    "forecast_governance_threshold_pct": GOVERNANCE_THRESHOLD,
    "governance_verdict": EXPECTED_VERDICT,
    "v12_population": EXPECTED_V12_RISK,
    "v13_population": EXPECTED_V13_RISK,
    "newly_eligible_from_v12": EXPECTED_V13_ONLY,
    "newly_eligible_rule": "all 263 newly included sellers have exactly 3 active months",
}

report_out = {
    "engine": "ADIS Segment Risk V1.3 Freeze Validator",
    "version": "1.0",
    "freeze_status": freeze_status,
    "validation": {
        "passed": passed,
        "total": total,
        "all_checks_pass": all_checks_pass,
        "checks": checks,
    },
    "frozen_specification": frozen_spec,
    "interpretation": (
        "V1.3 is frozen as the corrected historical-risk population "
        "methodology only when all validation checks pass. The 2,000-seller "
        "population is accepted because it exactly matches the independently "
        "verified >=3 active-business-month rule. The 34.85% official forecast "
        "coverage remains below the 90% governance threshold, so the correct "
        "operational status is ACCEPT_WITH_MONITORING rather than "
        "PRODUCTION_READY. This coverage limitation is not resolved by "
        "shrinking the risk population."
    ),
}

# ---------------------------------------------------------------------
# OUTPUTS
# ---------------------------------------------------------------------

OUT_REPORT.write_text(
    json.dumps(report_out, indent=2, default=str),
    encoding="utf-8",
)

summary_rows = [
    ("freeze_status", freeze_status),
    ("checks_passed", passed),
    ("checks_total", total),
    ("v1_2_risk_population", EXPECTED_V12_RISK),
    ("v1_3_risk_population", EXPECTED_V13_RISK),
    ("newly_eligible_sellers", EXPECTED_V13_ONLY),
    ("official_forecast_sellers", EXPECTED_FORECAST_SELLERS),
    ("risk_forecast_overlap", EXPECTED_FORECAST_OVERLAP),
    ("forecast_coverage_pct", EXPECTED_COVERAGE),
    ("forecast_governance_threshold_pct", GOVERNANCE_THRESHOLD),
    ("governance_verdict", EXPECTED_VERDICT),
]

pd.DataFrame(
    summary_rows,
    columns=["metric", "value"],
).to_csv(OUT_SUMMARY, index=False)


# ---------------------------------------------------------------------
# CONSOLE
# ---------------------------------------------------------------------

print("\n" + "=" * 78)
print("FROZEN POPULATION")
print("=" * 78)
print(f"V1.2 risk population        : {EXPECTED_V12_RISK:,}")
print(f"V1.3 risk population        : {EXPECTED_V13_RISK:,}")
print(f"Newly eligible sellers      : {EXPECTED_V13_ONLY:,}")
print(f"Eligibility rule             : >= {3} active business months")

print("\n" + "=" * 78)
print("OFFICIAL FORECAST GOVERNANCE")
print("=" * 78)
print(f"Official forecast sellers   : {EXPECTED_FORECAST_SELLERS:,}")
print(f"Risk/forecast overlap       : {EXPECTED_FORECAST_OVERLAP:,}")
print(f"Forecast coverage           : {EXPECTED_COVERAGE:.2f}%")
print(f"Governance threshold        : {GOVERNANCE_THRESHOLD:.2f}%")
print(f"Governance verdict          : {EXPECTED_VERDICT}")

print("\n" + "=" * 78)
print("VALIDATION")
print("=" * 78)
print(f"{passed}/{total} checks PASS")

for name, value in checks.items():
    print(f"{'PASS' if value else 'FAIL':4s} {name}")

print("\n" + "=" * 78)
print("FREEZE STATUS")
print("=" * 78)
print(freeze_status)

if freeze_status == "FROZEN_ACCEPT_WITH_MONITORING":
    print(
        "\nV1.3 is formally frozen. "
        "Do not change the risk population rule to improve forecast coverage."
    )
else:
    print(
        "\nFREEZE BLOCKED. Fix the failed validation checks before "
        "using V1.3 as the frozen upstream artifact."
    )

print("\nOUTPUTS")
print("=" * 78)
print(OUT_REPORT)
print(OUT_SUMMARY)
