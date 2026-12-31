import json
import os
from datetime import datetime

import pandas as pd


# ============================================================
# ADIS FINAL INTELLIGENCE ENGINE
# VERSION 1.0
# ============================================================

BASE_DIR = r"C:\Users\jyoti\OneDrive\Desktop\ADIS"

PATHS = {
    "kpi": os.path.join(BASE_DIR, "reports", "kpi", "kpi_report.json"),
    "insights": os.path.join(BASE_DIR, "reports", "insights", "ai_insights.json"),
    "hypotheses": os.path.join(BASE_DIR, "reports", "hypothesis", "hypothesis_report.json"),
    "anomalies": os.path.join(BASE_DIR, "reports", "anomalies", "anomaly_report_v3.json"),
    "root_cause": os.path.join(BASE_DIR, "reports", "root_cause", "root_cause_report_v2.json"),
    "critic": os.path.join(BASE_DIR, "reports", "critic", "critic_report_v2_1.json"),
}

OUT_DIR = os.path.join(BASE_DIR, "reports", "final")
os.makedirs(OUT_DIR, exist_ok=True)

JSON_OUT = os.path.join(OUT_DIR, "adis_final_intelligence.json")
CSV_OUT = os.path.join(OUT_DIR, "adis_final_intelligence_summary.csv")


def load_json(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required artifact: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def first(obj, keys, default=None):
    wanted = {str(k).lower() for k in keys}

    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in wanted:
                return v
            found = first(v, keys, None)
            if found is not None:
                return found

    elif isinstance(obj, list):
        for item in obj:
            found = first(item, keys, None)
            if found is not None:
                return found

    return default


def as_float(v):
    if v is None:
        return None
    try:
        if isinstance(v, str):
            v = v.replace(",", "").replace("<", "").replace(">", "").strip()
            if v.lower() in {"", "none", "null", "nan"}:
                return None
        return float(v)
    except (ValueError, TypeError):
        return None


def as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in {
            "true", "yes", "supported", "significant"
        }
    return bool(v)


def rate_percent(v):
    x = as_float(v)
    if x is None:
        return None
    return x * 100 if 0 <= x <= 1 else x


def effect_class(effect):
    x = as_float(effect)
    if x is None:
        return "UNKNOWN"

    x = abs(x)
    if x < 0.10:
        return "NEGLIGIBLE"
    if x < 0.30:
        return "SMALL"
    if x < 0.50:
        return "MODERATE"
    if x < 0.75:
        return "LARGE"
    return "VERY_LARGE"


def list_value(obj, keys):
    v = first(obj, keys, [])
    return v if isinstance(v, list) else []


# ------------------------------------------------------------
# LOAD SOURCE ARTIFACTS
# ------------------------------------------------------------

print("=" * 90)
print("ADIS FINAL INTELLIGENCE ENGINE")
print("=" * 90)

reports = {}
for name, path in PATHS.items():
    print(f"Loading {name}...")
    reports[name] = load_json(path)

print("All six analytical artifacts loaded successfully.")


# ------------------------------------------------------------
# DATASET SNAPSHOT
# ------------------------------------------------------------

kpi = reports["kpi"]

dataset = {
    "total_records": first(kpi, ["total_rows", "records", "row_count"]),
    "total_columns": first(kpi, ["total_columns", "column_count"]),
    "unique_orders": first(kpi, ["unique_orders"]),
    "unique_products": first(kpi, ["unique_products"]),
    "unique_sellers": first(kpi, ["unique_sellers"]),
    "average_price": first(kpi, ["average_price", "avg_price"]),
    "median_price": first(kpi, ["median_price"]),
    "average_freight": first(kpi, ["average_freight", "avg_freight"]),
    "total_transaction_value": first(
        kpi, ["total_transaction_value", "transaction_value"]
    ),
    "average_freight_percentage": first(
        kpi, ["average_freight_percentage", "avg_freight_percentage"]
    ),
    "high_value_transaction_rate": first(
        kpi, ["high_value_transaction_rate", "high_value_rate"]
    ),
    "top_10_percent_seller_value_concentration": first(
        kpi,
        [
            "top_10_percent_seller_value_concentration",
            "top_10_seller_value_concentration",
            "seller_value_concentration",
        ],
    ),
}


# ------------------------------------------------------------
# HYPOTHESIS INTELLIGENCE
# ------------------------------------------------------------

h_report = reports["hypotheses"]
h_list = list_value(
    h_report,
    ["hypotheses", "results", "tests", "hypothesis_results"]
)

hypotheses = []

for i, h in enumerate(h_list, 1):
    effect = as_float(first(
        h,
        ["effect_size", "effect", "epsilon_squared",
         "rank_biserial", "spearman_rho"]
    ))

    p_value = as_float(first(
        h, ["p_value", "raw_p_value", "p"]
    ))

    q_value = as_float(first(
        h, ["q_value", "fdr_q_value", "adjusted_p_value"]
    ))

    fdr_raw = first(
        h,
        ["fdr_supported", "fdr_support", "fdr_supported_factor"]
    )

    fdr = (
        as_bool(fdr_raw)
        if fdr_raw is not None
        else (q_value is not None and q_value < 0.05)
    )

    hypotheses.append({
        "id": f"H{i}",
        "title": first(
            h, ["hypothesis", "title", "name", "description"], f"H{i}"
        ),
        "test": first(
            h, ["test", "test_name", "method", "statistical_test"]
        ),
        "statistic": first(
            h, ["statistic", "test_statistic", "u_statistic", "rho"]
        ),
        "p_value": p_value,
        "q_value": q_value,
        "effect_size": effect,
        "effect_class": effect_class(effect),
        "fdr_supported": fdr,
        "interpretation": first(
            h, ["interpretation", "conclusion", "result", "finding"]
        ),
    })

h_fdr_count = sum(x["fdr_supported"] for x in hypotheses)
h_negligible = [
    x["id"] for x in hypotheses
    if x["effect_class"] == "NEGLIGIBLE"
]


# ------------------------------------------------------------
# ANOMALY INTELLIGENCE
# ------------------------------------------------------------

a = reports["anomalies"]

total_records = as_float(first(
    a, ["total_records", "total_rows", "records"]
))
confirmed = as_float(first(
    a, ["confirmed_anomalies", "confirmed_anomaly_count",
        "confirmed_count"]
))
reported_rate = rate_percent(first(
    a, ["confirmed_anomaly_rate", "anomaly_rate"]
))

calculated_rate = (
    (confirmed / total_records) * 100
    if confirmed is not None and total_records
    else None
)

anomaly = {
    "total_records": total_records,
    "statistical_flag_records": first(
        a, ["statistical_flag_records", "statistical_flags",
            "flagged_records"]
    ),
    "confirmed_anomalies": confirmed,
    "reported_anomaly_rate_percent": reported_rate,
    "calculated_anomaly_rate_percent": calculated_rate,
    "rate_consistent": (
        None
        if reported_rate is None or calculated_rate is None
        else abs(reported_rate - calculated_rate) < 0.10
    ),
    "independent_signal_family_counts": first(
        a, ["independent_signal_family_counts",
            "signal_family_counts", "family_counts"]
    ),
    "evidence_distribution": first(
        a, ["evidence_distribution",
            "evidence_distribution_among_confirmed_anomalies"]
    ),
    "severity_distribution": first(
        a, ["severity_distribution", "severity_counts"]
    ),
    "interpretation_guardrail": (
        "Confirmed anomalies are evidence-based statistical/business "
        "anomalies, not automatic proof of fraud, error, or misconduct."
    ),
}


# ------------------------------------------------------------
# ROOT CAUSE INTELLIGENCE
# ------------------------------------------------------------

r = reports["root_cause"]

testing = r.get("testing", {})
methodology = r.get("methodology", {})
leakage = methodology.get("leakage_control", {})
meaningful = r.get("meaningful_independent_factors", [])

root_factors = []

for factor in meaningful:
    effect = as_float(factor.get("effect_size"))
    q = as_float(factor.get("q_value"))

    root_factors.append({
        "feature": factor.get("feature"),
        "effect_size": effect,
        "effect_class": effect_class(effect),
        "q_value": q,
        "fdr_supported": as_bool(factor.get("fdr_supported")),
        "effect_interpretation": factor.get("effect_interpretation"),
        "interpretation": factor.get("interpretation"),
    })

root_cause = {
    "factors_tested": testing.get("factors_tested"),
    "fdr_supported": testing.get("fdr_supported"),
    "meaningful_factors": testing.get("meaningful_factors"),
    "meaningful_independent_factors": root_factors,
    "leakage_control_enabled": leakage.get("enabled"),
    "excluded_variables": leakage.get("excluded_variables", []),
    "seller_analysis": r.get("seller_analysis", {}),
    "time_analysis": r.get("time_analysis", {}),
    "interpretation_guardrail": (
        "The root-cause analysis identifies independent associations "
        "for investigation; it does not establish causality."
    ),
}


# ------------------------------------------------------------
# CRITIC INTELLIGENCE
# ------------------------------------------------------------

c = reports["critic"]

overall = c.get("overall_verdict", {})
if isinstance(overall, dict):
    overall_verdict = overall.get("overall_verdict")
else:
    overall_verdict = str(overall)

h_critique = c.get("hypothesis_critique", [])
a_critique = c.get("anomaly_critique", {})
r_critique = c.get("root_cause_critique", {})
cross = c.get("cross_finding_challenge", {})

critic = {
    "version": c.get("version"),
    "overall_verdict": overall_verdict,
    "hypothesis_counts": {
        "total": len(h_critique),
        "trust": sum(
            x.get("verdict") == "TRUST"
            for x in h_critique
        ),
        "review": sum(
            x.get("verdict") == "REVIEW"
            for x in h_critique
        ),
    },
    "hypothesis_critique": h_critique,
    "anomaly_critique": a_critique,
    "root_cause_critique": r_critique,
    "cross_finding_challenge": cross,
}


# ------------------------------------------------------------
# FINAL DECISION LOGIC
# ------------------------------------------------------------

# The critic remains the authoritative gate for analytical trust.
# We do not replace its verdict with a new subjective score.

final_verdict = overall_verdict or "REVIEW"

guardrails = {
    "statistical_significance_is_not_practical_significance": True,
    "association_is_not_causation": True,
    "anomaly_is_not_automatically_error_or_fraud": True,
    "multiple_testing_requires_fdr_correction": True,
    "root_cause_requires_independent_evidence": True,
    "llm_must_not_invent_numerical_findings": True,
}

decision_context = {
    "final_verdict": final_verdict,
    "trusted_hypotheses": critic["hypothesis_counts"]["trust"],
    "review_hypotheses": critic["hypothesis_counts"]["review"],
    "fdr_supported_hypotheses": h_fdr_count,
    "negligible_effect_hypotheses": h_negligible,
    "confirmed_anomaly_count": confirmed,
    "confirmed_anomaly_rate_percent": calculated_rate,
    "meaningful_root_cause_factors": len(root_factors),
    "root_cause_leakage_control_enabled": leakage.get("enabled"),
}


# ------------------------------------------------------------
# EXECUTIVE INTELLIGENCE
# ------------------------------------------------------------

executive_findings = []

if dataset.get("total_records") is not None:
    executive_findings.append(
        f"ADIS analyzed {dataset['total_records']:,} records."
    )

if dataset.get("top_10_percent_seller_value_concentration") is not None:
    executive_findings.append(
        "Transaction value is concentrated among the top 10% of sellers."
    )

if dataset.get("average_freight_percentage") is not None:
    executive_findings.append(
        "Freight represents a measurable share of item value."
    )

if confirmed is not None and calculated_rate is not None:
    executive_findings.append(
        f"{confirmed:,.0f} records ({calculated_rate:.2f}%) "
        "were classified as confirmed anomalies by the anomaly engine."
    )

if root_factors:
    features = ", ".join(
        str(x["feature"]) for x in root_factors
    )
    executive_findings.append(
        f"Independent root-cause analysis identified candidate "
        f"associated factor(s): {features}."
    )

executive_findings.append(
    "The AI Critic is retained as the final evidence gate; "
    "review findings are not promoted to strong intelligence."
)


# ------------------------------------------------------------
# COMPLETE FINAL ARTIFACT
# ------------------------------------------------------------

final_report = {
    "engine": "ADIS Final Intelligence Engine",
    "version": "1.0",
    "generated_at": datetime.now().isoformat(),

    "system_status": {
        "level_1": "COMPLETE",
        "level_2": "COMPLETE",
        "final_intelligence": "COMPLETE",
        "source_artifacts": list(PATHS.keys()),
        "source_of_truth": "Analytical JSON artifacts",
    },

    "dataset_snapshot": dataset,

    "hypothesis_intelligence": {
        "total_hypotheses": len(hypotheses),
        "fdr_supported_count": h_fdr_count,
        "negligible_effect_hypotheses": h_negligible,
        "findings": hypotheses,
    },

    "anomaly_intelligence": anomaly,

    "root_cause_intelligence": root_cause,

    "critic_intelligence": critic,

    "decision_context": decision_context,

    "executive_findings": executive_findings,

    "guardrails": guardrails,

    "interpretation": {
        "overall": (
            "Final intelligence is evidence-gated by the ADIS AI Critic. "
            "Only validated findings are surfaced as strong evidence; "
            "statistically supported but practically negligible findings "
            "remain explicitly flagged."
        ),
        "causality": (
            "No finding in this layer should be interpreted as causal "
            "unless a causal research design independently supports it."
        ),
        "anomalies": (
            "Anomaly records require investigation and are not automatically "
            "errors, fraud, or misconduct."
        ),
    },
}


# ------------------------------------------------------------
# SAVE JSON
# ------------------------------------------------------------

with open(JSON_OUT, "w", encoding="utf-8") as f:
    json.dump(
        final_report,
        f,
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# ------------------------------------------------------------
# SAVE SUMMARY CSV
# ------------------------------------------------------------

summary_rows = [
    {
        "section": "system",
        "metric": "final_verdict",
        "value": final_verdict,
    },
    {
        "section": "hypothesis",
        "metric": "total_hypotheses",
        "value": len(hypotheses),
    },
    {
        "section": "hypothesis",
        "metric": "fdr_supported",
        "value": h_fdr_count,
    },
    {
        "section": "hypothesis",
        "metric": "review_hypotheses",
        "value": critic["hypothesis_counts"]["review"],
    },
    {
        "section": "anomaly",
        "metric": "confirmed_anomalies",
        "value": confirmed,
    },
    {
        "section": "anomaly",
        "metric": "confirmed_anomaly_rate_percent",
        "value": calculated_rate,
    },
    {
        "section": "root_cause",
        "metric": "meaningful_factors",
        "value": len(root_factors),
    },
    {
        "section": "root_cause",
        "metric": "leakage_control_enabled",
        "value": leakage.get("enabled"),
    },
]

pd.DataFrame(summary_rows).to_csv(
    CSV_OUT,
    index=False
)


# ------------------------------------------------------------
# CONSOLE SUMMARY
# ------------------------------------------------------------

print()
print("=" * 90)
print("FINAL INTELLIGENCE COMPLETE")
print("=" * 90)
print(f"Overall verdict              : {final_verdict}")
print(f"Hypotheses                   : {len(hypotheses)}")
print(f"FDR-supported hypotheses     : {h_fdr_count}")
print(f"Review hypotheses            : {critic['hypothesis_counts']['review']}")
print(f"Confirmed anomalies          : {confirmed}")
print(f"Confirmed anomaly rate       : {calculated_rate:.2f}%"
      if calculated_rate is not None else
      "Confirmed anomaly rate       : N/A")
print(f"Meaningful root-cause factors: {len(root_factors)}")
print(f"Leakage control              : {leakage.get('enabled')}")
print()
print(f"JSON saved: {JSON_OUT}")
print(f"CSV saved : {CSV_OUT}")
print("=" * 90)
