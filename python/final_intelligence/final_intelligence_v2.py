from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ENGINE_VERSION = "V2.0"


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def load_json(p):
    p = Path(p)

    if not p.exists():
        return {}

    with p.open(encoding="utf-8") as f:
        return json.load(f)


def sf(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def find_col(df, names):
    if df.empty:
        return None

    m = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for n in names:
        if n.lower() in m:
            return m[n.lower()]

    return None


def csv(d, n):
    p = Path(d) / n

    if not p.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame()


def metric(rep, keys):
    met = rep.get("metrics", {})

    if not isinstance(met, dict):
        met = {}

    for k in keys:
        if k in rep:
            return rep[k]

        if k in met:
            return met[k]

    return None


# ============================================================
# ROUTE NORMALIZATION
# ============================================================

def normalize_route(value):
    """
    Resolve any router output structure into a clean route name.

    Handles:
        "CLASSIFICATION"

        {
            "route_name": "CLASSIFICATION"
        }

        {
            "route_name": {
                "route_name": "CLASSIFICATION"
            }
        }

        {
            "route": {
                "route_name": "CLASSIFICATION"
            }
        }

        {
            "analysis_family": "supervised_classification_candidate"
        }

    The function recursively searches for the most useful route
    identifier and NEVER returns the complete route dictionary.
    """

    if isinstance(value, str):
        cleaned = value.strip()

        if not cleaned:
            return "GENERAL_ANALYTICS"

        return cleaned

    if isinstance(value, dict):

        # Highest priority: route_name
        if "route_name" in value:
            result = normalize_route(value["route_name"])

            if result != "GENERAL_ANALYTICS":
                return result

        # Second priority: route
        if "route" in value:
            result = normalize_route(value["route"])

            if result != "GENERAL_ANALYTICS":
                return result

        # Third priority: analysis_family
        if "analysis_family" in value:
            result = normalize_route(value["analysis_family"])

            if result != "GENERAL_ANALYTICS":
                return result

        # Some router structures may place the actual route deeper
        # inside another object.
        for key in (
            "decision",
            "routing",
            "result",
            "analysis",
            "classification",
        ):
            if key in value:
                result = normalize_route(value[key])

                if result != "GENERAL_ANALYTICS":
                    return result

    return "GENERAL_ANALYTICS"


def normalize_analysis_family(route, route_name):
    """
    Resolve analysis_family independently from route_name.
    """

    if isinstance(route, dict):

        value = route.get("analysis_family")

        if isinstance(value, str) and value.strip():
            return value.strip()

        if isinstance(value, dict):
            nested = normalize_analysis_family(
                value,
                route_name
            )

            if nested:
                return nested

        # Sometimes analysis_family may itself be nested
        # under route.
        nested_route = route.get("route")

        if isinstance(nested_route, dict):
            value = nested_route.get("analysis_family")

            if isinstance(value, str) and value.strip():
                return value.strip()

    if route_name != "GENERAL_ANALYTICS":
        return route_name

    return "general_analytics"


# ============================================================
# QUALITY FINDINGS
# ============================================================

def quality(m):
    out = []

    miss = sf(m.get("missing_cells"))
    dup = sf(m.get("duplicate_rows"))

    if miss is not None:
        out.append(
            {
                "finding_id": "QUALITY-001",
                "category": "DATA_QUALITY",
                "severity": (
                    "INFO"
                    if miss == 0
                    else "ATTENTION"
                ),
                "title": "Missing-value profile",
                "finding": (
                    "No missing cells were detected."
                    if miss == 0
                    else f"{int(miss):,} missing cells were detected."
                ),
                "value": int(miss),
                "source": "adaptive_execution",
            }
        )

    if dup is not None:
        out.append(
            {
                "finding_id": "QUALITY-002",
                "category": "DATA_QUALITY",
                "severity": (
                    "INFO"
                    if dup == 0
                    else "ATTENTION"
                ),
                "title": "Duplicate-row profile",
                "finding": (
                    "No duplicate rows were detected."
                    if dup == 0
                    else f"{int(dup):,} duplicate rows were detected."
                ),
                "value": int(dup),
                "source": "adaptive_execution",
            }
        )

    return out


# ============================================================
# CORRELATIONS
# ============================================================

def correlations(df):
    if df.empty:
        return []

    co = find_col(
        df,
        [
            "correlation",
            "corr",
            "coefficient",
            "value",
        ],
    )

    a = find_col(
        df,
        [
            "feature_1",
            "column_1",
            "variable_1",
            "feature",
        ],
    )

    b = find_col(
        df,
        [
            "feature_2",
            "column_2",
            "variable_2",
            "other_feature",
        ],
    )

    if not co:
        return []

    w = df.copy()

    w["_abs"] = pd.to_numeric(
        w[co],
        errors="coerce",
    ).abs()

    w = (
        w.dropna(subset=["_abs"])
        .sort_values("_abs", ascending=False)
    )

    out = []

    for _, r in w.head(10).iterrows():

        raw = sf(r[co])
        eff = sf(r["_abs"])

        if raw is None or eff is None or eff < 0.5:
            continue

        x = (
            str(r[a])
            if a
            else "feature_1"
        )

        y = (
            str(r[b])
            if b
            else "feature_2"
        )

        out.append(
            {
                "finding_id": (
                    f"CORR-{len(out) + 1:03d}"
                ),
                "category": "RELATIONSHIP",
                "severity": (
                    "ATTENTION"
                    if eff >= 0.7
                    else "INFO"
                ),
                "title": "Strong statistical association",
                "finding": (
                    f"{x} and {y} show a "
                    f"{'positive' if raw > 0 else 'negative'} "
                    f"association "
                    f"(correlation={raw:.4f})."
                ),
                "feature_a": x,
                "feature_b": y,
                "correlation": raw,
                "source": "correlations",
                "interpretation_limit": (
                    "Association does not establish causation."
                ),
            }
        )

    return out


# ============================================================
# ANOMALIES
# ============================================================

def anomalies(df):
    if df.empty:
        return []

    out = []

    tc = find_col(
        df,
        [
            "confirmed_anomalies",
            "anomalies",
            "anomaly_count",
            "count",
        ],
    )

    rc = find_col(
        df,
        [
            "anomaly_rate",
            "rate",
            "percentage",
        ],
    )

    sc = find_col(
        df,
        [
            "signal",
            "signal_family",
            "type",
        ],
    )

    if tc:

        vals = pd.to_numeric(
            df[tc],
            errors="coerce",
        ).dropna()

        if not vals.empty:

            total = float(vals.max())
            rate = None

            if rc:
                rs = pd.to_numeric(
                    df[rc],
                    errors="coerce",
                ).dropna()

                if not rs.empty:
                    rate = float(rs.max())

            out.append(
                {
                    "finding_id": "ANOM-001",
                    "category": "ANOMALY",
                    "severity": (
                        "ATTENTION"
                        if total > 0
                        else "INFO"
                    ),
                    "title": "Anomaly signal detected",
                    "finding": (
                        f"The execution layer reported "
                        f"{int(total):,} anomaly-flagged "
                        f"records/signals."
                        if rate is None
                        else
                        f"The execution layer reported "
                        f"{int(total):,} anomaly-flagged "
                        f"records/signals with a reported "
                        f"rate of {rate:.2f}%."
                    ),
                    "anomaly_count": int(total),
                    "anomaly_rate": rate,
                    "source": "anomaly_summary",
                    "interpretation_limit": (
                        "Anomaly flags are not fraud "
                        "or error labels."
                    ),
                }
            )

    if sc:

        for s, c in (
            df[sc]
            .astype(str)
            .value_counts()
            .head(5)
            .items()
        ):

            out.append(
                {
                    "finding_id": (
                        f"ANOM-SIGNAL-{len(out) + 1:03d}"
                    ),
                    "category": "ANOMALY",
                    "severity": "INFO",
                    "title": "Anomaly signal concentration",
                    "finding": (
                        f"Signal '{s}' appears "
                        f"{int(c):,} time(s) "
                        f"in the anomaly summary."
                    ),
                    "signal": s,
                    "count": int(c),
                    "source": "anomaly_summary",
                }
            )

    return out


# ============================================================
# TARGET CANDIDATES
# ============================================================

def targets(df):
    if df.empty:
        return []

    out = []

    tc = find_col(
        df,
        [
            "target",
            "target_column",
            "feature",
            "column",
            "candidate",
        ],
    )

    sc = find_col(
        df,
        [
            "score",
            "importance",
            "strength",
            "association",
        ],
    )

    if not tc:
        return out

    w = df.copy()

    if sc:

        w["_score"] = pd.to_numeric(
            w[sc],
            errors="coerce",
        ).abs()

        w = w.sort_values(
            "_score",
            ascending=False,
        )

    for _, r in w.head(5).iterrows():

        cand = str(r[tc])
        score = (
            sf(r[sc])
            if sc
            else None
        )

        out.append(
            {
                "finding_id": (
                    f"TARGET-{len(out) + 1:03d}"
                ),
                "category": "TARGET",
                "severity": "INFO",
                "title": "Potential analysis target",
                "finding": (
                    f"'{cand}' was identified as "
                    f"a target candidate by "
                    f"adaptive analysis."
                    + (
                        f" Reported target score: "
                        f"{score:.4f}."
                        if score is not None
                        else ""
                    )
                ),
                "target_candidate": cand,
                "target_score": score,
                "source": "target_analysis",
                "interpretation_limit": (
                    "Target candidacy does not establish "
                    "predictive usefulness."
                ),
            }
        )

    return out


# ============================================================
# CATEGORICAL CONCENTRATION
# ============================================================

def categorical(df):
    if df.empty:
        return []

    out = []

    col = find_col(
        df,
        [
            "column",
            "feature",
            "variable",
        ],
    )

    val = find_col(
        df,
        [
            "top_value",
            "most_common",
            "mode",
        ],
    )

    share = find_col(
        df,
        [
            "top_share",
            "top_percentage",
            "share",
            "percentage",
        ],
    )

    if not col:
        return out

    for _, r in df.head(20).iterrows():

        s = (
            sf(r[share])
            if share
            else None
        )

        if s is not None and s >= 80:

            v = (
                str(r[val])
                if val
                else "the leading category"
            )

            out.append(
                {
                    "finding_id": (
                        f"CAT-{len(out) + 1:03d}"
                    ),
                    "category": "CONCENTRATION",
                    "severity": "ATTENTION",
                    "title": "High categorical concentration",
                    "finding": (
                        f"{r[col]} is highly "
                        f"concentrated: {v} accounts "
                        f"for approximately {s:.2f}%."
                    ),
                    "feature": str(r[col]),
                    "top_value": v,
                    "top_share": s,
                    "source": "categorical_summary",
                }
            )

    return out


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--execution-report",
        required=True,
    )

    ap.add_argument(
        "--run-id",
        required=True,
    )

    ap.add_argument(
        "--schema-report",
        default="",
    )

    ap.add_argument(
        "--route-report",
        default="",
    )

    ap.add_argument(
        "--output-dir",
        default="",
    )

    a = ap.parse_args()

    ep = Path(a.execution_report)

    ed = ep.parent

    od = (
        Path(a.output_dir)
        if a.output_dir
        else Path("reports")
        / "final_intelligence"
        / a.run_id
    )

    od.mkdir(
        parents=True,
        exist_ok=True,
    )

    rep = load_json(ep)

    schema = (
        load_json(a.schema_report)
        if a.schema_report
        else {}
    )

    route = (
        load_json(a.route_report)
        if a.route_report
        else {}
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    m = {
        k: metric(rep, [k])
        for k in [
            "rows",
            "columns",
            "missing_cells",
            "duplicate_rows",
            "modules_executed",
            "modules_passed",
            "modules_failed",
        ]
    }

    # --------------------------------------------------------
    # Execution artifacts
    # --------------------------------------------------------

    corr = csv(
        ed,
        "correlations.csv",
    )

    anom = csv(
        ed,
        "anomaly_summary.csv",
    )

    tar = csv(
        ed,
        "target_analysis.csv",
    )

    cat = csv(
        ed,
        "categorical_summary.csv",
    )

    dt = csv(
        ed,
        "datetime_summary.csv",
    )

    # --------------------------------------------------------
    # Findings
    # --------------------------------------------------------

    findings = (
        quality(m)
        + correlations(corr)
        + anomalies(anom)
        + targets(tar)
        + categorical(cat)
    )

    # --------------------------------------------------------
    # ROBUST ROUTE RESOLUTION
    # --------------------------------------------------------

    route_name = normalize_route(route)

    analysis_family = normalize_analysis_family(
        route,
        route_name,
    )

    # Safety normalization:
    # Never allow a dictionary/list to become the displayed
    # route name.
    if not isinstance(route_name, str):
        route_name = "GENERAL_ANALYTICS"

    if not isinstance(analysis_family, str):
        analysis_family = "general_analytics"

    # --------------------------------------------------------
    # Temporal signal
    # --------------------------------------------------------

    temporal = len(dt) > 0

    attention = sum(
        f.get("severity") == "ATTENTION"
        for f in findings
    )

    # --------------------------------------------------------
    # Governance
    # --------------------------------------------------------

    governance = {
        "governance_version": ENGINE_VERSION,
        "calculations_authority": (
            "ADIS Python execution engine"
        ),
        "llm_may_calculate": False,
        "llm_may_explain": True,
        "causal_claims_allowed": False,
        "anomaly_flags_are_fraud_labels": False,
        "prediction_requires_model_validation": True,
        "prediction_temporal_signal_detected": temporal,
        "dataset_adaptive": True,
        "human_review_recommended": bool(attention),
    }

    # --------------------------------------------------------
    # Executive summary
    # --------------------------------------------------------

    executive = {
        "run_id": a.run_id,
        "generated_at": now_iso(),

        "route": route_name,

        "analysis_family": analysis_family,

        "dataset": {
            "rows": m["rows"],
            "columns": m["columns"],
            "missing_cells": m["missing_cells"],
            "duplicate_rows": m["duplicate_rows"],
        },

        "analysis": {
            "modules_executed": m["modules_executed"],
            "modules_passed": m["modules_passed"],
            "modules_failed": m["modules_failed"],
            "finding_count": len(findings),
            "attention_or_investigate": attention,
        },

        "headline": (
            "ADIS completed adaptive analysis "
            "and generated grounded intelligence."
            if not attention
            else
            f"ADIS completed adaptive analysis "
            f"and identified {attention} finding(s) "
            f"requiring attention or investigation."
        ),
    }

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    report = {
        "engine": (
            "ADIS Dynamic Final Intelligence Engine"
        ),

        "engine_version": ENGINE_VERSION,

        "run_id": a.run_id,

        "generated_at": now_iso(),

        "status": "COMPLETE",

        "route": route_name,

        "analysis_family": analysis_family,

        "source_artifacts": {
            "execution_report": str(ep),
            "schema_report": (
                a.schema_report
                if a.schema_report
                else None
            ),
            "route_report": (
                a.route_report
                if a.route_report
                else None
            ),
        },

        "dataset_profile": {
            "rows": m["rows"],
            "columns": m["columns"],
            "missing_cells": m["missing_cells"],
            "duplicate_rows": m["duplicate_rows"],
            "schema_fields": (
                len(schema.get("columns", []))
                if isinstance(
                    schema.get("columns"),
                    list,
                )
                else None
            ),
        },

        "findings": findings,

        "limitations": [
            "Statistical association does not establish causation.",
            "Anomaly flags indicate unusual observations and are not fraud or error labels.",
            "Target candidates do not establish predictive performance.",
            "Prediction should only be reported after validated model evaluation.",
            "Interpretations are grounded in artifacts produced by the execution engine.",
        ],

        "governance": governance,
    }

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {
        "run_id": a.run_id,
        "route": route_name,
        "analysis_family": analysis_family,
        "finding_count": len(findings),
        "attention_or_investigate": attention,
        "prediction_temporal_signal_detected": temporal,
        "governance_status": (
            "HUMAN_REVIEW_RECOMMENDED"
            if attention
            else "STANDARD_REVIEW"
        ),
    }

    # --------------------------------------------------------
    # Write outputs
    # --------------------------------------------------------

    pd.DataFrame(
        findings
    ).to_csv(
        od / "findings.csv",
        index=False,
    )

    pd.DataFrame(
        [summary]
    ).to_csv(
        od / "final_intelligence_summary.csv",
        index=False,
    )

    (od / "executive_summary.json").write_text(
        json.dumps(
            executive,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (od / "governance.json").write_text(
        json.dumps(
            governance,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (od / "final_intelligence_report.json").write_text(
        json.dumps(
            report,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print(
        "ADIS DYNAMIC FINAL INTELLIGENCE V2.0"
    )

    print(
        f"Run ID: {a.run_id}"
    )

    print(
        f"Route: {route_name}"
    )

    print(
        f"Analysis Family: {analysis_family}"
    )

    print(
        f"Findings: {len(findings)}"
    )

    print(
        f"Attention findings: {attention}"
    )

    print(
        "Prediction temporal signal: "
        + ("YES" if temporal else "NO")
    )

    print(
        "ADIS DYNAMIC FINAL INTELLIGENCE COMPLETE"
    )


if __name__ == "__main__":
    main()