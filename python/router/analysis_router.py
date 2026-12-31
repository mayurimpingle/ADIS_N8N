
"""
ADIS — Analysis Router V1.0

Consumes Schema Intelligence V1.1 JSON and selects the appropriate
analysis family. It only routes; it does not execute analysis engines.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "analysis_router"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--schema-report", required=True)
    p.add_argument("--run-id", default=None)
    p.add_argument("--output-dir", default=str(DEFAULT_REPORT_DIR))
    return p.parse_args()

def route(report):
    profile = report["dataset_profile"]
    targets = report.get("target_candidates", [])
    family = profile.get("analysis_family", "general_analytics")
    datetime_columns = report.get("role_summary", {}).get("datetime_columns", [])
    numeric = profile.get("numeric_columns", 0)
    categorical = profile.get("categorical_columns", 0)
    identifiers = profile.get("identifier_columns", 0)
    rows = profile.get("row_count", 0)

    if family == "supervised_classification_candidate":
        route_name = "CLASSIFICATION"
        reason = "A target-like categorical/boolean column was detected."
        engines = ["profiling", "quality", "cleaning", "features", "eda",
                   "kpi", "hypothesis", "anomaly", "root_cause",
                   "critic", "segmentation", "decision", "explanation"]
    elif family == "supervised_regression_candidate":
        route_name = "REGRESSION"
        reason = "A target-like numeric outcome was detected."
        engines = ["profiling", "quality", "cleaning", "features", "eda",
                   "kpi", "hypothesis", "anomaly", "root_cause",
                   "critic", "prediction", "decision", "explanation"]
    elif datetime_columns and numeric:
        route_name = "TEMPORAL_ANALYTICS"
        reason = "Datetime and numeric measures were detected."
        engines = ["profiling", "quality", "cleaning", "features", "eda",
                   "kpi", "hypothesis", "anomaly", "root_cause",
                   "critic", "prediction", "decision", "explanation"]
    elif numeric >= 2 and categorical >= 1:
        route_name = "GENERAL_BUSINESS_ANALYTICS"
        reason = "Multiple numeric measures and categorical dimensions were detected."
        engines = ["profiling", "quality", "cleaning", "features", "eda",
                   "kpi", "hypothesis", "anomaly", "root_cause",
                   "critic", "segmentation", "decision", "explanation"]
    elif numeric >= 2:
        route_name = "NUMERIC_ANALYTICS"
        reason = "Multiple numeric measures were detected."
        engines = ["profiling", "quality", "cleaning", "eda", "kpi",
                   "hypothesis", "anomaly", "critic", "explanation"]
    elif categorical >= 1:
        route_name = "CATEGORICAL_ANALYTICS"
        reason = "Categorical dimensions were detected."
        engines = ["profiling", "quality", "cleaning", "eda", "kpi",
                   "hypothesis", "critic", "explanation"]
    else:
        route_name = "GENERAL_ANALYTICS"
        reason = "No specialized analytical family met the routing criteria."
        engines = ["profiling", "quality", "cleaning", "eda", "kpi",
                   "critic", "explanation"]

    # Safety: prediction is not allowed unless a real temporal signal exists.
    if "prediction" in engines and not datetime_columns:
        engines.remove("prediction")

    return {
        "router_version": "V1.0",
        "status": "ROUTED",
        "routed_at": datetime.now(timezone.utc).isoformat(),
        "run_id": report.get("run_id"),
        "input": report.get("input"),
        "dataset": {
            "rows": rows,
            "columns": profile.get("column_count"),
            "numeric_columns": numeric,
            "categorical_columns": categorical,
            "datetime_columns": datetime_columns,
            "identifier_columns": identifiers,
        },
        "route": {
            "route_name": route_name,
            "analysis_family": family,
            "reason": reason,
            "recommended_engines": engines,
            "target_candidates": targets[:5],
            "temporal_available": bool(datetime_columns),
        },
        "governance": {
            "llm_may_explain": True,
            "llm_may_calculate": False,
            "execution_requires_engine": True,
            "prediction_requires_temporal_signal": True,
        },
    }

def main():
    args = parse_args()
    report_path = Path(args.schema_report).expanduser().resolve()
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    result = route(report)
    run_id = args.run_id or report.get("run_id", "ADIS-MANUAL")
    result["run_id"] = run_id
    path = out / f"analysis_route_{run_id}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("ADIS ANALYSIS ROUTER V1.0")
    print("="*60)
    print(f"Run ID:              {run_id}")
    print(f"Route:               {result['route']['route_name']}")
    print(f"Analysis family:     {result['route']['analysis_family']}")
    print(f"Temporal available:  {result['route']['temporal_available']}")
    print(f"Target candidates:   {len(result['route']['target_candidates'])}")
    print("Recommended engines:")
    for e in result["route"]["recommended_engines"]:
        print(f"  - {e}")
    print(f"Route report:        {path}")
    print("ADIS ANALYSIS ROUTER COMPLETE")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
