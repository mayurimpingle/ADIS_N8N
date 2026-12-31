
"""
ADIS — Execution Context Builder V1.0

This small adapter converts the router output into the exact paths needed
by the Adaptive Analysis Execution Engine. Useful for n8n Execute Command.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--route-report", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--schema-report", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    route = json.loads(Path(a.route_report).read_text(encoding="utf-8"))
    payload = {
        "run_id": a.run_id,
        "input": a.input,
        "schema_report": a.schema_report,
        "route_report": a.route_report,
        "route_name": route.get("route", {}).get("route_name"),
        "analysis_family": route.get("route", {}).get("analysis_family"),
        "recommended_engines": route.get("route", {}).get("recommended_engines", []),
        "status": "READY_FOR_EXECUTION",
    }
    Path(a.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("ADIS EXECUTION CONTEXT READY")
    print(json.dumps(payload, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
