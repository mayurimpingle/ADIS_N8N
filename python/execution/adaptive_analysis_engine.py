
"""
ADIS — Adaptive Analysis Execution Engine V1.0

Purpose:
    Execute dataset-adaptive, schema-driven analysis after the Analysis Router.
    This engine is intentionally generic and does NOT reuse the old
    e-commerce-specific production engines.

Inputs:
    --input       path to ingested_dataset.csv (or CSV/XLSX)
    --schema-report
    --route-report
    --run-id
    --output-dir

Outputs:
    reports/execution/<run_id>/
        execution_manifest.json
        adaptive_analysis_report.json
        numeric_summary.csv
        categorical_summary.csv
        target_analysis.csv
        datetime_summary.csv
        correlations.csv
        anomaly_summary.csv
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "execution"


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--schema-report", required=True)
    p.add_argument("--route-report", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    return p.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Report not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def json_value(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    return v


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, default=json_value),
        encoding="utf-8"
    )


def module_status(name, started, status, rows=0, output=None, error=None):
    return {
        "module": name,
        "status": status,
        "duration_seconds": round(time.perf_counter() - started, 4),
        "rows_processed": int(rows),
        "output": str(output) if output else None,
        "error": error,
    }


def quality_analysis(df, out):
    started = time.perf_counter()
    result = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_rate": float(df.isna().mean().mean()),
        "duplicate_rows": int(df.duplicated().sum()),
        "constant_columns": int(sum(df[c].nunique(dropna=False) <= 1 for c in df.columns)),
        "all_null_columns": int(df.isna().all().sum()),
    }
    path = out / "quality_summary.json"
    write_json(path, result)
    return module_status("quality", started, "PASS", len(df), path), result


def numeric_analysis(df, out):
    started = time.perf_counter()
    numeric = df.select_dtypes(include=np.number)
    rows = []
    for c in numeric.columns:
        s = numeric[c]
        rows.append({
            "column": c,
            "count": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "unique": int(s.nunique(dropna=True)),
            "mean": json_value(s.mean()),
            "median": json_value(s.median()),
            "std": json_value(s.std()),
            "min": json_value(s.min()),
            "max": json_value(s.max()),
            "zero_count": int((s == 0).sum()),
            "negative_count": int((s < 0).sum()),
        })
    path = out / "numeric_summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return module_status("numeric_analysis", started, "PASS", len(df), path), {
        "numeric_columns": list(numeric.columns)
    }


def categorical_analysis(df, out):
    started = time.perf_counter()
    cat_cols = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    rows = []
    for c in cat_cols:
        s = df[c].dropna()
        vc = s.value_counts().head(10)
        rows.append({
            "column": c,
            "unique": int(s.nunique()),
            "missing": int(df[c].isna().sum()),
            "top_value": json_value(vc.index[0]) if len(vc) else None,
            "top_count": int(vc.iloc[0]) if len(vc) else 0,
            "top_share": float(vc.iloc[0] / len(s)) if len(vc) else 0,
        })
    path = out / "categorical_summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return module_status("categorical_analysis", started, "PASS", len(df), path), {
        "categorical_columns": cat_cols
    }


def datetime_analysis(df, schema, out):
    started = time.perf_counter()
    dt_cols = schema.get("role_summary", {}).get("datetime_columns", [])
    rows = []
    for c in dt_cols:
        if c not in df.columns:
            continue
        s = pd.to_datetime(df[c], errors="coerce")
        valid = s.dropna()
        if len(valid):
            rows.append({
                "column": c,
                "valid_dates": len(valid),
                "missing_or_unparsed": int(len(s) - len(valid)),
                "min_date": valid.min().isoformat(),
                "max_date": valid.max().isoformat(),
                "span_days": int((valid.max() - valid.min()).days),
                "unique_dates": int(valid.dt.date.nunique()),
            })
    path = out / "datetime_summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return module_status("datetime_analysis", started, "PASS", len(df), path), {
        "datetime_columns": dt_cols,
        "detected": bool(rows)
    }


def correlation_analysis(df, out):
    started = time.perf_counter()
    numeric = df.select_dtypes(include=np.number)
    rows = []
    if numeric.shape[1] >= 2:
        corr = numeric.corr(method="spearman")
        for i, a in enumerate(corr.columns):
            for b in corr.columns[i + 1:]:
                value = corr.loc[a, b]
                if pd.notna(value):
                    rows.append({
                        "column_a": a,
                        "column_b": b,
                        "spearman_correlation": float(value),
                        "absolute_correlation": abs(float(value)),
                    })
    rows.sort(key=lambda x: x["absolute_correlation"], reverse=True)
    path = out / "correlations.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return module_status("correlation_analysis", started, "PASS", len(df), path), {
        "strong_pairs": [
            r for r in rows if r["absolute_correlation"] >= 0.40
        ][:20]
    }


def target_analysis(df, route, out):
    started = time.perf_counter()
    candidates = route.get("route", {}).get("target_candidates", [])
    rows = []

    for candidate in candidates[:5]:
        c = candidate.get("column")
        if c not in df.columns:
            continue
        s = df[c]
        rows.append({
            "target": c,
            "role": candidate.get("role"),
            "score": candidate.get("score"),
            "unique_count": int(s.nunique(dropna=True)),
            "missing_count": int(s.isna().sum()),
            "missing_rate": float(s.isna().mean()),
            "cardinality_share": float(s.nunique(dropna=True) / len(df)) if len(df) else 0,
            "target_type": (
                "numeric"
                if pd.api.types.is_numeric_dtype(s)
                else "categorical"
            ),
        })

    path = out / "target_analysis.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return module_status("target_analysis", started, "PASS", len(df), path), {
        "targets_reviewed": [r["target"] for r in rows]
    }


def anomaly_analysis(df, out):
    started = time.perf_counter()
    numeric = df.select_dtypes(include=np.number)
    rows = []

    for c in numeric.columns:
        s = numeric[c].dropna()
        if len(s) < 8 or s.nunique() < 4:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((s < low) | (s > high)).sum())
        rows.append({
            "column": c,
            "q1": json_value(q1),
            "q3": json_value(q3),
            "lower_bound": json_value(low),
            "upper_bound": json_value(high),
            "outlier_count": count,
            "outlier_rate": float(count / len(s)),
        })

    rows.sort(key=lambda x: x["outlier_rate"], reverse=True)
    path = out / "anomaly_summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return module_status("anomaly_analysis", started, "PASS", len(df), path), {
        "columns_with_outliers": sum(r["outlier_count"] > 0 for r in rows),
        "top_anomaly_signals": rows[:10]
    }


def main():
    a = args()
    run_started = time.perf_counter()
    out = Path(a.output_dir).resolve() / a.run_id
    out.mkdir(parents=True, exist_ok=True)

    print("ADIS ADAPTIVE ANALYSIS EXECUTION ENGINE V1.0")
    print("=" * 60)
    print(f"Run ID: {a.run_id}")

    try:
        df = load_data(Path(a.input).resolve())
        schema = load_json(Path(a.schema_report).resolve())
        route = load_json(Path(a.route_report).resolve())

        family = route.get("route", {}).get("route_name", "GENERAL_ANALYTICS")
        recommended = route.get("route", {}).get("recommended_engines", [])

        modules = []
        artifacts = {}
        quality, q = quality_analysis(df, out)
        modules.append(quality)
        artifacts["quality"] = q

        if "numeric" in str(family).lower() or df.select_dtypes(include=np.number).shape[1]:
            status, result = numeric_analysis(df, out)
            modules.append(status)
            artifacts["numeric"] = result

        status, result = categorical_analysis(df, out)
        modules.append(status)
        artifacts["categorical"] = result

        status, result = datetime_analysis(df, schema, out)
        modules.append(status)
        artifacts["datetime"] = result

        if df.select_dtypes(include=np.number).shape[1] >= 2:
            status, result = correlation_analysis(df, out)
            modules.append(status)
            artifacts["correlations"] = result

        if route.get("route", {}).get("target_candidates"):
            status, result = target_analysis(df, route, out)
            modules.append(status)
            artifacts["target"] = result

        if df.select_dtypes(include=np.number).shape[1] >= 1:
            status, result = anomaly_analysis(df, out)
            modules.append(status)
            artifacts["anomalies"] = result

        failed = [m for m in modules if m["status"] != "PASS"]

        report = {
            "execution_engine_version": "V1.0",
            "run_id": a.run_id,
            "status": "SUCCESS" if not failed else "PARTIAL_FAILURE",
            "executed_at": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "rows": len(df),
                "columns": len(df.columns),
            },
            "route": {
                "route_name": family,
                "analysis_family": route.get("route", {}).get("analysis_family"),
                "recommended_engines": recommended,
            },
            "modules": modules,
            "artifacts": artifacts,
            "governance": {
                "dataset_adaptive": True,
                "ecommerce_specific_modules_used": False,
                "llm_calculations_used": False,
                "calculations_engine_owned": True,
            },
            "duration_seconds": round(time.perf_counter() - run_started, 4),
        }

        report_path = out / "adaptive_analysis_report.json"
        manifest_path = out / "execution_manifest.json"
        write_json(report_path, report)
        write_json(manifest_path, {
            "run_id": a.run_id,
            "status": report["status"],
            "route_name": family,
            "module_count": len(modules),
            "passed_modules": sum(m["status"] == "PASS" for m in modules),
            "failed_modules": len(failed),
            "report": str(report_path),
            "output_directory": str(out),
        })

        print("-" * 60)
        print(f"Rows:                  {len(df):,}")
        print(f"Columns:               {len(df.columns):,}")
        print(f"Route:                 {family}")
        print(f"Modules executed:      {len(modules)}")
        print(f"Modules passed:        {len(modules) - len(failed)}")
        print(f"Modules failed:        {len(failed)}")
        print(f"Output directory:      {out}")
        print(f"Execution manifest:    {manifest_path}")
        print(f"Analysis report:       {report_path}")
        print("ADIS ADAPTIVE ANALYSIS EXECUTION COMPLETE")
        return 0 if not failed else 2

    except Exception as exc:
        error = {
            "execution_engine_version": "V1.0",
            "run_id": a.run_id,
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failed_at": datetime.now(timezone.utc).isoformat(),
        }
        path = out / "execution_error.json"
        write_json(path, error)
        print(f"ADIS EXECUTION ENGINE FAILED: {exc}")
        print(f"Error report: {path}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
