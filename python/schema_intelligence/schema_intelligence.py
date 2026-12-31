
"""
ADIS — Schema Intelligence Engine V1.1
Date-aware semantic schema profiling for arbitrary CSV/XLSX datasets.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "processed" / "ingested_dataset.csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "schema_intelligence"

ID_NAME_RE = re.compile(
    r"(^id$|_id$|^id_|identifier|uuid|guid|code$|_code$|number$|_number$)",
    re.I,
)
DATE_NAME_RE = re.compile(
    r"(date|time|timestamp|datetime|year|month|day|dob|created|updated|"
    r"occurred|incident|accident|arrival|departure|start|end)",
    re.I,
)
TARGET_NAME_RE = re.compile(
    r"(target|label|outcome|response|result|class|category|status|"
    r"severity|risk|score|churn|fraud|default|accident|survived|"
    r"cancelled|canceled|approved|converted)",
    re.I,
)

DATE_FORMAT_HINTS = (
    "%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%d/%m/%Y", "%m/%d/%Y",
    "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S",
)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(DEFAULT_INPUT))
    p.add_argument("--run-id", default="ADIS-MANUAL")
    p.add_argument("--output-dir", default=str(REPORT_DIR))
    return p.parse_args()

def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Input dataset does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, low_memory=False)
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type '{suffix}'. Use CSV/XLSX/XLSM/XLS.")

def safe_json_value(value):
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value

def clean_column_names(df):
    result = df.copy()
    result.columns = [
        str(c).strip() if str(c).strip() else f"unnamed_{i}"
        for i, c in enumerate(result.columns)
    ]
    return result

def _date_parse_attempt(sample, fmt=None):
    try:
        parsed = pd.to_datetime(
            sample, errors="coerce", format=fmt,
            dayfirst=False, utc=False
        )
        return float(parsed.notna().mean()), parsed
    except Exception:
        return 0.0, pd.Series(index=sample.index, dtype="datetime64[ns]")

def detect_datetime_series(series, column_name):
    non_null = series.dropna()
    name_signal = bool(DATE_NAME_RE.search(str(column_name)))

    if len(non_null) == 0:
        return {
            "is_datetime_candidate": name_signal,
            "parse_rate": 0.0,
            "confidence": "LOW" if name_signal else "NONE",
            "detection_method": "name_only" if name_signal else "none",
            "min_date": None,
            "max_date": None,
        }

    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(non_null, errors="coerce")
        return {
            "is_datetime_candidate": True,
            "parse_rate": 1.0,
            "confidence": "HIGH",
            "detection_method": "native_datetime_dtype",
            "min_date": parsed.min().isoformat() if parsed.notna().any() else None,
            "max_date": parsed.max().isoformat() if parsed.notna().any() else None,
        }

    # Numeric year columns are temporal only when they look like years.
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(non_null, errors="coerce")
        if len(vals) and float(vals.between(1900, 2100).mean()) >= 0.90:
            return {
                "is_datetime_candidate": True,
                "parse_rate": 1.0,
                "confidence": "HIGH",
                "detection_method": "numeric_year_pattern",
                "min_date": f"{int(vals.min())}-01-01",
                "max_date": f"{int(vals.max())}-01-01",
            }
        return {
            "is_datetime_candidate": False,
            "parse_rate": 0.0,
            "confidence": "NONE",
            "detection_method": "numeric_non_date",
            "min_date": None,
            "max_date": None,
        }

    sample = non_null.astype(str).head(5000).str.strip()
    best_rate, best_parsed, best_method = 0.0, None, None

    # Mixed-format parser.
    rate, parsed = _date_parse_attempt(sample, "mixed")
    if rate > best_rate:
        best_rate, best_parsed, best_method = rate, parsed, "mixed_datetime_parse"

    # Explicit formats for common ambiguous formats.
    for fmt in DATE_FORMAT_HINTS:
        rate, parsed = _date_parse_attempt(sample, fmt)
        if rate > best_rate:
            best_rate, best_parsed, best_method = rate, parsed, f"format:{fmt}"

    # Excel serial dates: only consider if numeric-like strings and name suggests date.
    if name_signal:
        numeric = pd.to_numeric(sample, errors="coerce")
        serial_mask = numeric.between(20000, 60000)
        if float(serial_mask.mean()) >= 0.85:
            parsed = pd.to_datetime(
                numeric, unit="D", origin="1899-12-30", errors="coerce"
            )
            rate = float(parsed.notna().mean())
            if rate > best_rate:
                best_rate, best_parsed, best_method = rate, parsed, "excel_serial_date"

    # A date-looking name gets a lower threshold, but not a free pass.
    threshold = 0.75 if name_signal else 0.90
    candidate = best_rate >= threshold

    # Guard against accidental parsing of ordinary short numeric/category strings.
    if candidate and best_parsed is not None and best_parsed.notna().any():
        years = best_parsed.dt.year
        plausible_year_rate = float(years.between(1900, 2100).mean())
        candidate = plausible_year_rate >= 0.95

    confidence = (
        "HIGH" if best_rate >= 0.95
        else "MEDIUM" if best_rate >= threshold
        else "LOW" if name_signal and best_rate >= 0.50
        else "NONE"
    )

    min_date = max_date = None
    if best_parsed is not None and best_parsed.notna().any():
        min_date = best_parsed.min().isoformat()
        max_date = best_parsed.max().isoformat()

    return {
        "is_datetime_candidate": bool(candidate),
        "parse_rate": round(best_rate, 4),
        "confidence": confidence,
        "detection_method": best_method or ("name_only" if name_signal else "none"),
        "min_date": min_date,
        "max_date": max_date,
    }

def infer_role(column_name, series, unique_count, row_count, dt):
    reasons = []
    name = str(column_name)
    missing_rate = float(series.isna().mean())
    unique_ratio = unique_count / row_count if row_count else 0.0

    if dt["is_datetime_candidate"]:
        return "datetime", [dt["detection_method"], f"confidence-{dt['confidence'].lower()}"]

    if ID_NAME_RE.search(name):
        reasons.append("identifier-like-name")
        if unique_ratio >= 0.90:
            return "identifier", reasons + ["high-cardinality"]

    if unique_count <= 1:
        return "constant", ["single-unique-value"]

    if pd.api.types.is_bool_dtype(series):
        return "boolean", ["boolean-dtype"]

    if pd.api.types.is_numeric_dtype(series):
        if ID_NAME_RE.search(name) and unique_ratio >= 0.50:
            return "identifier", reasons + ["numeric-identifier-pattern"]
        if unique_count <= min(20, max(5, int(row_count * 0.05))):
            return "categorical_numeric", reasons + ["low-cardinality-numeric"]
        return "numeric", reasons

    if isinstance(series.dtype, pd.CategoricalDtype):
        reasons.append("categorical-dtype")

    if unique_ratio >= 0.95:
        return "identifier_candidate", reasons + ["very-high-cardinality"]
    if unique_count <= min(50, max(10, int(row_count * 0.20))):
        return "categorical", reasons + ["low-cardinality"]
    if missing_rate >= 0.95:
        return "sparse_text_or_feature", reasons + ["very-high-missingness"]
    return "text", reasons

def column_profile(column_name, series, row_count):
    missing_count = int(series.isna().sum())
    missing_rate = missing_count / row_count if row_count else 0.0
    non_null = series.dropna()
    unique_count = int(series.nunique(dropna=True))
    unique_ratio = unique_count / row_count if row_count else 0.0
    dt = detect_datetime_series(series, column_name)
    role, role_reasons = infer_role(
        column_name, series, unique_count, row_count, dt
    )

    result = {
        "column": str(column_name),
        "pandas_dtype": str(series.dtype),
        "inferred_role": role,
        "role_reasons": role_reasons,
        "rows": row_count,
        "non_null": int(series.notna().sum()),
        "missing_count": missing_count,
        "missing_rate": round(missing_rate, 6),
        "unique_count": unique_count,
        "unique_ratio": round(unique_ratio, 6),
        "datetime": dt,
        "sample_values": [safe_json_value(v) for v in non_null.head(5).tolist()],
    }
    if pd.api.types.is_numeric_dtype(series):
        result["numeric"] = {
            "min": safe_json_value(series.min()),
            "max": safe_json_value(series.max()),
            "mean": safe_json_value(series.mean()),
            "median": safe_json_value(series.median()),
            "std": safe_json_value(series.std()),
            "zero_count": int((series == 0).sum()),
            "negative_count": int((series < 0).sum()),
        }
    if role in {"categorical","categorical_numeric","boolean","identifier","identifier_candidate"}:
        result["top_values"] = [
            {"value": safe_json_value(i), "count": int(c)}
            for i, c in series.value_counts(dropna=True).head(10).items()
        ]
    return result

def detect_target_candidates(profiles, row_count):
    candidates = []
    for p in profiles:
        role, column = p["inferred_role"], p["column"]
        unique_count, missing_rate = p["unique_count"], p["missing_rate"]
        score, reasons = 0.0, []
        if TARGET_NAME_RE.search(column):
            score += 0.45; reasons.append("target-like-column-name")
        if role in {"categorical","categorical_numeric","boolean"}:
            score += 0.30; reasons.append("classification-compatible-role")
        if role == "numeric":
            score += 0.15; reasons.append("numeric-outcome-compatible")
        if 2 <= unique_count <= min(30, max(2, int(row_count * 0.20))):
            score += 0.20; reasons.append("reasonable-cardinality")
        if missing_rate > 0.50:
            score -= 0.30; reasons.append("high-missingness-penalty")
        if role in {"identifier","identifier_candidate","datetime"}:
            score -= 0.60 if role != "datetime" else 0.25
            reasons.append(f"{role}-penalty")
        score = max(0.0, min(1.0, score))
        if score >= 0.35:
            candidates.append({
                "column": column, "score": round(score,4), "role": role,
                "unique_count": unique_count, "missing_rate": round(missing_rate,6),
                "reasons": reasons
            })
    return sorted(candidates, key=lambda x: (-x["score"], x["column"]))

def determine_dataset_profile(df, profiles, targets):
    roles = pd.Series([p["inferred_role"] for p in profiles])
    numeric_count = int(roles.isin(["numeric","categorical_numeric"]).sum())
    categorical_count = int(roles.isin(["categorical","categorical_numeric","boolean"]).sum())
    datetime_count = int((roles == "datetime").sum())
    identifier_count = int(roles.isin(["identifier","identifier_candidate"]).sum())
    text_count = int(roles.isin(["text","sparse_text_or_feature"]).sum())

    if targets:
        top = targets[0]
        if top["role"] in {"categorical","categorical_numeric","boolean"}:
            family = "supervised_classification_candidate"
        elif top["role"] == "numeric":
            family = "supervised_regression_candidate"
        else:
            family = "general_analytics"
    elif datetime_count and numeric_count:
        family = "temporal_numeric"
    elif numeric_count >= 2:
        family = "numeric_analytics"
    elif categorical_count:
        family = "categorical_analytics"
    else:
        family = "general_analytics"

    opportunities = []
    if numeric_count >= 2: opportunities.append("numeric_relationship_analysis")
    if categorical_count and numeric_count: opportunities.append("group_comparison_analysis")
    if datetime_count: opportunities.append("time_trend_analysis")
    if targets: opportunities.append("target_based_analysis")
    if identifier_count: opportunities.append("entity_level_analysis")
    if text_count: opportunities.append("text_or_sparse_feature_review")

    return {
        "analysis_family": family, "row_count": len(df), "column_count": len(df.columns),
        "numeric_columns": numeric_count, "categorical_columns": categorical_count,
        "datetime_columns": datetime_count, "identifier_columns": identifier_count,
        "text_or_sparse_columns": text_count, "target_candidates": targets[:10],
        "analytical_opportunities": opportunities,
    }

def quality_summary(df):
    cells = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())
    return {
        "missing_cells": missing,
        "missing_rate_overall": round(missing/cells if cells else 0, 6),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_rate": round(float(df.duplicated().mean()) if len(df) else 0, 6),
        "all_null_columns": int(df.isna().all().sum()),
        "constant_columns": int(sum(df[c].nunique(dropna=False) <= 1 for c in df.columns)),
    }

def build_report(run_id, input_path, df, profiles):
    targets = detect_target_candidates(profiles, len(df))
    profile = determine_dataset_profile(df, profiles, targets)
    return {
        "schema_intelligence_version": "V1.1",
        "run_id": run_id,
        "status": "SUCCESS",
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "path": str(input_path), "file_name": input_path.name,
            "extension": input_path.suffix.lower(), "size_bytes": input_path.stat().st_size
        },
        "dataset": {"rows": len(df), "columns": len(df.columns),
                    "column_names": [str(c) for c in df.columns]},
        "quality": quality_summary(df),
        "role_summary": {
            "numeric_columns": [p["column"] for p in profiles if p["inferred_role"] in {"numeric","categorical_numeric"}],
            "categorical_columns": [p["column"] for p in profiles if p["inferred_role"] in {"categorical","categorical_numeric","boolean"}],
            "datetime_columns": [p["column"] for p in profiles if p["inferred_role"] == "datetime"],
            "identifier_columns": [p["column"] for p in profiles if p["inferred_role"] in {"identifier","identifier_candidate"}],
        },
        "dataset_profile": profile,
        "target_candidates": targets[:10],
        "high_missing_columns": [
            {"column": p["column"], "missing_rate": p["missing_rate"]}
            for p in profiles if p["missing_rate"] >= 0.30
        ],
        "columns": profiles,
    }

def write_summary(report, output_dir):
    rows = []
    for p in report["columns"]:
        dt = p["datetime"]
        rows.append({
            "column": p["column"], "dtype": p["pandas_dtype"],
            "inferred_role": p["inferred_role"], "missing_rate": p["missing_rate"],
            "unique_count": p["unique_count"], "unique_ratio": p["unique_ratio"],
            "datetime_parse_rate": p["datetime_parse_rate"] if "datetime_parse_rate" in p else dt["parse_rate"],
            "datetime_confidence": dt["confidence"],
            "datetime_method": dt["detection_method"],
            "datetime_min": dt["min_date"], "datetime_max": dt["max_date"],
        })
    path = output_dir / f"schema_summary_{report['run_id']}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path

def main():
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        input_path = Path(args.input).expanduser()
        if not input_path.is_absolute(): input_path = PROJECT_ROOT / input_path
        input_path = input_path.resolve()
        print("ADIS SCHEMA INTELLIGENCE ENGINE V1.1")
        print("="*60)
        print(f"Run ID: {args.run_id}")
        print(f"Input:  {input_path}")
        df = clean_column_names(load_dataset(input_path))
        if df.empty: raise ValueError("Input dataset contains zero rows.")
        profiles = [column_profile(c, df[c], len(df)) for c in df.columns]
        report = build_report(args.run_id, input_path, df, profiles)
        report_path = output_dir / f"schema_intelligence_{args.run_id}.json"
        report_path.write_text(json.dumps(report, indent=2, default=safe_json_value), encoding="utf-8")
        summary_path = write_summary(report, output_dir)
        prof = report["dataset_profile"]
        print("-"*60)
        print(f"Rows:                  {len(df):,}")
        print(f"Columns:               {len(df.columns):,}")
        print(f"Missing cells:         {report['quality']['missing_cells']:,}")
        print(f"Duplicate rows:        {report['quality']['duplicate_rows']:,}")
        print(f"Numeric columns:       {prof['numeric_columns']:,}")
        print(f"Categorical columns:   {prof['categorical_columns']:,}")
        print(f"Datetime columns:      {prof['datetime_columns']:,}")
        print(f"Identifier columns:    {prof['identifier_columns']:,}")
        print(f"Target candidates:     {len(report['target_candidates']):,}")
        print(f"Analysis family:       {prof['analysis_family']}")
        print(f"JSON report:           {report_path}")
        print(f"CSV summary:           {summary_path}")
        print("ADIS SCHEMA INTELLIGENCE COMPLETE")
        return 0
    except Exception as exc:
        error_path = output_dir / f"schema_intelligence_error_{args.run_id}.json"
        error_path.write_text(json.dumps({
            "schema_intelligence_version":"V1.1","run_id":args.run_id,
            "status":"FAILED","error_type":type(exc).__name__,"error":str(exc),
            "timestamp":datetime.now(timezone.utc).isoformat()
        }, indent=2), encoding="utf-8")
        print(f"ADIS SCHEMA INTELLIGENCE FAILED: {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
