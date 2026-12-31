"""
ADIS — Dynamic Data Ingestion Engine V2.0

Purpose
-------
Accept a user-uploaded CSV/XLSX file at runtime instead of relying on a
hard-coded dataset path.

This version is intentionally backward-compatible:
- CLI input path is supported.
- CSV and XLSX are supported.
- The ingested dataset is written to data/processed/ingested_dataset.csv.
- A run-specific manifest is written to reports/ingestion/.
- The existing sample dataset can still be used when --input is omitted.

Important
---------
This makes ingestion dynamic. Downstream ADIS engines are still schema-specific
to the current e-commerce/order-items project until the schema-adapter phase.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "sample"
    / "SQL Dataset - Neww.xlsx - Order Items.csv"
)

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "ingested_dataset.csv"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "ingestion"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ADIS dynamic runtime data ingestion"
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        default=None,
        help="Runtime path of uploaded CSV/XLSX dataset",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        default=str(DEFAULT_OUTPUT),
        help="Output CSV path",
    )
    parser.add_argument(
        "--run-id",
        dest="run_id",
        default="ADIS-MANUAL",
        help="ADIS run identifier",
    )
    return parser.parse_args()


def resolve_input_path(raw_path: str | None) -> Path:
    if not raw_path:
        return DEFAULT_INPUT

    path = Path(raw_path).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input dataset does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Input path is not a regular file: {path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(
        f"Unsupported file type '{suffix}'. "
        "ADIS ingestion currently supports CSV and Excel files."
    )


def build_manifest(
    *,
    run_id: str,
    input_path: Path,
    output_path: Path,
    df: pd.DataFrame,
) -> dict:
    numeric_columns = df.select_dtypes(include="number").columns.tolist()

    datetime_candidates = []
    for column in df.columns:
        name = str(column).lower()
        if any(token in name for token in ("date", "time", "timestamp")):
            datetime_candidates.append(str(column))

    return {
        "ingestion_version": "V2.0",
        "run_id": run_id,
        "status": "SUCCESS",
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "path": str(input_path),
            "file_name": input_path.name,
            "extension": input_path.suffix.lower(),
            "size_bytes": input_path.stat().st_size,
        },
        "output": {
            "path": str(output_path),
            "file_name": output_path.name,
        },
        "dataset": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": [str(c) for c in df.columns],
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "numeric_columns": numeric_columns,
            "datetime_candidate_columns": datetime_candidates,
        },
    }


def main() -> int:
    args = parse_args()

    try:
        input_path = resolve_input_path(args.input_path)
        output_path = Path(args.output_path).expanduser()

        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

        output_path = output_path.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_REPORT_DIR.mkdir(parents=True, exist_ok=True)

        print("ADIS DYNAMIC DATA INGESTION V2")
        print("=" * 60)
        print(f"Run ID: {args.run_id}")
        print(f"Input:  {input_path}")
        print(f"Output: {output_path}")

        df = load_dataset(input_path)

        if df.empty:
            raise ValueError("Input dataset contains zero rows.")

        # Normalize column labels only by trimming surrounding whitespace.
        # Do not rename business columns here.
        df.columns = [str(column).strip() for column in df.columns]

        df.to_csv(output_path, index=False)

        manifest = build_manifest(
            run_id=args.run_id,
            input_path=input_path,
            output_path=output_path,
            df=df,
        )

        manifest_path = (
            DEFAULT_REPORT_DIR
            / f"ingestion_manifest_{args.run_id}.json"
        )

        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        print("-" * 60)
        print(f"Rows:              {len(df):,}")
        print(f"Columns:           {len(df.columns):,}")
        print(f"Missing cells:     {int(df.isna().sum().sum()):,}")
        print(f"Duplicate rows:    {int(df.duplicated().sum()):,}")
        print(f"Output written:    {output_path}")
        print(f"Manifest written:  {manifest_path}")
        print("ADIS INGESTION COMPLETE")

        return 0

    except Exception as exc:
        error_payload = {
            "ingestion_version": "V2.0",
            "run_id": args.run_id,
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        DEFAULT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
        error_path = (
            DEFAULT_REPORT_DIR
            / f"ingestion_error_{args.run_id}.json"
        )
        error_path.write_text(
            json.dumps(error_payload, indent=2),
            encoding="utf-8",
        )

        print(f"ADIS INGESTION FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
