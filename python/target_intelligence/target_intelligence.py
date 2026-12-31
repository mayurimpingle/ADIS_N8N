import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd


ID_HINTS = ("id", "code", "key", "number", "no", "uuid")
TARGET_HINTS = ("target", "label", "class", "severity", "outcome", "result",
                "status", "category", "type", "grade", "risk", "response")


def load_table(path):
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_columns(schema):
    cols = schema.get("columns", [])
    if isinstance(cols, dict):
        cols = list(cols.values())
    out = []
    for c in cols:
        if isinstance(c, str):
            out.append({"name": c})
        elif isinstance(c, dict):
            out.append(c)
    return out


def schema_candidates(schema):
    raw = schema.get("target_candidates", [])
    if isinstance(raw, dict):
        raw = raw.get("candidates", raw.get("items", []))
    names = []
    for x in raw if isinstance(raw, list) else []:
        if isinstance(x, str):
            names.append(x)
        elif isinstance(x, dict):
            n = x.get("name") or x.get("column") or x.get("column_name")
            if n:
                names.append(n)
    return list(dict.fromkeys(names))


def col_role(c):
    return str(c.get("role") or c.get("type") or "").lower()


def candidate_score(df, meta):
    name = str(meta.get("name") or "")
    s = pd.Series(df[name])
    n = len(s)
    nonnull = int(s.notna().sum())
    nunique = int(s.nunique(dropna=True))
    unique_ratio = nunique / max(nonnull, 1)
    missing_rate = 1 - nonnull / max(n, 1)
    role = col_role(meta)

    score = 0.0
    reasons = []

    if nonnull == 0:
        return -999, ["all values missing"], {}
    if nunique < 2:
        return -999, ["constant / single class"], {}

    if "identifier" in role or unique_ratio > 0.98:
        score -= 60
        reasons.append("identifier-like / near-unique")
    elif unique_ratio < 0.05:
        score += 20
        reasons.append("compact class structure")
    elif unique_ratio < 0.20:
        score += 10

    if 2 <= nunique <= 20:
        score += 40
        reasons.append(f"{nunique} classes")
    elif 21 <= nunique <= 50:
        score += 10
        reasons.append(f"{nunique} classes")
    elif nunique > 50:
        score -= min(30, (nunique - 50) * 0.25)
        reasons.append(f"{nunique} distinct values")

    if missing_rate <= 0.05:
        score += 10
    else:
        score -= min(20, missing_rate * 100)

    lname = name.lower()
    if any(h in lname for h in TARGET_HINTS):
        score += 20
        reasons.append("target-semantic name")
    if any(h in lname.split("_") for h in ID_HINTS):
        score -= 15
        reasons.append("identifier semantic hint")

    # Binary / low-cardinality targets are particularly suitable.
    if nunique == 2:
        score += 15
        reasons.append("binary classification candidate")

    # Numeric continuous-looking columns are weaker classification targets.
    if pd.api.types.is_numeric_dtype(s) and nunique > 20:
        score -= 15
        reasons.append("numeric high-cardinality target")

    return score, reasons, {
        "non_null": nonnull,
        "missing_rate": missing_rate,
        "unique_count": nunique,
        "unique_ratio": unique_ratio,
        "dtype": str(s.dtype),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--schema-report", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--target", default=None)
    args = ap.parse_args()

    df = load_table(args.input)
    schema = load_json(args.schema_report)
    outdir = Path(args.output_dir or Path("reports") / "target_intelligence" / args.run_id)
    outdir.mkdir(parents=True, exist_ok=True)

    cols = {str(c.get("name")): c for c in flatten_columns(schema) if c.get("name")}
    candidates = schema_candidates(schema)

    # If the schema engine did not provide candidates, construct a safe fallback.
    if not candidates:
        for name in df.columns:
            s = df[name]
            nunique = s.nunique(dropna=True)
            if 2 <= nunique <= min(20, max(2, int(len(df) * 0.25))):
                candidates.append(name)

    if args.target:
        candidates = [args.target]

    rows = []
    for name in candidates:
        if name not in df.columns:
            continue
        score, reasons, stats = candidate_score(df, cols.get(name, {"name": name}))
        rows.append({
            "column": name,
            "score": round(float(score), 4),
            "eligible": bool(score > 0),
            "reasons": "; ".join(reasons),
            **stats,
        })

    ranking = pd.DataFrame(rows).sort_values(["eligible", "score"], ascending=[False, False]) if rows else pd.DataFrame()

    selected = None
    selection_reason = "No suitable classification target was identified."
    if not ranking.empty:
        eligible = ranking[ranking["eligible"]]
        if args.target:
            if args.target in set(ranking["column"]):
                selected = args.target
                selection_reason = "Explicit target supplied by caller."
        elif not eligible.empty:
            selected = str(eligible.iloc[0]["column"])
            selection_reason = "Highest-scoring eligible target under explicit target-selection rules."

    report = {
        "engine": "ADIS Target Intelligence V1.0",
        "run_id": args.run_id,
        "problem_type": "CLASSIFICATION",
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "candidate_count": int(len(ranking)),
        "selected_target": selected,
        "selection_reason": selection_reason,
        "human_review_recommended": selected is None,
        "candidates": ranking.to_dict(orient="records") if not ranking.empty else [],
        "governance": {
            "llm_may_select_target": False,
            "target_selection_authority": "ADIS Python target-intelligence engine",
            "manual_target_override_supported": True,
            "identifier_like_targets_rejected": True,
            "constant_targets_rejected": True,
        },
    }

    with open(outdir / "target_intelligence_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    ranking.to_csv(outdir / "target_candidates.csv", index=False)

    print("ADIS TARGET INTELLIGENCE V1.0")
    print("=" * 60)
    print(f"Run ID: {args.run_id}")
    print(f"Rows: {len(df)}")
    print(f"Candidate targets evaluated: {len(ranking)}")
    print(f"Selected target: {selected or 'NONE'}")
    print(f"Human review: {'YES' if selected is None else 'NO'}")
    print("ADIS TARGET INTELLIGENCE COMPLETE")


if __name__ == "__main__":
    main()
