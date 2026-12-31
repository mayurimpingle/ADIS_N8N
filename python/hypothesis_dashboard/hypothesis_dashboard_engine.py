"""
ADIS Dynamic Hypothesis Dashboard Engine V1.0

Creates a compact, dataset-adaptive dashboard payload from:
- raw CSV/XLSX/XLSM/XLS
- ADIS hypothesis report
- ADIS schema report

Python calculates all metrics and chart data.
The browser only renders/filter-controls the supplied, grounded data.
"""

import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd


def load_table(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(p, low_memory=False)
    if ext in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(p)
    raise ValueError(f"Unsupported input format: {ext}")


def clean_name(x):
    return str(x).strip()


def json_safe(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if pd.isna(v):
        return None
    return v


def normalize_supported(f):
    status = str(f.get("status", f.get("support_status", ""))).upper()
    if "supported" in f and isinstance(f["supported"], bool):
        return f["supported"]
    if "practically_supported" in f and isinstance(f["practically_supported"], bool):
        return f["practically_supported"]
    if "significant" in f and isinstance(f["significant"], bool):
        return f["significant"]
    return status in {"SUPPORTED", "PRACTICALLY_SUPPORTED", "SIGNIFICANT", "PASS", "SUPPORTED_HYPOTHESIS"}


def load_findings(report):
    if isinstance(report, dict):
        for key in ("findings", "hypotheses", "results"):
            if isinstance(report.get(key), list):
                return report[key]
    return []


def effect_strength(e):
    try:
        a = abs(float(e))
    except Exception:
        return "UNKNOWN"
    if a >= .70: return "VERY LARGE"
    if a >= .50: return "LARGE"
    if a >= .30: return "MODERATE"
    if a >= .10: return "SMALL"
    return "NEGLIGIBLE"


def p_label(p):
    try:
        p=float(p)
    except Exception:
        return "N/A"
    if p < 0.001: return "<0.001"
    return f"{p:.4f}"


def chart_for_finding(df, f, max_points=1200):
    variables = f.get("variables") or []
    if len(variables) < 2:
        return None
    x, y = clean_name(variables[0]), clean_name(variables[1])
    if x not in df.columns or y not in df.columns:
        return None

    a, b = df[x], df[y]
    x_num, y_num = pd.api.types.is_numeric_dtype(a), pd.api.types.is_numeric_dtype(b)

    # numeric -> categorical target
    if x_num and not y_num:
        tmp = pd.DataFrame({"x": pd.to_numeric(a, errors="coerce"), "group": b.astype("string")}).dropna()
        g = tmp.groupby("group", dropna=False)["x"].agg(["mean","median","count"]).reset_index()
        return {
            "type":"bar",
            "x":x, "y":y,
            "title": f"{x} by {y}",
            "labels":[json_safe(v) for v in g["group"]],
            "values":[json_safe(v) for v in g["mean"]],
            "counts":[json_safe(v) for v in g["count"]],
            "metric":"mean"
        }

    # categorical -> numeric
    if not x_num and y_num:
        tmp = pd.DataFrame({"group": a.astype("string"), "y": pd.to_numeric(b, errors="coerce")}).dropna()
        g = tmp.groupby("group", dropna=False)["y"].agg(["mean","median","count"]).reset_index()
        g = g.sort_values("mean", ascending=False).head(20)
        return {
            "type":"bar",
            "x":x, "y":y,
            "title": f"{y} by {x}",
            "labels":[json_safe(v) for v in g["group"]],
            "values":[json_safe(v) for v in g["mean"]],
            "counts":[json_safe(v) for v in g["count"]],
            "metric":"mean"
        }

    # categorical -> categorical
    if not x_num and not y_num:
        tmp = pd.DataFrame({"x":a.astype("string"), "y":b.astype("string")}).dropna()
        ct = pd.crosstab(tmp["x"], tmp["y"], normalize="index") * 100
        ct = ct.head(20)
        return {
            "type":"stacked_bar",
            "x":x, "y":y,
            "title": f"{y} distribution by {x}",
            "labels":[json_safe(v) for v in ct.index],
            "series":[
                {"name":clean_name(c), "values":[json_safe(v) for v in ct[c].values]}
                for c in ct.columns
            ],
            "metric":"percent"
        }

    # numeric -> numeric
    tmp = pd.DataFrame({"x":pd.to_numeric(a,errors="coerce"),"y":pd.to_numeric(b,errors="coerce")}).dropna()
    if len(tmp) > max_points:
        tmp = tmp.sample(max_points, random_state=42)
    return {
        "type":"scatter",
        "x":x, "y":y,
        "title": f"{y} vs {x}",
        "points":[
            {"x":json_safe(r.x), "y":json_safe(r.y)}
            for r in tmp.itertuples(index=False)
        ]
    }


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--hypothesis-report", required=True)
    ap.add_argument("--schema-report", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--output-dir", default=None)
    args=ap.parse_args()

    df=load_table(args.input)
    with open(args.hypothesis_report, encoding="utf-8") as fh:
        hreport=json.load(fh)
    with open(args.schema_report, encoding="utf-8") as fh:
        sreport=json.load(fh)

    findings=load_findings(hreport)
    supported=[f for f in findings if normalize_supported(f)]

    # Pick slicers from schema, preferring low-cardinality categorical fields.
    columns = sreport.get("columns", []) if isinstance(sreport, dict) else []
    candidates=[]
    for c in columns:
        if not isinstance(c, dict): continue
        name=clean_name(c.get("name", c.get("column","")))
        role=str(c.get("role","")).lower()
        unique=c.get("unique_count", c.get("n_unique", 999999))
        if name in df.columns and ("categorical" in role or role in {"boolean"}):
            try: u=int(unique)
            except: u=df[name].nunique(dropna=True)
            if 2 <= u <= 30:
                candidates.append((u,name))
    if not candidates:
        for c in df.select_dtypes(include=["object","category","bool"]).columns:
            u=df[c].nunique(dropna=True)
            if 2 <= u <= 20:
                candidates.append((u,clean_name(c)))
    candidates=sorted(set(candidates))[:6]
    slicer_names=[n for _,n in candidates]

    chart_data=[]
    for f in supported:
        ch=chart_for_finding(df,f)
        if ch:
            chart_data.append({
                "hypothesis_id": f.get("hypothesis_id", f.get("id")),
                "statement": f.get("statement",""),
                "test": f.get("test",""),
                "p_value": json_safe(f.get("p_value")),
                "effect_size": json_safe(f.get("effect_size")),
                "effect_strength": f.get("effect_strength") or effect_strength(f.get("effect_size")),
                "chart": ch
            })

    # Compact rows for client-side slicers. Only columns needed for filters/charts.
    used=set(slicer_names)
    for f in supported:
        for v in f.get("variables",[]) or []:
            if v in df.columns: used.add(v)
    used=[c for c in used if c in df.columns]
    # Avoid shipping enormous data. For >25k rows, dashboard charts are still server-calculated;
    # the compact sample powers interactive slicers in the browser.
    display_df=df[used].copy() if used else pd.DataFrame()
    row_cap=25000
    sampled=False
    if len(display_df)>row_cap:
        display_df=display_df.sample(row_cap, random_state=42)
        sampled=True
    display_rows=[]
    if not display_df.empty:
        display_rows=[
            {clean_name(k):json_safe(v) for k,v in r.items()}
            for r in display_df.to_dict(orient="records")
        ]

    effects=[]
    for f in supported:
        try: e=float(f.get("effect_size"))
        except: continue
        effects.append(e)

    payload={
        "dashboard_version":"V1.0",
        "run_id":args.run_id,
        "rows":int(len(df)),
        "columns":int(len(df.columns)),
        "supported_hypotheses":len(supported),
        "hypotheses_generated":len(findings),
        "practical_support_rate": round((len(supported)/len(findings)*100) if findings else 0,2),
        "kpis":{
            "dataset_rows":int(len(df)),
            "dataset_columns":int(len(df.columns)),
            "hypotheses_generated":int(len(findings)),
            "supported_hypotheses":int(len(supported)),
            "average_effect_size":round(float(np.mean(np.abs(effects))),4) if effects else None,
            "max_effect_size":round(float(np.max(np.abs(effects))),4) if effects else None
        },
        "slicers":[
            {"field":n,"options":[json_safe(v) for v in sorted(df[n].dropna().astype(str).unique())[:50]]}
            for n in slicer_names
        ],
        "supported_findings":supported,
        "charts":chart_data,
        "filter_rows":display_rows,
        "filter_rows_sampled":sampled,
        "filter_row_count":len(display_rows)
    }

    out=Path(args.output_dir or f"reports/hypothesis_dashboard/{args.run_id}")
    out.mkdir(parents=True,exist_ok=True)
    report_path=out/"hypothesis_dashboard_report.json"
    report_path.write_text(json.dumps(payload,indent=2,default=str),encoding="utf-8")
    (out/"hypothesis_dashboard_summary.json").write_text(
        json.dumps(payload["kpis"],indent=2),encoding="utf-8"
    )

    print("ADIS HYPOTHESIS DASHBOARD ENGINE V1.0")
    print(f"Run ID: {args.run_id}")
    print(f"Rows: {len(df)}")
    print(f"Hypotheses generated: {len(findings)}")
    print(f"Supported hypotheses: {len(supported)}")
    print(f"Charts generated: {len(chart_data)}")
    print("ADIS HYPOTHESIS DASHBOARD COMPLETE")
    print("ADIS_HYPOTHESIS_DASHBOARD_JSON="+json.dumps(payload,separators=(",",":")))


if __name__=="__main__":
    main()
