"""
ADIS — Segment Risk Population Audit V1.0

Purpose
-------
Audit why the historical risk-scored seller population changed between
Segment Risk V1.2 and V1.3.

Expected question:
    Why did V1.2 have 1,737 risk-scored sellers while V1.3 has 2,000?

The audit:
1. Loads V1.2 and V1.3 risk-score outputs.
2. Compares seller populations.
3. Recomputes active business months directly from the featured dataset.
4. Tests the V1.3 eligibility rule: >= 3 active business months.
5. Identifies sellers added in V1.3 and sellers removed from V1.2.
6. Checks whether the difference is caused by:
   - seller ID/type normalization
   - business-period boundary
   - active-month calculation
   - minimum-history threshold
   - segmentation population
7. Produces an audit report and CSVs.

This is an audit only. It does not modify V1.2 or V1.3.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RISK_DIR = ROOT / "reports" / "segmentation_risk"
FEATURED_FILE = ROOT / "data" / "processed" / "featured_dataset.csv"
SEGMENT_FILE = ROOT / "reports" / "segmentation" / "seller_segments_v2.csv"

V12_FILE = RISK_DIR / "seller_risk_scores_v1_2.csv"
V13_FILE = RISK_DIR / "seller_risk_scores_v1_3.csv"

V12_REPORT = RISK_DIR / "segment_risk_report_v1_2.json"
V13_REPORT = RISK_DIR / "segment_risk_report_v1_3.json"

OUT_REPORT = RISK_DIR / "risk_population_audit_v1.json"
OUT_SUMMARY = RISK_DIR / "risk_population_audit_summary_v1.csv"
OUT_DETAIL = RISK_DIR / "risk_population_audit_detail_v1.csv"
OUT_ADDED = RISK_DIR / "risk_population_v1_3_added_sellers.csv"
OUT_REMOVED = RISK_DIR / "risk_population_v1_2_removed_sellers.csv"


def fail(msg):
    raise RuntimeError(msg)


def read_csv(path, name):
    if not path.exists():
        fail(f"Missing {name}: {path}")
    return pd.read_csv(path)


def read_json(path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def id_clean(s):
    return s.astype(str).str.strip()


def find_col(df, names):
    for x in names:
        if x in df.columns:
            return x
    return None


print("\nADIS SEGMENT RISK POPULATION AUDIT V1.0")
print("V1.2 vs V1.3 Population Difference Audit")
print("=" * 76)

v12 = read_csv(V12_FILE, "V1.2 risk scores")
v13 = read_csv(V13_FILE, "V1.3 risk scores")
featured = read_csv(FEATURED_FILE, "featured dataset")
segments = read_csv(SEGMENT_FILE, "segmentation")

for df, name in [(v12, "V1.2"), (v13, "V1.3"), (segments, "segmentation")]:
    if "seller_id" not in df.columns:
        fail(f"{name} does not contain seller_id")
    df["seller_id"] = id_clean(df["seller_id"])

date_col = find_col(
    featured,
    ["shipping_limit_date", "shipping_limit_datetime", "date"]
)
if date_col is None:
    fail("Could not identify historical date column.")

featured[date_col] = pd.to_datetime(featured[date_col], errors="coerce")

if featured[date_col].isna().any():
    fail("Featured dataset contains invalid dates.")

# V1.3's business-period boundary, taken directly from its console/report.
BUSINESS_END = pd.Timestamp("2018-12-09 13:24:27")
business = featured[featured[date_col] <= BUSINESS_END].copy()
business["month"] = business[date_col].dt.to_period("M").dt.to_timestamp()

# ---------------------------------------------------------------------
# POPULATION SETS
# ---------------------------------------------------------------------

A = set(v12["seller_id"])
B = set(v13["seller_id"])
S = set(segments["seller_id"])

only_v12 = A - B
only_v13 = B - A
intersection = A & B

print(f"\nV1.2 risk-scored sellers : {len(A):,}")
print(f"V1.3 risk-scored sellers : {len(B):,}")
print(f"Common sellers            : {len(intersection):,}")
print(f"Only V1.2                 : {len(only_v12):,}")
print(f"Only V1.3                 : {len(only_v13):,}")
print(f"Population difference     : {abs(len(B)-len(A)):,}")

# ---------------------------------------------------------------------
# RECOMPUTE ACTIVE MONTHS
# ---------------------------------------------------------------------

active_months = (
    business.groupby("seller_id")["month"]
    .nunique()
    .rename("active_months")
)

recalc = pd.DataFrame({"seller_id": sorted(S)})
recalc["active_months_recomputed"] = (
    recalc["seller_id"].map(active_months).fillna(0).astype(int)
)

recalc["eligible_ge_3_months"] = (
    recalc["active_months_recomputed"] >= 3
)

recalc["in_v12"] = recalc["seller_id"].isin(A)
recalc["in_v13"] = recalc["seller_id"].isin(B)

# ---------------------------------------------------------------------
# INVESTIGATE ADDED / REMOVED SELLERS
# ---------------------------------------------------------------------

detail = recalc.copy()

# Pull V1.2/V1.3 active-month values where available.
if "active_months" in v12.columns:
    x = v12[["seller_id", "active_months"]].drop_duplicates("seller_id")
    x = x.rename(columns={"active_months": "v12_active_months"})
    detail = detail.merge(x, on="seller_id", how="left")
else:
    detail["v12_active_months"] = np.nan

if "active_months" in v13.columns:
    x = v13[["seller_id", "active_months"]].drop_duplicates("seller_id")
    x = x.rename(columns={"active_months": "v13_active_months"})
    detail = detail.merge(x, on="seller_id", how="left")
else:
    detail["v13_active_months"] = np.nan

detail["active_month_difference_v13_minus_recalc"] = (
    detail["v13_active_months"] - detail["active_months_recomputed"]
)

detail["population_group"] = np.select(
    [
        detail["in_v12"] & detail["in_v13"],
        detail["in_v12"] & ~detail["in_v13"],
        ~detail["in_v12"] & detail["in_v13"],
        ~detail["in_v12"] & ~detail["in_v13"],
    ],
    [
        "COMMON",
        "V12_ONLY",
        "V13_ONLY",
        "NEITHER",
    ],
    default="UNKNOWN",
)

added = detail[detail["population_group"] == "V13_ONLY"].copy()
removed = detail[detail["population_group"] == "V12_ONLY"].copy()

# ---------------------------------------------------------------------
# DIAGNOSTIC TESTS
# ---------------------------------------------------------------------

# Test 1: Does V1.3 exactly equal the independent >=3-month rule?
v13_expected = set(
    detail.loc[detail["eligible_ge_3_months"], "seller_id"]
)

v13_matches_recomputed_rule = v13_expected == B

# Test 2: Does V1.2 exactly equal >=3-month rule?
v12_matches_recomputed_rule = v13_expected == A

# Test 3: Does V1.3 active_months column agree with recomputation?
v13_active_column_matches = True
if "active_months" in v13.columns:
    check = detail[detail["in_v13"]]
    v13_active_column_matches = bool(
        (check["active_month_difference_v13_minus_recalc"].fillna(0) == 0).all()
    )

# Test 4: Does V1.2 active_months agree with recomputation?
v12_active_column_matches = True
if "active_months" in v12.columns:
    v12check = detail[detail["in_v12"]].copy()
    v12_active_column_matches = bool(
        (
            v12check["v12_active_months"]
            - v12check["active_months_recomputed"]
        ).fillna(0).eq(0).all()
    )

# Test 5: segmentation population is stable.
segment_population_matches = (
    len(S) == 3095
)

# Test 6: V1.3 risk population is subset of segmentation.
v13_subset_segmentation = B <= S

# Test 7: V1.2 risk population is subset of segmentation.
v12_subset_segmentation = A <= S

# ---------------------------------------------------------------------
# DIAGNOSE
# ---------------------------------------------------------------------

diagnosis = []

if v13_matches_recomputed_rule and not v12_matches_recomputed_rule:
    diagnosis.append(
        "V1.3 matches the current >=3 active-month eligibility rule, "
        "while V1.2 does not. The population difference therefore comes "
        "from V1.2 using a different historical eligibility calculation "
        "or a different historical-period rule."
    )

if not v13_matches_recomputed_rule:
    diagnosis.append(
        "V1.3 does NOT exactly reproduce the independent >=3 active-month "
        "rule. Inspect V1.3 active-month logic before freezing the engine."
    )

if v12_matches_recomputed_rule and v13_matches_recomputed_rule:
    diagnosis.append(
        "Both versions match the same >=3 active-month rule. The population "
        "difference is therefore not explained by the current eligibility "
        "rule and requires inspection of input snapshots or seller IDs."
    )

if v13_active_column_matches:
    diagnosis.append(
        "V1.3's reported active_months values agree with an independent "
        "recalculation from featured_dataset.csv."
    )
else:
    diagnosis.append(
        "V1.3 active_months values do not fully agree with independent "
        "recalculation."
    )

if v12_active_column_matches:
    diagnosis.append(
        "V1.2's reported active_months values agree with an independent "
        "recalculation."
    )
else:
    diagnosis.append(
        "V1.2 active_months values do not fully agree with independent "
        "recalculation, indicating a methodology/input difference."
    )

# Analyze the newly added sellers.
added_buckets = (
    added["active_months_recomputed"]
    .value_counts()
    .sort_index()
    .to_dict()
)

removed_buckets = (
    removed["active_months_recomputed"]
    .value_counts()
    .sort_index()
    .to_dict()
)

# ---------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------

summary = [
    ("v1_2_risk_scored", len(A)),
    ("v1_3_risk_scored", len(B)),
    ("common_sellers", len(intersection)),
    ("v1_2_only", len(only_v12)),
    ("v1_3_only", len(only_v13)),
    ("population_difference", abs(len(B) - len(A))),
    ("segmented_sellers", len(S)),
    ("business_rows", len(business)),
    ("business_start", str(business[date_col].min())),
    ("business_end", str(business[date_col].max())),
    ("v1_3_matches_ge_3_month_rule", v13_matches_recomputed_rule),
    ("v1_2_matches_ge_3_month_rule", v12_matches_recomputed_rule),
    ("v1_3_active_months_column_matches_recalc", v13_active_column_matches),
    ("v1_2_active_months_column_matches_recalc", v12_active_column_matches),
    ("v1_3_subset_of_segmentation", v13_subset_segmentation),
    ("v1_2_subset_of_segmentation", v12_subset_segmentation),
    ("v1_3_only_min_active_months", int(added["active_months_recomputed"].min()) if len(added) else None),
    ("v1_3_only_max_active_months", int(added["active_months_recomputed"].max()) if len(added) else None),
]

summary_df = pd.DataFrame(summary, columns=["metric", "value"])

# ---------------------------------------------------------------------
# REPORT
# ---------------------------------------------------------------------

report = {
    "engine": "ADIS Segment Risk Population Audit",
    "version": "1.0",
    "question": "Why did V1.2 have 1,737 risk-scored sellers while V1.3 has 2,000?",
    "population": {
        "v1_2": len(A),
        "v1_3": len(B),
        "common": len(intersection),
        "v1_2_only": len(only_v12),
        "v1_3_only": len(only_v13),
        "difference": abs(len(B) - len(A)),
        "segmentation": len(S),
    },
    "independent_recalculation": {
        "business_end": str(BUSINESS_END),
        "minimum_active_months": 3,
        "v1_3_matches_rule": v13_matches_recomputed_rule,
        "v1_2_matches_rule": v12_matches_recomputed_rule,
        "v1_3_active_months_matches": v13_active_column_matches,
        "v1_2_active_months_matches": v12_active_column_matches,
    },
    "diagnosis": diagnosis,
    "v1_3_only_active_month_distribution": {
        str(k): int(v) for k, v in added_buckets.items()
    },
    "v1_2_only_active_month_distribution": {
        str(k): int(v) for k, v in removed_buckets.items()
    },
    "files": {
        "v1_2_risk": str(V12_FILE),
        "v1_3_risk": str(V13_FILE),
        "featured": str(FEATURED_FILE),
        "segmentation": str(SEGMENT_FILE),
    },
}

# ---------------------------------------------------------------------
# WRITE
# ---------------------------------------------------------------------

detail.to_csv(OUT_DETAIL, index=False)
added.to_csv(OUT_ADDED, index=False)
removed.to_csv(OUT_REMOVED, index=False)
summary_df.to_csv(OUT_SUMMARY, index=False)

OUT_REPORT.write_text(
    json.dumps(report, indent=2, default=str),
    encoding="utf-8",
)

# ---------------------------------------------------------------------
# CONSOLE
# ---------------------------------------------------------------------

print("\n" + "=" * 76)
print("POPULATION COMPARISON")
print("=" * 76)
print(f"V1.2 risk-scored sellers : {len(A):,}")
print(f"V1.3 risk-scored sellers : {len(B):,}")
print(f"Common sellers           : {len(intersection):,}")
print(f"V1.2 only                : {len(only_v12):,}")
print(f"V1.3 only                : {len(only_v13):,}")
print(f"Difference               : {abs(len(B)-len(A)):,}")

print("\n" + "=" * 76)
print("INDEPENDENT ELIGIBILITY AUDIT")
print("=" * 76)
print(f"V1.3 matches >=3 month rule : {v13_matches_recomputed_rule}")
print(f"V1.2 matches >=3 month rule : {v12_matches_recomputed_rule}")
print(f"V1.3 active months verified  : {v13_active_column_matches}")
print(f"V1.2 active months verified  : {v12_active_column_matches}")

print("\n" + "=" * 76)
print("V1.3-ONLY SELLERS")
print("=" * 76)
if len(added):
    print(f"Count : {len(added):,}")
    print("Active-month distribution:")
    for k, v in added_buckets.items():
        print(f"  {int(k):>3} months : {int(v):,} sellers")
else:
    print("None")

print("\n" + "=" * 76)
print("DIAGNOSIS")
print("=" * 76)
for i, item in enumerate(diagnosis, 1):
    print(f"{i}. {item}")

print("\nOUTPUTS")
print("=" * 76)
print(OUT_REPORT)
print(OUT_SUMMARY)
print(OUT_DETAIL)
print(OUT_ADDED)
print(OUT_REMOVED)
