"""
ADIS - Autonomous Root Cause Analysis Engine
VERSION 2.0

Purpose
-------
Identify INDEPENDENT factors associated with confirmed anomalies
detected by ADIS Anomaly Engine V3.

IMPORTANT ANALYTICAL RULE
-------------------------
Variables directly used by V3 anomaly detection are excluded from
root-cause analysis to avoid circular reasoning / leakage.

Excluded:
    price
    freight_value
    total_item_value
    freight_percentage
    freight_to_price_ratio
    price_segment
    freight_segment

Included:
    seller activity
    order structure
    month
    quarter
    day of week
    weekday/weekend
    year
    seller-level concentration

Tests:
    Chi-square + Cramer's V
    Mann-Whitney U + rank-biserial correlation
    Benjamini-Hochberg FDR

Outputs:
    root_cause_report_v2.json
    root_cause_summary_v2.csv
    root_cause_segments_v2.csv
    root_cause_sellers_v2.csv
    root_cause_time_v2.csv
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from scipy.stats import (
    chi2_contingency,
    mannwhitneyu
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
)

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "featured_dataset.csv"
)

ANOMALY_PATH = (
    BASE_DIR
    / "reports"
    / "anomalies"
    / "anomaly_records_v3.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "root_cause"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

JSON_PATH = (
    OUTPUT_DIR
    / "root_cause_report_v2.json"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "root_cause_summary_v2.csv"
)

SEGMENT_PATH = (
    OUTPUT_DIR
    / "root_cause_segments_v2.csv"
)

SELLER_PATH = (
    OUTPUT_DIR
    / "root_cause_sellers_v2.csv"
)

TIME_PATH = (
    OUTPUT_DIR
    / "root_cause_time_v2.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

P_VALUE_THRESHOLD = 0.05

MIN_EFFECT_SIZE = 0.10

MIN_SELLER_RECORDS = 10

MIN_TIME_RECORDS = 100


# ============================================================
# HELPERS
# ============================================================

def safe_float(value):

    if pd.isna(value):
        return None

    return float(value)


def p_text(value):

    if value is None:
        return "N/A"

    if value == 0 or value < 1e-300:
        return "<1e-300"

    return f"{value:.6g}"


def effect_interpretation(effect):

    value = abs(float(effect))

    if value >= 0.50:
        return "Large association"

    if value >= 0.30:
        return "Moderate association"

    if value >= 0.10:
        return "Small association"

    return "Negligible association"


# ============================================================
# BENJAMINI-HOCHBERG FDR
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    n = len(p_values)

    if n == 0:
        return np.array([])

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted = (
        sorted_p
        * n
        / np.arange(
            1,
            n + 1
        )
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(
        adjusted,
        0,
        1
    )

    result = np.empty(n)

    result[order] = adjusted

    return result


# ============================================================
# RANK-BISERIAL EFFECT
# ============================================================

def rank_biserial(
    statistic,
    n1,
    n2
):

    if n1 == 0 or n2 == 0:
        return 0.0

    return (
        (2 * statistic)
        / (n1 * n2)
    ) - 1


# ============================================================
# CATEGORICAL ANALYSIS
# ============================================================

def categorical_analysis(
    df,
    feature
):

    working = df[
        [
            feature,
            "_anomaly_flag"
        ]
    ].dropna()

    if working.empty:
        return None

    contingency = pd.crosstab(
        working[feature],
        working["_anomaly_flag"]
    )

    if contingency.shape[0] < 2:
        return None

    if contingency.shape[1] < 2:
        return None

    chi2, p_value, _, _ = (
        chi2_contingency(
            contingency
        )
    )

    n = contingency.values.sum()

    rows, columns = contingency.shape

    denominator = min(
        rows - 1,
        columns - 1
    )

    if denominator <= 0:
        effect = 0.0
    else:
        effect = np.sqrt(
            (chi2 / n)
            / denominator
        )

    rates = (
        working
        .groupby(
            feature,
            dropna=False
        )["_anomaly_flag"]
        .agg(
            records="count",
            anomaly_count="sum",
            anomaly_rate="mean"
        )
        .reset_index()
    )

    rates["feature"] = feature
    rates["effect_size"] = effect
    rates["p_value"] = p_value
    rates["test"] = (
        "Chi-square + Cramer's V"
    )

    return {
        "feature": feature,
        "type": "categorical",
        "test": (
            "Chi-square + Cramer's V"
        ),
        "statistic": float(chi2),
        "p_value": safe_float(
            p_value
        ),
        "effect_size": float(
            effect
        ),
        "effect_interpretation":
            effect_interpretation(
                effect
            ),
        "sample_size": int(n),
        "segments": rates
    }


# ============================================================
# NUMERIC ANALYSIS
# ============================================================

def numeric_analysis(
    df,
    feature
):

    working = df[
        [
            feature,
            "_anomaly_flag"
        ]
    ].dropna()

    normal = working.loc[
        working["_anomaly_flag"] == 0,
        feature
    ]

    anomaly = working.loc[
        working["_anomaly_flag"] == 1,
        feature
    ]

    if len(normal) < 2:
        return None

    if len(anomaly) < 2:
        return None

    statistic, p_value = (
        mannwhitneyu(
            anomaly,
            normal,
            alternative="two-sided"
        )
    )

    effect = rank_biserial(
        statistic,
        len(anomaly),
        len(normal)
    )

    normal_median = (
        normal.median()
    )

    anomaly_median = (
        anomaly.median()
    )

    return {
        "feature": feature,
        "type": "numeric",
        "test": (
            "Mann-Whitney U + "
            "rank-biserial correlation"
        ),
        "statistic": float(
            statistic
        ),
        "p_value": safe_float(
            p_value
        ),
        "effect_size": float(
            effect
        ),
        "effect_interpretation":
            effect_interpretation(
                effect
            ),
        "sample_size": int(
            len(working)
        ),
        "normal_count": int(
            len(normal)
        ),
        "anomaly_count": int(
            len(anomaly)
        ),
        "normal_median": safe_float(
            normal_median
        ),
        "anomaly_median": safe_float(
            anomaly_median
        ),
        "median_difference": safe_float(
            anomaly_median
            - normal_median
        )
    }


# ============================================================
# SELLER ANALYSIS
# ============================================================

def seller_analysis(df):

    seller = (
        df.groupby("seller_id")
        .agg(
            records=(
                "seller_id",
                "size"
            ),
            anomaly_count=(
                "_anomaly_flag",
                "sum"
            ),
            average_items_per_order=(
                "items_per_order",
                "mean"
            )
        )
        .reset_index()
    )

    seller["anomaly_rate"] = (
        seller["anomaly_count"]
        / seller["records"]
    )

    seller = seller[
        seller["records"]
        >= MIN_SELLER_RECORDS
    ].copy()

    if seller.empty:
        return seller

    global_rate = (
        df["_anomaly_flag"].mean()
    )

    seller["rate_lift_vs_global"] = (
        seller["anomaly_rate"]
        / global_rate
    )

    seller["above_global_rate"] = (
        seller["anomaly_rate"]
        > global_rate
    )

    seller = seller.sort_values(
        [
            "anomaly_rate",
            "anomaly_count"
        ],
        ascending=[
            False,
            False
        ]
    )

    return seller


# ============================================================
# TIME ANALYSIS
# ============================================================

def time_analysis(df):

    working = df.copy()

    working[
        "shipping_limit_date"
    ] = pd.to_datetime(
        working[
            "shipping_limit_date"
        ],
        errors="coerce"
    )

    working["year_month"] = (
        working[
            "shipping_limit_date"
        ]
        .dt
        .to_period("M")
        .astype(str)
    )

    result = (
        working
        .groupby("year_month")
        .agg(
            records=(
                "_anomaly_flag",
                "size"
            ),
            anomaly_count=(
                "_anomaly_flag",
                "sum"
            )
        )
        .reset_index()
    )

    result["anomaly_rate"] = (
        result["anomaly_count"]
        / result["records"]
    )

    result["eligible"] = (
        result["records"]
        >= MIN_TIME_RECORDS
    )

    return result.sort_values(
        "year_month"
    )


# ============================================================
# MAIN ENGINE
# ============================================================

def run_engine():

    print("=" * 100)

    print(
        "        ADIS INDEPENDENT ROOT CAUSE ANALYSIS ENGINE"
    )

    print(
        "                              VERSION 2.0"
    )

    print("=" * 100)

    print()

    # --------------------------------------------------------
    # LOAD FEATURED DATASET
    # --------------------------------------------------------

    print(
        "Loading featured dataset..."
    )

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n{DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False
    )

    print(
        f"Dataset loaded: "
        f"{len(df):,} rows x "
        f"{len(df.columns)} columns"
    )

    # --------------------------------------------------------
    # LOAD V3 ANOMALIES
    # --------------------------------------------------------

    print()

    print(
        "Loading V3 confirmed anomalies..."
    )

    if not ANOMALY_PATH.exists():

        raise FileNotFoundError(
            f"V3 anomaly file not found:\n"
            f"{ANOMALY_PATH}"
        )

    anomalies = pd.read_csv(
        ANOMALY_PATH,
        low_memory=False
    )

    print(
        f"V3 confirmed anomalies loaded: "
        f"{len(anomalies):,}"
    )

    # --------------------------------------------------------
    # CREATE ANOMALY FLAG
    # --------------------------------------------------------

    required_keys = [
        "order_id",
        "order_item_id"
    ]

    for column in required_keys:

        if column not in anomalies.columns:

            raise ValueError(
                f"Missing {column} in "
                "V3 anomaly file."
            )

        if column not in df.columns:

            raise ValueError(
                f"Missing {column} in "
                "featured dataset."
            )

    anomaly_keys = set(
        zip(
            anomalies[
                "order_id"
            ].astype(str),

            anomalies[
                "order_item_id"
            ].astype(str)
        )
    )

    df["_anomaly_flag"] = [
        int(
            (
                str(order_id),
                str(item_id)
            ) in anomaly_keys
        )
        for order_id, item_id
        in zip(
            df["order_id"],
            df["order_item_id"]
        )
    ]

    confirmed_anomalies = int(
        df["_anomaly_flag"].sum()
    )

    global_anomaly_rate = (
        confirmed_anomalies
        / len(df)
    )

    print()

    print(
        f"Confirmed anomalies: "
        f"{confirmed_anomalies:,}"
    )

    print(
        f"Confirmed anomaly rate: "
        f"{global_anomaly_rate * 100:.2f}%"
    )

    # --------------------------------------------------------
    # LEAKAGE EXCLUSION
    # --------------------------------------------------------

    excluded_features = [
        "price",
        "freight_value",
        "total_item_value",
        "freight_percentage",
        "freight_to_price_ratio",
        "price_segment",
        "freight_segment"
    ]

    independent_features = [
        "seller_order_count",
        "items_per_order",
        "shipping_limit_month_name",
        "shipping_limit_quarter",
        "shipping_limit_day_name",
        "shipping_limit_is_weekend",
        "shipping_limit_year"
    ]

    print()

    print(
        "Leakage-control architecture:"
    )

    print()

    print(
        "Excluded anomaly-detection variables:"
    )

    for feature in excluded_features:

        print(
            f"  - {feature}"
        )

    print()

    print(
        "Independent variables analyzed:"
    )

    for feature in independent_features:

        print(
            f"  + {feature}"
        )

    # --------------------------------------------------------
    # RUN TESTS
    # --------------------------------------------------------

    findings = []

    segment_tables = []

    print()

    print(
        "Running independent categorical tests..."
    )

    categorical_features = [
        "shipping_limit_month_name",
        "shipping_limit_quarter",
        "shipping_limit_day_name",
        "shipping_limit_is_weekend",
        "shipping_limit_year"
    ]

    for feature in categorical_features:

        if feature not in df.columns:

            print(
                f"  SKIP: {feature}"
            )

            continue

        result = categorical_analysis(
            df,
            feature
        )

        if result is not None:

            findings.append(
                result
            )

            segment_tables.append(
                result["segments"]
            )

            print(
                f"  Tested: {feature}"
            )

    print()

    print(
        "Running independent numeric tests..."
    )

    numeric_features = [
        "seller_order_count",
        "items_per_order"
    ]

    for feature in numeric_features:

        if feature not in df.columns:

            print(
                f"  SKIP: {feature}"
            )

            continue

        result = numeric_analysis(
            df,
            feature
        )

        if result is not None:

            findings.append(
                result
            )

            print(
                f"  Tested: {feature}"
            )

    # --------------------------------------------------------
    # FDR CORRECTION
    # --------------------------------------------------------

    print()

    print(
        "Applying Benjamini-Hochberg FDR correction..."
    )

    p_values = [
        item["p_value"]
        for item in findings
    ]

    q_values = benjamini_hochberg(
        p_values
    )

    for item, q_value in zip(
        findings,
        q_values
    ):

        item["q_value"] = float(
            q_value
        )

        item["fdr_supported"] = (
            q_value
            < P_VALUE_THRESHOLD
        )

    # --------------------------------------------------------
    # MEANINGFUL FACTORS
    # --------------------------------------------------------

    meaningful = []

    for item in findings:

        effect = abs(
            item["effect_size"]
        )

        if (
            item["fdr_supported"]
            and effect >= MIN_EFFECT_SIZE
        ):

            meaningful.append(
                item
            )

    meaningful.sort(
        key=lambda item:
        abs(item["effect_size"]),
        reverse=True
    )

    # --------------------------------------------------------
    # SELLER ANALYSIS
    # --------------------------------------------------------

    print()

    print(
        "Running seller concentration analysis..."
    )

    seller_df = seller_analysis(
        df
    )

    # --------------------------------------------------------
    # TIME ANALYSIS
    # --------------------------------------------------------

    print()

    print(
        "Running time concentration analysis..."
    )

    time_df = time_analysis(
        df
    )

    eligible_time = time_df[
        time_df["eligible"]
    ].copy()

    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print()

    print("=" * 100)

    print(
        "                    V2 ROOT CAUSE RESULTS"
    )

    print("=" * 100)

    print()

    print(
        f"Total records: "
        f"{len(df):,}"
    )

    print(
        f"Confirmed anomalies: "
        f"{confirmed_anomalies:,}"
    )

    print(
        f"Confirmed anomaly rate: "
        f"{global_anomaly_rate * 100:.2f}%"
    )

    print()

    print(
        f"Independent factors tested: "
        f"{len(findings)}"
    )

    print(
        f"FDR-supported factors: "
        f"{sum(item['fdr_supported'] for item in findings)}"
    )

    print(
        f"Meaningful factors: "
        f"{len(meaningful)}"
    )

    print()

    print(
        "Meaningful independent factors:"
    )

    if not meaningful:

        print(
            "  No factor met both FDR and "
            "effect-size thresholds."
        )

    else:

        for index, item in enumerate(
            meaningful,
            start=1
        ):

            print(
                f"  {index}. "
                f"{item['feature']} "
                f"| effect="
                f"{item['effect_size']:.4f} "
                f"| p="
                f"{p_text(item['p_value'])} "
                f"| q="
                f"{p_text(item['q_value'])} "
                f"| "
                f"{item['effect_interpretation']}"
            )

    # --------------------------------------------------------
    # SELLER RESULTS
    # --------------------------------------------------------

    print()

    print(
        "Seller concentration:"
    )

    if seller_df.empty:

        print(
            "  No eligible sellers."
        )

    else:

        unusual_sellers = seller_df[
            seller_df["anomaly_rate"]
            >= 0.10
        ]

        high_lift_sellers = seller_df[
            seller_df[
                "rate_lift_vs_global"
            ] >= 2
        ]

        print(
            f"  Eligible sellers: "
            f"{len(seller_df):,}"
        )

        print(
            f"  Sellers with >=10% anomaly rate: "
            f"{len(unusual_sellers):,}"
        )

        print(
            f"  Sellers with >=2x global anomaly rate: "
            f"{len(high_lift_sellers):,}"
        )

    # --------------------------------------------------------
    # TIME RESULTS
    # --------------------------------------------------------

    print()

    print(
        "Time concentration:"
    )

    if eligible_time.empty:

        print(
            "  No month has enough records "
            "for stable comparison."
        )

    else:

        highest_index = (
            eligible_time[
                "anomaly_rate"
            ].idxmax()
        )

        highest_month = (
            eligible_time.loc[
                highest_index,
                "year_month"
            ]
        )

        highest_rate = (
            eligible_time.loc[
                highest_index,
                "anomaly_rate"
            ]
        )

        highest_records = (
            eligible_time.loc[
                highest_index,
                "records"
            ]
        )

        print(
            f"  Highest eligible month: "
            f"{highest_month}"
        )

        print(
            f"  Records: "
            f"{int(highest_records):,}"
        )

        print(
            f"  Anomaly rate: "
            f"{highest_rate * 100:.2f}%"
        )

    # --------------------------------------------------------
    # SEGMENT OUTPUT
    # --------------------------------------------------------

    if segment_tables:

        segment_output = pd.concat(
            segment_tables,
            ignore_index=True
        )

    else:

        segment_output = pd.DataFrame()

    segment_output.to_csv(
        SEGMENT_PATH,
        index=False
    )

    # --------------------------------------------------------
    # SELLER OUTPUT
    # --------------------------------------------------------

    seller_df.to_csv(
        SELLER_PATH,
        index=False
    )

    # --------------------------------------------------------
    # TIME OUTPUT
    # --------------------------------------------------------

    time_df.to_csv(
        TIME_PATH,
        index=False
    )

    # --------------------------------------------------------
    # STRUCTURED FINDINGS
    # --------------------------------------------------------

    structured_findings = []

    for item in meaningful:

        clean = {
            key: value
            for key, value
            in item.items()
            if key != "segments"
        }

        if item["type"] == "categorical":

            rates = (
                item["segments"]
                .copy()
                .sort_values(
                    "anomaly_rate",
                    ascending=False
                )
            )

            if not rates.empty:

                feature = item[
                    "feature"
                ]

                highest = rates.iloc[0]

                lowest = rates.iloc[-1]

                clean[
                    "highest_anomaly_segment"
                ] = str(
                    highest[feature]
                )

                clean[
                    "highest_anomaly_rate"
                ] = float(
                    highest[
                        "anomaly_rate"
                    ]
                )

                clean[
                    "highest_anomaly_count"
                ] = int(
                    highest[
                        "anomaly_count"
                    ]
                )

                clean[
                    "lowest_anomaly_segment"
                ] = str(
                    lowest[feature]
                )

                clean[
                    "lowest_anomaly_rate"
                ] = float(
                    lowest[
                        "anomaly_rate"
                    ]
                )

        clean[
            "interpretation"
        ] = (
            f"{item['feature']} is "
            f"independently associated "
            f"with anomaly status. "
            f"The observed effect is "
            f"{item['effect_interpretation'].lower()}. "
            f"This is not evidence of causation."
        )

        clean[
            "recommended_investigation"
        ] = (
            f"Investigate whether the "
            f"{item['feature']} relationship "
            f"reflects an operational process, "
            f"data-quality pattern, or another "
            f"confounding factor."
        )

        structured_findings.append(
            clean
        )

    # --------------------------------------------------------
    # SELLER HIGHLIGHTS
    # --------------------------------------------------------

    seller_highlights = []

    if not seller_df.empty:

        for _, row in seller_df.head(
            20
        ).iterrows():

            seller_highlights.append(
                {
                    "seller_id": str(
                        row["seller_id"]
                    ),
                    "records": int(
                        row["records"]
                    ),
                    "anomaly_count": int(
                        row["anomaly_count"]
                    ),
                    "anomaly_rate": float(
                        row["anomaly_rate"]
                    ),
                    "rate_lift_vs_global": float(
                        row[
                            "rate_lift_vs_global"
                        ]
                    ),
                    "above_global_rate": bool(
                        row[
                            "above_global_rate"
                        ]
                    )
                }
            )

    # --------------------------------------------------------
    # EXECUTIVE FINDINGS
    # --------------------------------------------------------

    executive_findings = []

    for item in structured_findings[:5]:

        executive_findings.append(
            {
                "factor": item[
                    "feature"
                ],
                "effect_size": item[
                    "effect_size"
                ],
                "effect_interpretation":
                    item[
                        "effect_interpretation"
                    ],
                "p_value": item[
                    "p_value"
                ],
                "q_value": item[
                    "q_value"
                ],
                "fdr_supported": item[
                    "fdr_supported"
                ],
                "interpretation":
                    item[
                        "interpretation"
                    ]
            }
        )

    # --------------------------------------------------------
    # BUILD REPORT
    # --------------------------------------------------------

    report = {

        "engine": (
            "ADIS Independent Root Cause "
            "Analysis Engine"
        ),

        "version": "2.0",

        "status": "READY",

        "methodology": {

            "purpose": (
                "Identify independent factors "
                "associated with confirmed V3 "
                "anomalies."
            ),

            "leakage_control": {

                "enabled": True,

                "excluded_variables":
                    excluded_features,

                "reason": (
                    "Excluded variables were "
                    "directly used by V3 anomaly "
                    "detection or mathematically "
                    "derived from those signals."
                )
            },

            "categorical_test":
                "Chi-square + Cramer's V",

            "numeric_test":
                "Mann-Whitney U + "
                "rank-biserial correlation",

            "multiple_testing":
                "Benjamini-Hochberg FDR",

            "p_value_threshold":
                P_VALUE_THRESHOLD,

            "minimum_effect_size":
                MIN_EFFECT_SIZE,

            "minimum_seller_records":
                MIN_SELLER_RECORDS,

            "minimum_month_records":
                MIN_TIME_RECORDS,

            "causality_warning": (
                "Association does not establish "
                "causality."
            )
        },

        "dataset": {

            "records": int(
                len(df)
            ),

            "confirmed_anomalies": int(
                confirmed_anomalies
            ),

            "confirmed_anomaly_rate":
                float(
                    global_anomaly_rate
                )
        },

        "testing": {

            "factors_tested": int(
                len(findings)
            ),

            "fdr_supported": int(
                sum(
                    item[
                        "fdr_supported"
                    ]
                    for item in findings
                )
            ),

            "meaningful_factors": int(
                len(meaningful)
            )
        },

        "meaningful_independent_factors":
            structured_findings,

        "seller_analysis": {

            "total_sellers": int(
                df[
                    "seller_id"
                ].nunique()
            ),

            "eligible_sellers": int(
                len(seller_df)
            ),

            "sellers_above_10pct_anomaly_rate":
                int(
                    (
                        seller_df[
                            "anomaly_rate"
                        ] >= 0.10
                    ).sum()
                )
                if not seller_df.empty
                else 0,

            "sellers_above_2x_global_rate":
                int(
                    (
                        seller_df[
                            "rate_lift_vs_global"
                        ] >= 2
                    ).sum()
                )
                if not seller_df.empty
                else 0,

            "highlights":
                seller_highlights
        },

        "time_analysis": {

            "months_total": int(
                len(time_df)
            ),

            "eligible_months": int(
                len(eligible_time)
            ),

            "highest_eligible_month": (
                str(
                    eligible_time.loc[
                        eligible_time[
                            "anomaly_rate"
                        ].idxmax(),
                        "year_month"
                    ]
                )
                if not eligible_time.empty
                else None
            ),

            "highest_eligible_month_rate": (
                float(
                    eligible_time[
                        "anomaly_rate"
                    ].max()
                )
                if not eligible_time.empty
                else None
            )
        },

        "executive_findings":
            executive_findings
    }

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    with open(
        JSON_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            default=str
        )

    # --------------------------------------------------------
    # SAVE SUMMARY CSV
    # --------------------------------------------------------

    summary_rows = []

    for item in findings:

        summary_rows.append(
            {
                "feature":
                    item["feature"],

                "type":
                    item["type"],

                "test":
                    item["test"],

                "effect_size":
                    item["effect_size"],

                "effect_interpretation":
                    item[
                        "effect_interpretation"
                    ],

                "p_value":
                    item["p_value"],

                "q_value":
                    item["q_value"],

                "fdr_supported":
                    item["fdr_supported"],

                "sample_size":
                    item["sample_size"]
            }
        )

    pd.DataFrame(
        summary_rows
    ).to_csv(
        SUMMARY_PATH,
        index=False
    )

    # --------------------------------------------------------
    # REMOVE TEMP FLAG
    # --------------------------------------------------------

    df.drop(
        columns=[
            "_anomaly_flag"
        ],
        inplace=True
    )

    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print()

    print(
        "V2 JSON report:"
    )

    print(
        JSON_PATH
    )

    print()

    print(
        "V2 summary:"
    )

    print(
        SUMMARY_PATH
    )

    print()

    print(
        "V2 segment analysis:"
    )

    print(
        SEGMENT_PATH
    )

    print()

    print(
        "V2 seller analysis:"
    )

    print(
        SELLER_PATH
    )

    print()

    print(
        "V2 time analysis:"
    )

    print(
        TIME_PATH
    )

    print()

    print("=" * 100)

    print(
        "       ADIS INDEPENDENT ROOT CAUSE ENGINE V2: READY"
    )

    print("=" * 100)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_engine()