import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# ADIS SEGMENT RISK DETECTION ENGINE V1
# Seller Behavioral Change / Risk Detection
#
# Combines:
#   1. Segmentation V2
#   2. Prediction V4
#   3. Historical seller behavior
#
# Important:
# - Risk is a behavioral signal, NOT a fraud/causal conclusion.
# - Uses measurable deterioration/change signals.
# - Does not use anomaly labels as a risk feature.
# ============================================================

BASE = Path(r"C:\Users\jyoti\OneDrive\Desktop\ADIS")

FEATURED_FILE = BASE / "data" / "processed" / "featured_dataset.csv"

SEGMENT_FILE = (
    BASE / "reports" / "segmentation" / "seller_segments_v2.csv"
)

PREDICTION_FILE = (
    BASE / "reports" / "prediction" / "seller_predictions_v4.csv"
)

REPORT_DIR = BASE / "reports" / "segmentation_risk"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = (
    REPORT_DIR / "segment_risk_report_v1.json"
)

SUMMARY_FILE = (
    REPORT_DIR / "segment_risk_summary_v1.csv"
)

SELLER_FILE = (
    REPORT_DIR / "seller_risk_scores_v1.csv"
)

PROFILE_FILE = (
    REPORT_DIR / "segment_risk_profiles_v1.csv"
)

BUSINESS_START = pd.Timestamp("2016-08-01")
BUSINESS_END = pd.Timestamp("2018-12-01")

# Minimum seller history required for reliable trend comparison.
MIN_MONTHS = 4


def find_column(df, candidates, required=True):
    """Return the first matching column from candidates."""
    lower_map = {str(c).lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    if required:
        raise KeyError(
            f"Could not find any of these columns: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def pct_change(old, new):
    if old is None or new is None:
        return np.nan
    if pd.isna(old) or pd.isna(new):
        return np.nan
    if old == 0:
        return np.nan
    return float((new - old) / abs(old))


def safe_mean(values):
    values = pd.Series(values).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if len(values) == 0:
        return np.nan
    return float(values.mean())


def main():

    print("=" * 76)
    print("ADIS SEGMENT RISK DETECTION ENGINE V1")
    print("Seller Behavioral Change / Risk Detection")
    print("=" * 76)

    # ========================================================
    # 1. CHECK INPUT ARTIFACTS
    # ========================================================

    required_files = {
        "featured_dataset": FEATURED_FILE,
        "segmentation_v2": SEGMENT_FILE,
        "prediction_v4": PREDICTION_FILE,
    }

    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{name} artifact not found:\n{path}"
            )

    # ========================================================
    # 2. LOAD SEGMENTATION
    # ========================================================

    segments = pd.read_csv(
        SEGMENT_FILE,
        low_memory=False
    )

    seller_id_segment = find_column(
        segments,
        ["seller_id"]
    )

    segment_id_col = find_column(
        segments,
        ["segment_id"]
    )

    segment_label_col = find_column(
        segments,
        ["segment_label"]
    )

    segments = segments[
        [
            seller_id_segment,
            segment_id_col,
            segment_label_col,
        ]
    ].copy()

    segments.columns = [
        "seller_id",
        "segment_id",
        "segment_label",
    ]

    segments["seller_id"] = (
        segments["seller_id"].astype(str)
    )

    segments = segments.drop_duplicates(
        subset=["seller_id"]
    )

    print(
        f"Segmented sellers          : "
        f"{len(segments):,}"
    )

    # ========================================================
    # 3. LOAD PREDICTIONS
    # ========================================================

    predictions = pd.read_csv(
        PREDICTION_FILE,
        low_memory=False
    )

    pred_seller_col = find_column(
        predictions,
        ["seller_id"]
    )

    pred_value_col = find_column(
        predictions,
        [
            "predicted_value",
            "prediction",
            "predicted_transaction_value",
            "forecast_value",
        ]
    )

    pred_month_col = find_column(
        predictions,
        [
            "forecast_month",
            "prediction_month",
            "month",
            "business_month",
        ],
        required=False,
    )

    predictions["seller_id"] = (
        predictions[pred_seller_col].astype(str)
    )

    predictions["predicted_value"] = pd.to_numeric(
        predictions[pred_value_col],
        errors="coerce"
    )

    if pred_month_col is not None:
        predictions["forecast_month"] = pd.to_datetime(
            predictions[pred_month_col],
            errors="coerce"
        )
    else:
        predictions["forecast_month"] = pd.NaT

    predictions = predictions.dropna(
        subset=["seller_id", "predicted_value"]
    ).copy()

    # Prediction V4 can contain evaluation rows. For risk detection,
    # use the latest forecast available for each seller.
    predictions = predictions.sort_values(
        ["seller_id", "forecast_month"]
    )

    latest_predictions = (
        predictions
        .groupby("seller_id", as_index=False)
        .tail(1)
        .copy()
    )

    latest_predictions = latest_predictions[
        [
            "seller_id",
            "forecast_month",
            "predicted_value",
        ]
    ]

    print(
        f"Prediction rows loaded      : "
        f"{len(predictions):,}"
    )

    print(
        f"Latest seller forecasts     : "
        f"{len(latest_predictions):,}"
    )

    # ========================================================
    # 4. LOAD HISTORICAL DATA
    # ========================================================

    df = pd.read_csv(
        FEATURED_FILE,
        low_memory=False
    )

    print(
        f"Historical rows loaded      : "
        f"{len(df):,}"
    )

    date_col = find_column(
        df,
        ["shipping_limit_date"]
    )

    seller_col = find_column(
        df,
        ["seller_id"]
    )

    order_col = find_column(
        df,
        ["order_id"]
    )

    if "total_item_value" in df.columns:
        value_col = "total_item_value"
    else:
        value_col = find_column(
            df,
            ["price"]
        )

    df[date_col] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    df["business_month"] = (
        df[date_col]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    df = df[
        (df["business_month"] >= BUSINESS_START)
        & (df["business_month"] <= BUSINESS_END)
    ].copy()

    df["seller_id"] = (
        df[seller_col].astype(str)
    )

    df["transaction_value"] = pd.to_numeric(
        df[value_col],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "seller_id",
            "business_month",
            "transaction_value",
        ]
    )

    df = df[
        df["transaction_value"] > 0
    ].copy()

    # ========================================================
    # 5. MONTHLY SELLER BEHAVIOR
    # ========================================================

    monthly = (
        df.groupby(
            ["seller_id", "business_month"],
            as_index=False
        )
        .agg(
            transaction_value=(
                "transaction_value",
                "sum"
            ),
            order_count=(
                order_col,
                "nunique"
            ),
            item_count=(
                order_col,
                "size"
            ),
        )
    )

    monthly = monthly.sort_values(
        ["seller_id", "business_month"]
    )

    # ========================================================
    # 6. SELLER BEHAVIORAL SIGNALS
    # ========================================================

    seller_rows = []

    for seller_id, group in monthly.groupby(
        "seller_id"
    ):

        group = group.sort_values(
            "business_month"
        ).copy()

        if len(group) < MIN_MONTHS:
            continue

        values = group[
            "transaction_value"
        ].astype(float).to_numpy()

        orders = group[
            "order_count"
        ].astype(float).to_numpy()

        # Recent 3 months vs preceding 3 months.
        recent = values[-3:]

        if len(values) >= 6:
            previous = values[-6:-3]
        else:
            previous = values[:-3]

        recent_value = float(
            np.mean(recent)
        )

        previous_value = float(
            np.mean(previous)
        )

        value_change = pct_change(
            previous_value,
            recent_value
        )

        # Recent order behavior.
        recent_orders = float(
            np.mean(orders[-3:])
        )

        if len(orders) >= 6:
            previous_orders = float(
                np.mean(orders[-6:-3])
            )
        else:
            previous_orders = float(
                np.mean(orders[:-3])
            )

        order_change = pct_change(
            previous_orders,
            recent_orders
        )

        # Month-to-month direction.
        last_value = float(values[-1])

        if len(values) >= 2:
            prior_value = float(values[-2])
            last_month_change = pct_change(
                prior_value,
                last_value
            )
        else:
            last_month_change = np.nan

        # Rolling variability.
        recent_cv = (
            np.std(recent)
            / np.mean(recent)
            if np.mean(recent) > 0
            else np.nan
        )

        # Historical peak comparison.
        historical_peak = float(
            np.max(values)
        )

        latest_vs_peak = pct_change(
            historical_peak,
            last_value
        )

        # Recent value share of seller history.
        total_value = float(
            np.sum(values)
        )

        recent_value_share = (
            float(np.sum(recent))
            / total_value
            if total_value > 0
            else np.nan
        )

        seller_rows.append(
            {
                "seller_id": seller_id,

                "history_months": len(group),

                "latest_month":
                    group[
                        "business_month"
                    ].max(),

                "latest_value":
                    last_value,

                "recent_3m_avg_value":
                    recent_value,

                "previous_3m_avg_value":
                    previous_value,

                "value_change_pct":
                    value_change * 100
                    if not pd.isna(value_change)
                    else np.nan,

                "recent_3m_avg_orders":
                    recent_orders,

                "previous_3m_avg_orders":
                    previous_orders,

                "order_change_pct":
                    order_change * 100
                    if not pd.isna(order_change)
                    else np.nan,

                "latest_month_change_pct":
                    last_month_change * 100
                    if not pd.isna(last_month_change)
                    else np.nan,

                "recent_value_cv":
                    recent_cv,

                "historical_peak_value":
                    historical_peak,

                "latest_vs_peak_pct":
                    latest_vs_peak * 100
                    if not pd.isna(latest_vs_peak)
                    else np.nan,

                "recent_value_share":
                    recent_value_share * 100
                    if not pd.isna(recent_value_share)
                    else np.nan,
            }
        )

    behavior = pd.DataFrame(
        seller_rows
    )

    print(
        f"Behavior-ready sellers       : "
        f"{len(behavior):,}"
    )

    # ========================================================
    # 7. MERGE SEGMENT + BEHAVIOR + FORECAST
    # ========================================================

    risk = segments.merge(
        behavior,
        on="seller_id",
        how="inner"
    )

    risk = risk.merge(
        latest_predictions,
        on="seller_id",
        how="left"
    )

    print(
        f"Sellers with complete risk data: "
        f"{len(risk):,}"
    )

    # ========================================================
    # 8. FORECAST VS RECENT BEHAVIOR
    # ========================================================

    risk["forecast_vs_recent_pct"] = np.where(
        risk["recent_3m_avg_value"] > 0,

        (
            (
                risk["predicted_value"]
                - risk["recent_3m_avg_value"]
            )
            / risk["recent_3m_avg_value"]
        )
        * 100,

        np.nan
    )

    # ========================================================
    # 9. BEHAVIORAL RISK SIGNALS
    #
    # A signal requires a measurable threshold.
    # Risk is NOT based on segment membership alone.
    # ========================================================

    risk["declining_value_signal"] = (
        risk["value_change_pct"] <= -20
    )

    risk["declining_order_signal"] = (
        risk["order_change_pct"] <= -20
    )

    risk["recent_month_decline_signal"] = (
        risk["latest_month_change_pct"] <= -30
    )

    risk["forecast_decline_signal"] = (
        risk["forecast_vs_recent_pct"] <= -15
    )

    risk["peak_gap_signal"] = (
        risk["latest_vs_peak_pct"] <= -50
    )

    # Positive/growth signals.
    risk["value_growth_signal"] = (
        risk["value_change_pct"] >= 20
    )

    risk["order_growth_signal"] = (
        risk["order_change_pct"] >= 20
    )

    risk["forecast_growth_signal"] = (
        risk["forecast_vs_recent_pct"] >= 15
    )

    # ========================================================
    # 10. RISK SCORE
    #
    # Max = 100
    #
    # 25 points each:
    # - value deterioration
    # - order deterioration
    # - recent monthly deterioration
    # - forecast deterioration
    #
    # Peak-gap is supporting context, not an additional
    # independent score, to avoid double counting.
    # ========================================================

    risk["risk_score"] = (

        risk["declining_value_signal"].astype(int)
        * 25

        +

        risk["declining_order_signal"].astype(int)
        * 25

        +

        risk["recent_month_decline_signal"].astype(int)
        * 25

        +

        risk["forecast_decline_signal"].astype(int)
        * 25
    )

    # ========================================================
    # 11. GROWTH SCORE
    # ========================================================

    risk["growth_score"] = (

        risk["value_growth_signal"].astype(int)
        * 34

        +

        risk["order_growth_signal"].astype(int)
        * 33

        +

        risk["forecast_growth_signal"].astype(int)
        * 33
    )

    # ========================================================
    # 12. RISK CLASSIFICATION
    # ========================================================

    def classify_risk(score):

        if score >= 75:
            return "HIGH_RISK"

        if score >= 50:
            return "ELEVATED_RISK"

        if score >= 25:
            return "WATCH"

        return "STABLE"

    risk["risk_level"] = (
        risk["risk_score"]
        .apply(classify_risk)
    )

    def classify_growth(score):

        if score >= 67:
            return "STRONG_GROWTH_SIGNAL"

        if score >= 34:
            return "GROWTH_SIGNAL"

        return "NO_GROWTH_SIGNAL"

    risk["growth_signal"] = (
        risk["growth_score"]
        .apply(classify_growth)
    )

    # ========================================================
    # 13. SIGNAL EXPLANATION
    # ========================================================

    def explain(row):

        signals = []

        if row["declining_value_signal"]:
            signals.append(
                "transaction value declined >=20%"
            )

        if row["declining_order_signal"]:
            signals.append(
                "order activity declined >=20%"
            )

        if row["recent_month_decline_signal"]:
            signals.append(
                "latest month declined >=30%"
            )

        if row["forecast_decline_signal"]:
            signals.append(
                "forecast is >=15% below recent average"
            )

        if row["peak_gap_signal"]:
            signals.append(
                "latest value is >=50% below historical peak"
            )

        if not signals:
            return "No major deterioration signal"

        return "; ".join(signals)

    risk["risk_explanation"] = risk.apply(
        explain,
        axis=1
    )

    # ========================================================
    # 14. SEGMENT-LEVEL RISK PROFILE
    # ========================================================

    segment_profiles = (
        risk.groupby(
            [
                "segment_id",
                "segment_label",
            ],
            as_index=False
        )
        .agg(
            seller_count=(
                "seller_id",
                "nunique"
            ),

            average_risk_score=(
                "risk_score",
                "mean"
            ),

            median_risk_score=(
                "risk_score",
                "median"
            ),

            high_risk_sellers=(
                "risk_level",
                lambda x:
                int((x == "HIGH_RISK").sum())
            ),

            elevated_risk_sellers=(
                "risk_level",
                lambda x:
                int((x == "ELEVATED_RISK").sum())
            ),

            watch_sellers=(
                "risk_level",
                lambda x:
                int((x == "WATCH").sum())
            ),

            stable_sellers=(
                "risk_level",
                lambda x:
                int((x == "STABLE").sum())
            ),

            growth_signals=(
                "growth_signal",
                lambda x:
                int(
                    (
                        x != "NO_GROWTH_SIGNAL"
                    ).sum()
                )
            ),

            average_value_change_pct=(
                "value_change_pct",
                "mean"
            ),

            average_forecast_change_pct=(
                "forecast_vs_recent_pct",
                "mean"
            ),
        )
    )

    segment_profiles[
        "high_risk_rate"
    ] = np.where(
        segment_profiles["seller_count"] > 0,

        segment_profiles[
            "high_risk_sellers"
        ]
        / segment_profiles[
            "seller_count"
        ]
        * 100,

        0
    )

    segment_profiles[
        "elevated_or_higher_rate"
    ] = np.where(
        segment_profiles["seller_count"] > 0,

        (
            segment_profiles[
                "high_risk_sellers"
            ]
            +
            segment_profiles[
                "elevated_risk_sellers"
            ]
        )
        /
        segment_profiles[
            "seller_count"
        ]
        * 100,

        0
    )

    # ========================================================
    # 15. SUMMARY
    # ========================================================

    summary = {

        "engine":
            "ADIS Segment Risk Detection Engine V1",

        "version":
            "1.0",

        "business_period":
            {
                "start":
                    str(BUSINESS_START.date()),

                "end":
                    str(BUSINESS_END.date()),
            },

        "sellers":

            int(len(risk)),

        "high_risk_sellers":
            int(
                (
                    risk["risk_level"]
                    == "HIGH_RISK"
                ).sum()
            ),

        "elevated_risk_sellers":
            int(
                (
                    risk["risk_level"]
                    == "ELEVATED_RISK"
                ).sum()
            ),

        "watch_sellers":
            int(
                (
                    risk["risk_level"]
                    == "WATCH"
                ).sum()
            ),

        "stable_sellers":
            int(
                (
                    risk["risk_level"]
                    == "STABLE"
                ).sum()
            ),

        "growth_signal_sellers":
            int(
                (
                    risk["growth_signal"]
                    != "NO_GROWTH_SIGNAL"
                ).sum()
            ),

        "mean_risk_score":
            float(
                risk["risk_score"].mean()
            ),

        "methodology":
            {
                "segmentation_source":
                    "Seller Segmentation Engine V2",

                "prediction_source":
                    "Prediction Engine V4",

                "behavior_source":
                    "Continuous seller monthly history",

                "risk_thresholds":
                    {
                        "value_decline_percent":
                            -20,

                        "order_decline_percent":
                            -20,

                        "latest_month_decline_percent":
                            -30,

                        "forecast_decline_percent":
                            -15,

                        "peak_gap_percent":
                            -50,
                    },

                "risk_score_max":
                    100,

                "risk_scoring":
                    "Four independent deterioration signals weighted equally at 25 points each",

                "growth_scoring":
                    "Three positive behavioral signals weighted approximately equally",

                "anomaly_labels_used":
                    False,

                "prediction_features_used_as_risk_inputs":
                    True,
            },
    }

    # ========================================================
    # 16. VALIDATION / SAFETY CHECKS
    # ========================================================

    validation = {

        "segmentation_v2_loaded":
            len(segments) > 0,

        "prediction_v4_loaded":
            len(latest_predictions) > 0,

        "historical_behavior_loaded":
            len(behavior) > 0,

        "continuous_period_only":
            bool(
                monthly["business_month"].min()
                >= BUSINESS_START

                and

                monthly["business_month"].max()
                <= BUSINESS_END
            ),

        "risk_score_range_valid":
            bool(
                risk["risk_score"].between(
                    0,
                    100
                ).all()
            ),

        "growth_score_range_valid":
            bool(
                risk["growth_score"].between(
                    0,
                    100
                ).all()
            ),

        "no_negative_predictions":
            bool(
                risk["predicted_value"]
                .dropna()
                .ge(0)
                .all()
            ),

        "risk_levels_valid":
            bool(
                risk["risk_level"]
                .isin(
                    [
                        "HIGH_RISK",
                        "ELEVATED_RISK",
                        "WATCH",
                        "STABLE",
                    ]
                )
                .all()
            ),

        "no_missing_seller_ids":
            bool(
                risk["seller_id"]
                .notna()
                .all()
            ),

        "multiple_segments":
            bool(
                risk["segment_id"].nunique()
                >= 2
            ),

        "minimum_history_rule_applied":
            bool(
                risk["history_months"].min()
                >= MIN_MONTHS
            ),
    }

    production_ready = all(
        validation.values()
    )

    # ========================================================
    # 17. SAVE SELLER OUTPUT
    # ========================================================

    seller_output_columns = [

        "seller_id",

        "segment_id",

        "segment_label",

        "history_months",

        "latest_month",

        "latest_value",

        "recent_3m_avg_value",

        "previous_3m_avg_value",

        "value_change_pct",

        "recent_3m_avg_orders",

        "previous_3m_avg_orders",

        "order_change_pct",

        "latest_month_change_pct",

        "historical_peak_value",

        "latest_vs_peak_pct",

        "predicted_value",

        "forecast_month",

        "forecast_vs_recent_pct",

        "risk_score",

        "risk_level",

        "growth_score",

        "growth_signal",

        "risk_explanation",
    ]

    seller_output = risk[
        seller_output_columns
    ].sort_values(
        [
            "risk_score",
            "growth_score",
        ],
        ascending=[
            False,
            False,
        ]
    )

    seller_output.to_csv(
        SELLER_FILE,
        index=False
    )

    segment_profiles.to_csv(
        PROFILE_FILE,
        index=False
    )

    # ========================================================
    # 18. SAVE SUMMARY
    # ========================================================

    summary_df = pd.DataFrame(
        [
            {
                "metric":
                    "Sellers analyzed",
                "value":
                    len(risk),
            },

            {
                "metric":
                    "High-risk sellers",
                "value":
                    summary["high_risk_sellers"],
            },

            {
                "metric":
                    "Elevated-risk sellers",
                "value":
                    summary["elevated_risk_sellers"],
            },

            {
                "metric":
                    "Watch sellers",
                "value":
                    summary["watch_sellers"],
            },

            {
                "metric":
                    "Stable sellers",
                "value":
                    summary["stable_sellers"],
            },

            {
                "metric":
                    "Growth signal sellers",
                "value":
                    summary["growth_signal_sellers"],
            },

            {
                "metric":
                    "Mean risk score",
                "value":
                    summary["mean_risk_score"],
            },
        ]
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    # ========================================================
    # 19. FINAL REPORT
    # ========================================================

    report = {

        "engine":
            "ADIS Segment Risk Detection Engine V1",

        "version":
            "1.0",

        "task":
            "Detect measurable seller behavioral deterioration and growth signals",

        "data":
            {
                "historical_rows":
                    int(len(df)),

                "behavior_ready_sellers":
                    int(len(behavior)),

                "complete_risk_sellers":
                    int(len(risk)),

                "continuous_business_start":
                    str(BUSINESS_START.date()),

                "continuous_business_end":
                    str(BUSINESS_END.date()),
            },

        "sources":
            {
                "segmentation":
                    str(SEGMENT_FILE),

                "prediction":
                    str(PREDICTION_FILE),

                "historical_behavior":
                    str(FEATURED_FILE),
            },

        "summary":
            summary,

        "segment_profiles":
            segment_profiles.to_dict(
                orient="records"
            ),

        "validation":
            validation,

        "production_verdict":
            (
                "PRODUCTION_READY"
                if production_ready
                else
                "REVIEW"
            ),

        "interpretation_note":
            (
                "Risk levels represent measurable behavioral "
                "deterioration signals and should not be interpreted "
                "as fraud, causality, or guaranteed future outcomes."
            ),
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            default=str
        )

    # ========================================================
    # 20. CONSOLE OUTPUT
    # ========================================================

    print("\n" + "=" * 76)
    print("SEGMENT RISK RESULTS")
    print("=" * 76)

    print(
        f"Sellers analyzed            : "
        f"{len(risk):,}"
    )

    print(
        f"HIGH_RISK                   : "
        f"{summary['high_risk_sellers']:,}"
    )

    print(
        f"ELEVATED_RISK               : "
        f"{summary['elevated_risk_sellers']:,}"
    )

    print(
        f"WATCH                       : "
        f"{summary['watch_sellers']:,}"
    )

    print(
        f"STABLE                      : "
        f"{summary['stable_sellers']:,}"
    )

    print(
        f"Growth signal sellers       : "
        f"{summary['growth_signal_sellers']:,}"
    )

    print(
        f"Mean risk score             : "
        f"{summary['mean_risk_score']:.2f}"
    )

    print("\nSegment risk profiles:")

    for _, row in segment_profiles.iterrows():

        print(
            f"Segment {int(row['segment_id'])} | "
            f"{row['segment_label']} | "
            f"Sellers={int(row['seller_count']):,} | "
            f"High Risk={int(row['high_risk_sellers']):,} | "
            f"High+Elevated={row['elevated_or_higher_rate']:.2f}%"
        )

    print("\nVALIDATION CHECKS")

    for name, passed in validation.items():

        print(
            f"{'PASS' if passed else 'FAIL':4}  "
            f"{name}"
        )

    print(
        "\nPRODUCTION VERDICT : "
        f"{'PRODUCTION_READY' if production_ready else 'REVIEW'}"
    )

    print("\nOutput files:")

    print(
        f"Report   : {REPORT_FILE}"
    )

    print(
        f"Summary  : {SUMMARY_FILE}"
    )

    print(
        f"Sellers  : {SELLER_FILE}"
    )

    print(
        f"Profiles : {PROFILE_FILE}"
    )


if __name__ == "__main__":
    main()
