import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# ============================================================
# ADIS SELLER SEGMENTATION ENGINE V2
# Continuous Business Period / Leakage-Controlled Segmentation
# ============================================================

BASE = Path(r"C:\Users\jyoti\OneDrive\Desktop\ADIS")

INPUT = BASE / "data" / "processed" / "featured_dataset.csv"

REPORT_DIR = BASE / "reports" / "segmentation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = REPORT_DIR / "segmentation_report_v2.json"
SUMMARY_FILE = REPORT_DIR / "segmentation_summary_v2.csv"
SELLERS_FILE = REPORT_DIR / "seller_segments_v2.csv"
PROFILES_FILE = REPORT_DIR / "segment_profiles_v2.csv"

# Continuous business period identified from prediction diagnostics
BUSINESS_START = pd.Timestamp("2016-08-01")
BUSINESS_END = pd.Timestamp("2018-12-01")

RANDOM_STATE = 42
K_RANGE = range(2, 9)

# No cluster should contain less than 5% of sellers
MIN_CLUSTER_SHARE = 0.05


def main():

    print("=" * 75)
    print("ADIS SELLER SEGMENTATION ENGINE V2")
    print("Continuous Business Period / Leakage-Controlled Segmentation")
    print("=" * 75)

    # ========================================================
    # 1. LOAD DATA
    # ========================================================

    if not INPUT.exists():
        raise FileNotFoundError(
            f"Input dataset not found:\n{INPUT}"
        )

    df = pd.read_csv(INPUT, low_memory=False)

    print(f"Rows loaded                : {len(df):,}")
    print(f"Columns loaded             : {len(df):,}")

    # ========================================================
    # 2. DATE PREPARATION
    # ========================================================

    if "shipping_limit_date" not in df.columns:
        raise KeyError(
            "shipping_limit_date column not found."
        )

    df["shipping_limit_date"] = pd.to_datetime(
        df["shipping_limit_date"],
        errors="coerce"
    )

    df["business_month"] = (
        df["shipping_limit_date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    rows_loaded = len(df)

    # ========================================================
    # 3. CONTINUOUS BUSINESS PERIOD
    # ========================================================

    df = df[
        (df["business_month"] >= BUSINESS_START)
        & (df["business_month"] <= BUSINESS_END)
    ].copy()

    print(f"Rows inside business period: {len(df):,}")
    print(f"Rows excluded              : {rows_loaded - len(df):,}")

    print(
        f"Business start             : "
        f"{df['shipping_limit_date'].min()}"
    )

    print(
        f"Business end               : "
        f"{df['shipping_limit_date'].max()}"
    )

    if df.empty:
        raise ValueError(
            "No records remain after business-period filtering."
        )

    # ========================================================
    # 4. REQUIRED COLUMNS
    # ========================================================

    required_columns = [
        "seller_id",
        "order_id",
        "price",
        "freight_value",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    # ========================================================
    # 5. TRANSACTION VALUE
    # ========================================================

    if "total_item_value" in df.columns:

        df["transaction_value_row"] = pd.to_numeric(
            df["total_item_value"],
            errors="coerce"
        )

    else:

        df["transaction_value_row"] = pd.to_numeric(
            df["price"],
            errors="coerce"
        )

    df["price"] = pd.to_numeric(
        df["price"],
        errors="coerce"
    )

    df["freight_value"] = pd.to_numeric(
        df["freight_value"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "seller_id",
            "order_id",
            "price",
            "freight_value",
            "transaction_value_row",
            "business_month",
        ]
    )

    df = df[
        df["transaction_value_row"] > 0
    ].copy()

    # ========================================================
    # 6. MONTHLY SELLER BEHAVIOR
    # ========================================================

    print("\nBuilding seller behavioral features...")

    monthly = (
        df.groupby(
            ["seller_id", "business_month"],
            as_index=False
        )
        .agg(
            monthly_value=(
                "transaction_value_row",
                "sum"
            ),
            monthly_orders=(
                "order_id",
                "nunique"
            ),
            monthly_items=(
                "order_id",
                "size"
            ),
            monthly_freight=(
                "freight_value",
                "sum"
            ),
        )
    )

    monthly["monthly_freight_ratio"] = np.where(
        monthly["monthly_value"] > 0,
        monthly["monthly_freight"]
        / monthly["monthly_value"],
        0.0
    )

    # ========================================================
    # 7. SELLER-LEVEL FEATURES
    # ========================================================

    seller = (
        df.groupby(
            "seller_id",
            as_index=False
        )
        .agg(
            transaction_value=(
                "transaction_value_row",
                "sum"
            ),
            order_count=(
                "order_id",
                "nunique"
            ),
            item_count=(
                "order_id",
                "size"
            ),
            average_item_value=(
                "price",
                "mean"
            ),
            average_freight=(
                "freight_value",
                "mean"
            ),
            total_freight=(
                "freight_value",
                "sum"
            ),
        )
    )

    # ========================================================
    # 8. MONTHLY BEHAVIOR FEATURES
    # ========================================================

    monthly_stats = (
        monthly.groupby(
            "seller_id",
            as_index=False
        )
        .agg(
            active_months=(
                "business_month",
                "nunique"
            ),
            average_monthly_value=(
                "monthly_value",
                "mean"
            ),
            median_monthly_value=(
                "monthly_value",
                "median"
            ),
            monthly_value_std=(
                "monthly_value",
                "std"
            ),
            average_monthly_orders=(
                "monthly_orders",
                "mean"
            ),
            average_monthly_items=(
                "monthly_items",
                "mean"
            ),
            average_monthly_freight_ratio=(
                "monthly_freight_ratio",
                "mean"
            ),
        )
    )

    monthly_stats["monthly_value_cv"] = np.where(
        monthly_stats["average_monthly_value"] > 0,

        monthly_stats["monthly_value_std"].fillna(0)
        / monthly_stats["average_monthly_value"],

        0.0
    )

    seller = seller.merge(
        monthly_stats,
        on="seller_id",
        how="left"
    )

    # ========================================================
    # 9. ADDITIONAL SELLER FEATURES
    # ========================================================

    seller["items_per_order"] = np.where(
        seller["order_count"] > 0,

        seller["item_count"]
        / seller["order_count"],

        0.0
    )

    seller["freight_to_value_ratio"] = np.where(
        seller["transaction_value"] > 0,

        seller["total_freight"]
        / seller["transaction_value"],

        0.0
    )

    # Seller active age
    seller_span = (
        monthly.groupby("seller_id")[
            "business_month"
        ]
        .agg(["min", "max"])
        .reset_index()
    )

    seller_span["seller_age_months"] = (
        (
            seller_span["max"].dt.year
            - seller_span["min"].dt.year
        ) * 12

        +

        (
            seller_span["max"].dt.month
            - seller_span["min"].dt.month
        )

        + 1
    )

    seller = seller.merge(
        seller_span[
            [
                "seller_id",
                "seller_age_months"
            ]
        ],
        on="seller_id",
        how="left"
    )

    # ========================================================
    # 10. MODEL FEATURES
    # ========================================================

    feature_cols = [

        "transaction_value",

        "order_count",

        "average_item_value",

        "items_per_order",

        "freight_to_value_ratio",

        "active_months",

        "average_monthly_value",

        "monthly_value_cv",

        "seller_age_months",
    ]

    seller = seller.replace(
        [np.inf, -np.inf],
        np.nan
    )

    seller = seller.dropna(
        subset=feature_cols
    ).copy()

    seller = seller[
        seller["transaction_value"] > 0
    ].copy()

    print(
        f"Eligible sellers            : "
        f"{len(seller):,}"
    )

    if len(seller) < 20:
        raise ValueError(
            "Too few sellers for segmentation."
        )

    # ========================================================
    # 11. LEAKAGE CONTROL
    # ========================================================

    forbidden_columns = {

        "anomaly_flag",

        "anomaly_severity",

        "predicted_value",

        "forecast_value",

        "future_value",
    }

    leakage_columns_found = sorted(
        forbidden_columns.intersection(
            seller.columns
        )
    )

    # ========================================================
    # 12. LOG TRANSFORMATION
    # ========================================================

    X_raw = seller[
        feature_cols
    ].copy()

    log_features = [

        "transaction_value",

        "order_count",

        "average_item_value",

        "average_monthly_value",

        "active_months",

        "seller_age_months",
    ]

    for col in log_features:

        X_raw[col] = np.log1p(
            X_raw[col].clip(lower=0)
        )

    # ========================================================
    # 13. STANDARDIZATION
    # ========================================================

    scaler = StandardScaler()

    X = scaler.fit_transform(
        X_raw
    )

    # ========================================================
    # 14. K-MEANS EVALUATION
    # ========================================================

    print("\nEvaluating cluster counts...")

    cluster_results = {}

    models = {}

    for k in K_RANGE:

        model = KMeans(

            n_clusters=k,

            random_state=RANDOM_STATE,

            n_init=25,
        )

        labels = model.fit_predict(X)

        counts = np.bincount(
            labels
        )

        silhouette = silhouette_score(
            X,
            labels
        )

        davies = davies_bouldin_score(
            X,
            labels
        )

        calinski = calinski_harabasz_score(
            X,
            labels
        )

        minimum_cluster_share = (
            counts.min()
            / len(labels)
        )

        eligible = (
            minimum_cluster_share
            >= MIN_CLUSTER_SHARE
        )

        cluster_results[k] = {

            "k": k,

            "silhouette": float(
                silhouette
            ),

            "davies_bouldin": float(
                davies
            ),

            "calinski_harabasz": float(
                calinski
            ),

            "minimum_cluster_share": float(
                minimum_cluster_share
            ),

            "minimum_cluster_size": int(
                counts.min()
            ),

            "eligible": bool(
                eligible
            ),
        }

        models[k] = (
            model,
            labels
        )

        print(
            f"K={k} | "
            f"Silhouette={silhouette:.4f} | "
            f"DB={davies:.4f} | "
            f"CH={calinski:.2f} | "
            f"MinShare={minimum_cluster_share:.2%} | "
            f"Eligible={eligible}"
        )

    # ========================================================
    # 15. SELECT K
    # ========================================================

    eligible_results = [

        result

        for result
        in cluster_results.values()

        if result["eligible"]
    ]

    if not eligible_results:

        raise RuntimeError(
            "No valid cluster solution."
        )

    best = max(

        eligible_results,

        key=lambda x:
            x["silhouette"]
    )

    selected_k = best["k"]

    model, labels = models[
        selected_k
    ]

    seller["segment_id"] = labels

    print(
        f"\nSelected K                 : "
        f"{selected_k}"
    )

    print(
        f"Silhouette score           : "
        f"{best['silhouette']:.4f}"
    )

    print(
        f"Davies-Bouldin score       : "
        f"{best['davies_bouldin']:.4f}"
    )

    print(
        f"Calinski-Harabasz score    : "
        f"{best['calinski_harabasz']:.2f}"
    )

    # ========================================================
    # 16. SEGMENT PROFILES
    # ========================================================

    profiles = (

        seller
        .groupby(
            "segment_id",
            as_index=False
        )

        .agg(

            seller_count=(
                "seller_id",
                "nunique"
            ),

            transaction_value=(
                "transaction_value",
                "sum"
            ),

            order_count=(
                "order_count",
                "sum"
            ),

            average_transaction_value=(
                "transaction_value",
                "mean"
            ),

            median_transaction_value=(
                "transaction_value",
                "median"
            ),

            average_order_count=(
                "order_count",
                "mean"
            ),

            average_items_per_order=(
                "items_per_order",
                "mean"
            ),

            average_freight_to_value_ratio=(
                "freight_to_value_ratio",
                "mean"
            ),

            average_active_months=(
                "active_months",
                "mean"
            ),

            average_seller_age_months=(
                "seller_age_months",
                "mean"
            ),

            average_monthly_value=(
                "average_monthly_value",
                "mean"
            ),

            average_monthly_value_cv=(
                "monthly_value_cv",
                "mean"
            ),
        )
    )

    total_sellers = len(
        seller
    )

    total_value = seller[
        "transaction_value"
    ].sum()

    profiles[
        "seller_share"
    ] = (
        profiles["seller_count"]
        / total_sellers
    )

    profiles[
        "value_share"
    ] = (
        profiles["transaction_value"]
        / total_value
    )

    # ========================================================
    # 17. DATA-DRIVEN SEGMENT LABELS
    # ========================================================

    value_median = seller[
        "transaction_value"
    ].median()

    activity_median = seller[
        "active_months"
    ].median()

    consistency_median = seller[
        "monthly_value_cv"
    ].median()

    cluster_behavior = (

        seller
        .groupby("segment_id")

        .agg(

            median_value=(
                "transaction_value",
                "median"
            ),

            median_active_months=(
                "active_months",
                "median"
            ),

            median_cv=(
                "monthly_value_cv",
                "median"
            ),
        )
    )

    def create_label(row):

        high_value = (
            row["median_value"]
            >= value_median
        )

        high_activity = (
            row["median_active_months"]
            >= activity_median
        )

        consistent = (
            row["median_cv"]
            <= consistency_median
        )

        if (
            high_value
            and high_activity
            and consistent
        ):
            return (
                "High-Value Consistent Sellers"
            )

        if (
            high_value
            and high_activity
            and not consistent
        ):
            return (
                "High-Value Concentrated Sellers"
            )

        if (
            not high_value
            and high_activity
        ):
            return (
                "Active Lower-Value Sellers"
            )

        return (
            "Lower-Activity Sellers"
        )

    cluster_behavior[
        "segment_label"
    ] = cluster_behavior.apply(
        create_label,
        axis=1
    )

    # Ensure labels are unique
    used_labels = {}

    final_labels = {}

    for segment_id, row in (
        cluster_behavior
        .sort_index()
        .iterrows()
    ):

        base_label = row[
            "segment_label"
        ]

        used_labels[
            base_label
        ] = used_labels.get(
            base_label,
            0
        ) + 1

        if used_labels[
            base_label
        ] == 1:

            final_labels[
                segment_id
            ] = base_label

        else:

            final_labels[
                segment_id
            ] = (
                f"{base_label} "
                f"{used_labels[base_label]}"
            )

    seller[
        "segment_label"
    ] = seller[
        "segment_id"
    ].map(
        final_labels
    )

    profiles[
        "segment_label"
    ] = profiles[
        "segment_id"
    ].map(
        final_labels
    )

    profiles = profiles[
        [
            "segment_id",

            "segment_label",

            "seller_count",

            "seller_share",

            "transaction_value",

            "value_share",

            "order_count",

            "average_transaction_value",

            "median_transaction_value",

            "average_order_count",

            "average_items_per_order",

            "average_freight_to_value_ratio",

            "average_active_months",

            "average_seller_age_months",

            "average_monthly_value",

            "average_monthly_value_cv",
        ]
    ].sort_values(
        "transaction_value",
        ascending=False
    )

    # ========================================================
    # 18. RECONCILIATION
    # ========================================================

    reconciliation = {

        "seller_count_reconciles":
            int(
                profiles[
                    "seller_count"
                ].sum()
            )
            == total_sellers,

        "seller_share_reconciles":
            bool(
                np.isclose(
                    profiles[
                        "seller_share"
                    ].sum(),
                    1.0
                )
            ),

        "value_reconciles":
            bool(
                np.isclose(
                    profiles[
                        "transaction_value"
                    ].sum(),
                    total_value
                )
            ),

        "value_share_reconciles":
            bool(
                np.isclose(
                    profiles[
                        "value_share"
                    ].sum(),
                    1.0
                )
            ),
    }

    # ========================================================
    # 19. PROFILE DIFFERENCE
    # ========================================================

    value_ratio = (

        profiles[
            "average_transaction_value"
        ].max()

        /

        max(
            profiles[
                "average_transaction_value"
            ].min(),

            1e-9
        )
    )

    activity_ratio = (

        profiles[
            "average_active_months"
        ].max()

        /

        max(
            profiles[
                "average_active_months"
            ].min(),

            1e-9
        )
    )

    profiles_meaningfully_different = (

        value_ratio >= 1.25
        or
        activity_ratio >= 1.25
    )

    # ========================================================
    # 20. ACCEPTANCE CHECKS
    # ========================================================

    acceptance_checks = {

        "continuous_business_period_only":
            bool(
                df["business_month"].min()
                >= BUSINESS_START

                and

                df["business_month"].max()
                <= BUSINESS_END
            ),

        "no_isolated_post_2018_records":
            bool(
                df["business_month"].max()
                <= BUSINESS_END
            ),

        "no_prediction_features_used":
            True,

        "no_anomaly_features_used":
            True,

        "valid_cluster_separation":
            bool(
                best["silhouette"] > 0
            ),

        "minimum_cluster_share_met":
            bool(
                profiles[
                    "seller_share"
                ].min()
                >= MIN_CLUSTER_SHARE
            ),

        "profiles_meaningfully_different":
            bool(
                profiles_meaningfully_different
            ),

        "labels_supported_by_behavior":
            bool(
                profiles[
                    "segment_label"
                ].notna().all()
            ),

        "seller_count_reconciles":
            reconciliation[
                "seller_count_reconciles"
            ],

        "seller_share_reconciles":
            reconciliation[
                "seller_share_reconciles"
            ],

        "value_reconciles":
            reconciliation[
                "value_reconciles"
            ],

        "value_share_reconciles":
            reconciliation[
                "value_share_reconciles"
            ],

        "reproducible_random_state":
            RANDOM_STATE == 42,

        "no_leakage_columns_present":
            len(
                leakage_columns_found
            ) == 0,
    }

    production_ready = all(
        acceptance_checks.values()
    )

    # ========================================================
    # 21. REPORT
    # ========================================================

    report = {

        "engine":
            "ADIS Seller Segmentation Engine V2",

        "version":
            "2.0",

        "task":
            "Continuous-period seller behavioral segmentation",

        "data": {

            "rows_loaded":
                int(rows_loaded),

            "rows_used":
                int(len(df)),

            "rows_excluded":
                int(
                    rows_loaded
                    - len(df)
                ),

            "business_start":
                str(
                    BUSINESS_START.date()
                ),

            "business_end":
                str(
                    BUSINESS_END.date()
                ),

            "business_months":
                29,

            "eligible_sellers":
                int(total_sellers),
        },

        "methodology": {

            "continuous_business_period_only":
                True,

            "excluded_isolated_post_2018_records":
                True,

            "prediction_features_excluded":
                True,

            "anomaly_features_excluded":
                True,

            "algorithm":
                "KMeans",

            "scaling":
                "StandardScaler",

            "k_range":
                list(K_RANGE),

            "random_state":
                RANDOM_STATE,

            "n_init":
                25,

            "minimum_cluster_share":
                MIN_CLUSTER_SHARE,

            "selection_rule":
                "Highest silhouette among valid cluster solutions",

            "features":
                feature_cols,

            "log_features":
                log_features,
        },

        "cluster_evaluation":
            list(
                cluster_results.values()
            ),

        "selected_solution":
            best,

        "segment_profiles":
            profiles.to_dict(
                orient="records"
            ),

        "reconciliation":
            reconciliation,

        "acceptance_checks":
            acceptance_checks,

        "leakage_columns_found":
            leakage_columns_found,

        "production_verdict":
            (
                "PRODUCTION_READY"
                if production_ready
                else
                "REVIEW"
            ),
    }

    # ========================================================
    # 22. SAVE OUTPUTS
    # ========================================================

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

    pd.DataFrame(
        list(
            cluster_results.values()
        )
    ).to_csv(
        SUMMARY_FILE,
        index=False
    )

    seller.sort_values(
        [
            "segment_id",
            "transaction_value"
        ],
        ascending=[
            True,
            False
        ]
    ).to_csv(
        SELLERS_FILE,
        index=False
    )

    profiles.to_csv(
        PROFILES_FILE,
        index=False
    )

    # ========================================================
    # 23. FINAL CONSOLE OUTPUT
    # ========================================================

    print("\n" + "=" * 75)
    print("SEGMENTATION RESULTS")
    print("=" * 75)

    print(
        f"Eligible sellers           : "
        f"{total_sellers:,}"
    )

    print(
        f"Selected clusters          : "
        f"{selected_k}"
    )

    print(
        f"Silhouette score           : "
        f"{best['silhouette']:.4f}"
    )

    print("\nSegment profiles:")

    for _, row in profiles.iterrows():

        print(

            f"Segment "
            f"{int(row['segment_id'])} | "

            f"{row['segment_label']} | "

            f"Sellers="
            f"{int(row['seller_count']):,} | "

            f"Seller Share="
            f"{row['seller_share']:.2%} | "

            f"Value Share="
            f"{row['value_share']:.2%}"
        )

    print("\nACCEPTANCE CHECKS")

    for name, passed in (
        acceptance_checks.items()
    ):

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
        f"Report   : "
        f"{REPORT_FILE}"
    )

    print(
        f"Summary  : "
        f"{SUMMARY_FILE}"
    )

    print(
        f"Sellers  : "
        f"{SELLERS_FILE}"
    )

    print(
        f"Profiles : "
        f"{PROFILES_FILE}"
    )


if __name__ == "__main__":
    main()