from pathlib import Path
import pandas as pd
import numpy as np
import sys


# ---------------------------------------------------------
# WINDOWS / UTF-8 OUTPUT FIX
# ---------------------------------------------------------

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------
# ADIS AUTONOMOUS FEATURE ENGINEERING ENGINE
# ---------------------------------------------------------

INPUT_FILE = (
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\data\processed"
    r"\cleaned_dataset.csv"
)

OUTPUT_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\data\processed"
)

OUTPUT_FILE = (
    OUTPUT_DIR /
    "featured_dataset.csv"
)

FEATURE_LOG_FILE = (
    OUTPUT_DIR /
    "feature_engineering_log.csv"
)


# ---------------------------------------------------------
# DATE FEATURE ENGINEERING
# ---------------------------------------------------------

def create_date_features(df, log):
    """
    Automatically create useful analytical features
    from detected date/time columns.
    """

    date_keywords = [
        "date",
        "time",
        "timestamp",
        "datetime"
    ]

    date_columns = []

    for column in df.columns:

        if pd.api.types.is_datetime64_any_dtype(
            df[column]
        ):
            date_columns.append(column)

        elif any(
            keyword in column.lower()
            for keyword in date_keywords
        ):

            converted = pd.to_datetime(
                df[column],
                errors="coerce",
                format="mixed"
            )

            success_rate = (
                converted.notna().mean()
            )

            if success_rate >= 0.70:

                df[column] = converted

                date_columns.append(column)

    for column in date_columns:

        prefix = column.replace(
            "_date",
            ""
        ).replace(
            "_time",
            ""
        )

        # Year
        feature_name = f"{prefix}_year"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column].dt.year
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract year",
                "rows_affected": len(df)
            })

        # Month
        feature_name = f"{prefix}_month"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column].dt.month
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract month number",
                "rows_affected": len(df)
            })

        # Month name
        feature_name = f"{prefix}_month_name"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column]
                .dt.month_name()
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract month name",
                "rows_affected": len(df)
            })

        # Quarter
        feature_name = f"{prefix}_quarter"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column]
                .dt.quarter
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract quarter",
                "rows_affected": len(df)
            })

        # Day
        feature_name = f"{prefix}_day"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column].dt.day
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract day of month",
                "rows_affected": len(df)
            })

        # Day of week
        feature_name = f"{prefix}_day_of_week"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column].dt.dayofweek + 1
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": (
                    "Extract day of week "
                    "(Monday=1, Sunday=7)"
                ),
                "rows_affected": len(df)
            })

        # Day name
        feature_name = f"{prefix}_day_name"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column]
                .dt.day_name()
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract day name",
                "rows_affected": len(df)
            })

        # Weekend flag
        feature_name = f"{prefix}_is_weekend"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column]
                .dt.dayofweek
                .isin([5, 6])
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": (
                    "Saturday/Sunday = True"
                ),
                "rows_affected": len(df)
            })

        # Week of year
        feature_name = f"{prefix}_week_of_year"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column]
                .dt.isocalendar()
                .week
                .astype("Int64")
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract ISO week number",
                "rows_affected": len(df)
            })

        # Hour
        feature_name = f"{prefix}_hour"

        if feature_name not in df.columns:

            df[feature_name] = (
                df[column].dt.hour
            )

            log.append({
                "feature": feature_name,
                "source_column": column,
                "logic": "Extract hour",
                "rows_affected": len(df)
            })

    return df


# ---------------------------------------------------------
# PRICE / FREIGHT FEATURES
# ---------------------------------------------------------

def create_transaction_features(df, log):
    """
    Create business-oriented features when relevant
    numeric columns are available.
    """

    numeric_columns = (
        df.select_dtypes(
            include=np.number
        ).columns.tolist()
    )

    # -----------------------------------------------------
    # PRICE + FREIGHT
    # -----------------------------------------------------

    if (
        "price" in df.columns
        and
        "freight_value" in df.columns
    ):

        # Total transaction value
        if "total_item_value" not in df.columns:

            df["total_item_value"] = (
                df["price"]
                + df["freight_value"]
            )

            log.append({
                "feature": "total_item_value",
                "source_column": (
                    "price + freight_value"
                ),
                "logic": (
                    "Product price plus freight"
                ),
                "rows_affected": len(df)
            })

        # Freight percentage of price
        if "freight_to_price_ratio" not in df.columns:

            df["freight_to_price_ratio"] = np.where(
                df["price"] != 0,
                df["freight_value"]
                / df["price"],
                np.nan
            )

            log.append({
                "feature": "freight_to_price_ratio",
                "source_column": (
                    "freight_value / price"
                ),
                "logic": (
                    "Freight cost relative to "
                    "product price"
                ),
                "rows_affected": len(df)
            })

        # Freight percentage
        if "freight_percentage" not in df.columns:

            df["freight_percentage"] = np.where(
                df["total_item_value"] != 0,
                (
                    df["freight_value"]
                    / df["total_item_value"]
                ) * 100,
                np.nan
            )

            log.append({
                "feature": "freight_percentage",
                "source_column": (
                    "freight_value / "
                    "total_item_value"
                ),
                "logic": (
                    "Freight as percentage "
                    "of total value"
                ),
                "rows_affected": len(df)
            })


# ---------------------------------------------------------
# PRICE SEGMENTATION
# ---------------------------------------------------------

def create_price_segments(df, log):
    """
    Automatically segment price into interpretable
    business bands.
    """

    if "price" not in df.columns:
        return

    if "price_segment" in df.columns:
        return

    try:

        df["price_segment"] = pd.qcut(
            df["price"],
            q=4,
            labels=[
                "Low",
                "Medium",
                "High",
                "Premium"
            ],
            duplicates="drop"
        )

        log.append({
            "feature": "price_segment",
            "source_column": "price",
            "logic": (
                "Quartile-based price segmentation"
            ),
            "rows_affected": len(df)
        })

    except Exception:

        pass


# ---------------------------------------------------------
# FREIGHT SEGMENTATION
# ---------------------------------------------------------

def create_freight_segments(df, log):
    """
    Automatically segment freight costs.
    """

    if "freight_value" not in df.columns:
        return

    if "freight_segment" in df.columns:
        return

    try:

        df["freight_segment"] = pd.qcut(
            df["freight_value"],
            q=4,
            labels=[
                "Low",
                "Medium",
                "High",
                "Very High"
            ],
            duplicates="drop"
        )

        log.append({
            "feature": "freight_segment",
            "source_column": "freight_value",
            "logic": (
                "Quartile-based freight segmentation"
            ),
            "rows_affected": len(df)
        })

    except Exception:

        pass


# ---------------------------------------------------------
# ORDER STRUCTURE FEATURES
# ---------------------------------------------------------

def create_order_features(df, log):
    """
    Create order-level analytical features when
    transaction identifiers are available.
    """

    # Items per order
    if (
        "order_id" in df.columns
        and
        "order_item_id" in df.columns
    ):

        if "items_per_order" not in df.columns:

            order_counts = (
                df.groupby("order_id")
                ["order_item_id"]
                .transform("count")
            )

            df["items_per_order"] = (
                order_counts
            )

            log.append({
                "feature": "items_per_order",
                "source_column": (
                    "order_id + order_item_id"
                ),
                "logic": (
                    "Number of items in each order"
                ),
                "rows_affected": len(df)
            })

    # Seller order-item count
    if (
        "seller_id" in df.columns
        and
        "order_id" in df.columns
    ):

        if "seller_order_count" not in df.columns:

            seller_counts = (
                df.groupby("seller_id")
                ["order_id"]
                .transform("count")
            )

            df["seller_order_count"] = (
                seller_counts
            )

            log.append({
                "feature": "seller_order_count",
                "source_column": (
                    "seller_id + order_id"
                ),
                "logic": (
                    "Number of order items "
                    "associated with seller"
                ),
                "rows_affected": len(df)
            })


# ---------------------------------------------------------
# HIGH VALUE FLAG
# ---------------------------------------------------------

def create_high_value_flag(df, log):
    """
    Flag unusually high-value transactions.
    """

    if "total_item_value" not in df.columns:
        return

    if "high_value_flag" in df.columns:
        return

    threshold = df[
        "total_item_value"
    ].quantile(0.90)

    df["high_value_flag"] = (
        df["total_item_value"]
        >= threshold
    )

    log.append({
        "feature": "high_value_flag",
        "source_column": "total_item_value",
        "logic": (
            "True when transaction is "
            "at or above 90th percentile"
        ),
        "rows_affected": int(
            df["high_value_flag"].sum()
        )
    })


# ---------------------------------------------------------
# MAIN FEATURE ENGINE
# ---------------------------------------------------------

def engineer_features(df):

    log = []

    original_columns = df.columns.tolist()

    # 1. Date/time intelligence
    df = create_date_features(
        df,
        log
    )

    # 2. Transaction intelligence
    create_transaction_features(
        df,
        log
    )

    # 3. Price segmentation
    create_price_segments(
        df,
        log
    )

    # 4. Freight segmentation
    create_freight_segments(
        df,
        log
    )

    # 5. Order structure
    create_order_features(
        df,
        log
    )

    # 6. High-value detection
    create_high_value_flag(
        df,
        log
    )

    return df, log, original_columns


# ---------------------------------------------------------
# SAVE OUTPUTS
# ---------------------------------------------------------

def save_outputs(df, log):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    log_df = pd.DataFrame(log)

    log_df.to_csv(
        FEATURE_LOG_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ---------------------------------------------------------
# PRINT REPORT
# ---------------------------------------------------------

def print_feature_report(
    original_columns,
    df,
    log
):

    new_columns = [
        column
        for column in df.columns
        if column not in original_columns
    ]

    print("\n")

    print("=" * 75)

    print(
        "           ADIS FEATURE ENGINEERING REPORT"
    )

    print("=" * 75)

    print(
        f"\nOriginal columns:     "
        f"{len(original_columns)}"
    )

    print(
        f"Final columns:        "
        f"{len(df.columns)}"
    )

    print(
        f"New features created: "
        f"{len(new_columns)}"
    )

    print("\nNEW FEATURES")

    print("-" * 75)

    for feature in new_columns:
        print(f"  - {feature}")

    print("\nFEATURE ENGINEERING ACTIONS")

    print("-" * 75)

    for item in log:

        print(
            f"{item['feature']:<30} | "
            f"{item['logic']}"
        )

    print("\n")

    print("=" * 75)

    print(
        "        FEATURE ENGINEERING COMPLETE"
    )

    print("=" * 75)

    print(
        "\nFeatured dataset saved to:"
    )

    print(OUTPUT_FILE)

    print(
        "\nFeature engineering log saved to:"
    )

    print(FEATURE_LOG_FILE)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "ADIS AUTONOMOUS FEATURE ENGINEERING ENGINE"
    )

    print("-" * 75)

    try:

        # Load cleaned dataset
        df = pd.read_csv(
            INPUT_FILE
        )

        print(
            f"Dataset loaded: "
            f"{len(df):,} rows x "
            f"{len(df.columns)} columns"
        )

        # Run feature engineering
        featured_df, log, original_columns = (
            engineer_features(df.copy())
        )

        # Save results
        save_outputs(
            featured_df,
            log
        )

        # Print report
        print_feature_report(
            original_columns,
            featured_df,
            log
        )

    except Exception as error:

        print("\nERROR:")
        print(error)