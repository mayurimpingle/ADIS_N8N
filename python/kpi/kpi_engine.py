from pathlib import Path
import pandas as pd
import numpy as np
import json
import sys


# ---------------------------------------------------------
# WINDOWS / UTF-8 OUTPUT FIX
# ---------------------------------------------------------

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------
# ADIS AUTONOMOUS KPI ENGINE
# ---------------------------------------------------------

INPUT_FILE = (
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\data\processed"
    r"\featured_dataset.csv"
)

OUTPUT_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\reports\kpi"
)

KPI_JSON_FILE = (
    OUTPUT_DIR /
    "kpi_report.json"
)

KPI_CSV_FILE = (
    OUTPUT_DIR /
    "kpi_summary.csv"
)


# ---------------------------------------------------------
# KPI STORAGE
# ---------------------------------------------------------

def add_kpi(
    results,
    name,
    value,
    category,
    description,
    source_columns=None
):
    """
    Add one KPI to the KPI result collection.
    """

    if source_columns is None:
        source_columns = []

    results.append({
        "kpi": name,
        "value": value,
        "category": category,
        "description": description,
        "source_columns": ", ".join(
            source_columns
        )
    })


# ---------------------------------------------------------
# DATASET KPIs
# ---------------------------------------------------------

def calculate_dataset_kpis(df, results):
    """
    Calculate general dataset KPIs.
    """

    add_kpi(
        results,
        "Total Rows",
        int(len(df)),
        "Dataset",
        "Total number of records in the dataset"
    )

    add_kpi(
        results,
        "Total Columns",
        int(len(df.columns)),
        "Dataset",
        "Total number of columns in the dataset"
    )

    add_kpi(
        results,
        "Missing Values",
        int(df.isna().sum().sum()),
        "Data Quality",
        "Total missing values across the dataset"
    )

    add_kpi(
        results,
        "Duplicate Rows",
        int(df.duplicated().sum()),
        "Data Quality",
        "Total completely duplicated rows"
    )


# ---------------------------------------------------------
# ORDER KPIs
# ---------------------------------------------------------

def calculate_order_kpis(df, results):
    """
    Calculate order-related KPIs when order_id exists.
    """

    if "order_id" not in df.columns:
        return

    unique_orders = int(
        df["order_id"].nunique(
            dropna=True
        )
    )

    add_kpi(
        results,
        "Unique Orders",
        unique_orders,
        "Orders",
        "Number of unique orders",
        ["order_id"]
    )

    if len(df) > 0:

        average_items = (
            len(df)
            / unique_orders
            if unique_orders > 0
            else 0
        )

        add_kpi(
            results,
            "Average Items per Order",
            round(
                average_items,
                4
            ),
            "Orders",
            "Average number of order items per order",
            ["order_id", "order_item_id"]
        )


# ---------------------------------------------------------
# PRODUCT KPIs
# ---------------------------------------------------------

def calculate_product_kpis(df, results):
    """
    Calculate product-related KPIs.
    """

    if "product_id" not in df.columns:
        return

    unique_products = int(
        df["product_id"].nunique(
            dropna=True
        )
    )

    add_kpi(
        results,
        "Unique Products",
        unique_products,
        "Products",
        "Number of unique products",
        ["product_id"]
    )


# ---------------------------------------------------------
# SELLER KPIs
# ---------------------------------------------------------

def calculate_seller_kpis(df, results):
    """
    Calculate seller-related KPIs.
    """

    if "seller_id" not in df.columns:
        return

    unique_sellers = int(
        df["seller_id"].nunique(
            dropna=True
        )
    )

    add_kpi(
        results,
        "Unique Sellers",
        unique_sellers,
        "Sellers",
        "Number of unique sellers",
        ["seller_id"]
    )


# ---------------------------------------------------------
# PRICE KPIs
# ---------------------------------------------------------

def calculate_price_kpis(df, results):
    """
    Calculate price-related KPIs.
    """

    if "price" not in df.columns:
        return

    series = df["price"].dropna()

    if len(series) == 0:
        return

    add_kpi(
        results,
        "Average Price",
        round(
            float(series.mean()),
            2
        ),
        "Financial",
        "Average product price",
        ["price"]
    )

    add_kpi(
        results,
        "Median Price",
        round(
            float(series.median()),
            2
        ),
        "Financial",
        "Median product price",
        ["price"]
    )

    add_kpi(
        results,
        "Minimum Price",
        round(
            float(series.min()),
            2
        ),
        "Financial",
        "Minimum observed product price",
        ["price"]
    )

    add_kpi(
        results,
        "Maximum Price",
        round(
            float(series.max()),
            2
        ),
        "Financial",
        "Maximum observed product price",
        ["price"]
    )


# ---------------------------------------------------------
# FREIGHT KPIs
# ---------------------------------------------------------

def calculate_freight_kpis(df, results):
    """
    Calculate freight-related KPIs.
    """

    if "freight_value" not in df.columns:
        return

    series = df["freight_value"].dropna()

    if len(series) == 0:
        return

    add_kpi(
        results,
        "Average Freight Value",
        round(
            float(series.mean()),
            2
        ),
        "Logistics",
        "Average freight cost per order item",
        ["freight_value"]
    )

    add_kpi(
        results,
        "Median Freight Value",
        round(
            float(series.median()),
            2
        ),
        "Logistics",
        "Median freight cost per order item",
        ["freight_value"]
    )

    add_kpi(
        results,
        "Maximum Freight Value",
        round(
            float(series.max()),
            2
        ),
        "Logistics",
        "Maximum observed freight cost",
        ["freight_value"]
    )


# ---------------------------------------------------------
# TRANSACTION VALUE KPIs
# ---------------------------------------------------------

def calculate_value_kpis(df, results):
    """
    Calculate transaction value KPIs.
    """

    if "total_item_value" in df.columns:

        series = (
            df["total_item_value"]
            .dropna()
        )

        if len(series) > 0:

            total_value = float(
                series.sum()
            )

            average_value = float(
                series.mean()
            )

            median_value = float(
                series.median()
            )

            add_kpi(
                results,
                "Total Transaction Value",
                round(
                    total_value,
                    2
                ),
                "Financial",
                "Sum of product price and freight across all records",
                ["total_item_value"]
            )

            add_kpi(
                results,
                "Average Transaction Value",
                round(
                    average_value,
                    2
                ),
                "Financial",
                "Average product plus freight value",
                ["total_item_value"]
            )

            add_kpi(
                results,
                "Median Transaction Value",
                round(
                    median_value,
                    2
                ),
                "Financial",
                "Median product plus freight value",
                ["total_item_value"]
            )


# ---------------------------------------------------------
# FREIGHT RATIO KPIs
# ---------------------------------------------------------

def calculate_ratio_kpis(df, results):
    """
    Calculate freight ratio KPIs.
    """

    if "freight_to_price_ratio" in df.columns:

        series = (
            df["freight_to_price_ratio"]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .dropna()
        )

        if len(series) > 0:

            add_kpi(
                results,
                "Average Freight to Price Ratio",
                round(
                    float(series.mean()),
                    4
                ),
                "Logistics",
                "Average freight cost relative to product price",
                ["freight_to_price_ratio"]
            )

    if "freight_percentage" in df.columns:

        series = (
            df["freight_percentage"]
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .dropna()
        )

        if len(series) > 0:

            add_kpi(
                results,
                "Average Freight Percentage",
                round(
                    float(series.mean()),
                    2
                ),
                "Logistics",
                "Average freight percentage of total item value",
                ["freight_percentage"]
            )


# ---------------------------------------------------------
# HIGH VALUE KPIs
# ---------------------------------------------------------

def calculate_high_value_kpis(df, results):
    """
    Calculate high-value transaction KPIs.
    """

    if "high_value_flag" not in df.columns:
        return

    total_records = len(df)

    high_value_count = int(
        df["high_value_flag"].sum()
    )

    high_value_rate = (
        high_value_count
        / total_records
        * 100
        if total_records > 0
        else 0
    )

    add_kpi(
        results,
        "High Value Transactions",
        high_value_count,
        "Transaction Mix",
        "Number of transactions at or above the 90th percentile",
        ["high_value_flag"]
    )

    add_kpi(
        results,
        "High Value Transaction Rate",
        round(
            high_value_rate,
            2
        ),
        "Transaction Mix",
        "Percentage of transactions classified as high value",
        ["high_value_flag"]
    )


# ---------------------------------------------------------
# SELLER CONCENTRATION
# ---------------------------------------------------------

def calculate_seller_concentration(
    df,
    results
):
    """
    Calculate seller concentration when seller
    and transaction value are available.
    """

    if (
        "seller_id" not in df.columns
        or
        "total_item_value" not in df.columns
    ):
        return

    seller_values = (
        df.groupby("seller_id")
        ["total_item_value"]
        .sum()
        .sort_values(
            ascending=False
        )
    )

    if len(seller_values) == 0:
        return

    top_10_count = max(
        1,
        int(
            np.ceil(
                len(seller_values)
                * 0.10
            )
        )
    )

    top_10_value = float(
        seller_values
        .head(top_10_count)
        .sum()
    )

    total_value = float(
        seller_values.sum()
    )

    concentration = (
        top_10_value
        / total_value
        * 100
        if total_value > 0
        else 0
    )

    add_kpi(
        results,
        "Top 10 Percent Seller Value Concentration",
        round(
            concentration,
            2
        ),
        "Seller Concentration",
        "Percentage of transaction value generated by the top 10 percent of sellers",
        ["seller_id", "total_item_value"]
    )


# ---------------------------------------------------------
# TIME KPIs
# ---------------------------------------------------------

def calculate_time_kpis(df, results):
    """
    Calculate time coverage KPIs.
    """

    date_columns = [
        column
        for column in df.columns
        if (
            pd.api.types.is_datetime64_any_dtype(
                df[column]
            )
        )
    ]

    for column in date_columns:

        series = df[column].dropna()

        if len(series) == 0:
            continue

        start_date = series.min()
        end_date = series.max()

        days = int(
            (
                end_date
                - start_date
            ).days
        )

        add_kpi(
            results,
            f"{column} Coverage Days",
            days,
            "Time",
            (
                f"Number of days covered by "
                f"{column}"
            ),
            [column]
        )


# ---------------------------------------------------------
# KPI ENGINE
# ---------------------------------------------------------

def calculate_all_kpis(df):

    results = []

    calculate_dataset_kpis(
        df,
        results
    )

    calculate_order_kpis(
        df,
        results
    )

    calculate_product_kpis(
        df,
        results
    )

    calculate_seller_kpis(
        df,
        results
    )

    calculate_price_kpis(
        df,
        results
    )

    calculate_freight_kpis(
        df,
        results
    )

    calculate_value_kpis(
        df,
        results
    )

    calculate_ratio_kpis(
        df,
        results
    )

    calculate_high_value_kpis(
        df,
        results
    )

    calculate_seller_concentration(
        df,
        results
    )

    calculate_time_kpis(
        df,
        results
    )

    return results


# ---------------------------------------------------------
# SAVE KPI REPORT
# ---------------------------------------------------------

def save_kpi_report(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # JSON
    with open(
        KPI_JSON_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    # CSV
    kpi_df = pd.DataFrame(
        results
    )

    kpi_df.to_csv(
        KPI_CSV_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ---------------------------------------------------------
# PRINT KPI REPORT
# ---------------------------------------------------------

def print_kpi_report(results):

    print("\n")

    print("=" * 80)

    print(
        "                 ADIS KPI ENGINE REPORT"
    )

    print("=" * 80)

    print(
        f"\nTotal KPIs generated: "
        f"{len(results)}"
    )

    current_category = None

    for item in results:

        category = item["category"]

        if category != current_category:

            print("\n")
            print(
                f"[ {category.upper()} ]"
            )

            print("-" * 80)

            current_category = category

        print(
            f"{item['kpi']:<42}"
            f": {item['value']}"
        )

    print("\n")

    print("=" * 80)

    print(
        "                    KPI ENGINE COMPLETE"
    )

    print("=" * 80)

    print(
        "\nKPI JSON report saved to:"
    )

    print(KPI_JSON_FILE)

    print(
        "\nKPI CSV summary saved to:"
    )

    print(KPI_CSV_FILE)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "ADIS AUTONOMOUS KPI ENGINE"
    )

    print("-" * 80)

    try:

        # Load featured dataset
        df = pd.read_csv(
            INPUT_FILE
        )

        # Convert date columns
        for column in df.columns:

            if (
                "date" in column.lower()
                or
                "time" in column.lower()
            ):

                converted = pd.to_datetime(
                    df[column],
                    errors="coerce",
                    format="mixed"
                )

                if (
                    converted.notna().mean()
                    >= 0.70
                ):

                    df[column] = converted

        print(
            f"Dataset loaded: "
            f"{len(df):,} rows x "
            f"{len(df.columns)} columns"
        )

        # Calculate KPIs
        results = calculate_all_kpis(
            df
        )

        # Save reports
        save_kpi_report(
            results
        )

        # Display report
        print_kpi_report(
            results
        )

    except Exception as error:

        print("\nERROR:")
        print(error)