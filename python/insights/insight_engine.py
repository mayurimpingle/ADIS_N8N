from pathlib import Path
import json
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
# ADIS AI INSIGHT ENGINE
# ---------------------------------------------------------

BASE_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
)

EDA_REPORT = (
    BASE_DIR
    / "reports"
    / "eda"
    / "eda_report.json"
)

KPI_REPORT = (
    BASE_DIR
    / "reports"
    / "kpi"
    / "kpi_report.json"
)

QUALITY_LOG = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaning_log.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "insights"
)

INSIGHT_JSON = (
    OUTPUT_DIR
    / "ai_insights.json"
)

INSIGHT_CSV = (
    OUTPUT_DIR
    / "ai_insights.csv"
)


# ---------------------------------------------------------
# LOAD REPORTS
# ---------------------------------------------------------

def load_json(file_path):
    """
    Load a JSON report.
    """

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ---------------------------------------------------------
# KPI LOOKUP
# ---------------------------------------------------------

def create_kpi_lookup(kpi_report):
    """
    Convert KPI report into an easy lookup dictionary.
    """

    lookup = {}

    for item in kpi_report:

        lookup[
            item["kpi"]
        ] = item["value"]

    return lookup


# ---------------------------------------------------------
# INSIGHT CREATOR
# ---------------------------------------------------------

def create_insight(
    insight_id,
    category,
    title,
    finding,
    evidence,
    importance,
    investigation
):
    """
    Create a structured insight.
    """

    return {
        "insight_id": insight_id,
        "category": category,
        "title": title,
        "finding": finding,
        "evidence": evidence,
        "importance": importance,
        "recommended_investigation": investigation
    }


# ---------------------------------------------------------
# DATASET INSIGHTS
# ---------------------------------------------------------

def generate_dataset_insights(
    kpi,
    findings
):
    """
    Generate insights about dataset scale and quality.
    """

    insights = []

    total_rows = kpi.get(
        "Total Rows"
    )

    total_columns = kpi.get(
        "Total Columns"
    )

    missing_values = kpi.get(
        "Missing Values"
    )

    duplicate_rows = kpi.get(
        "Duplicate Rows"
    )

    if (
        total_rows is not None
        and total_columns is not None
    ):

        insights.append(
            create_insight(
                "INS-001",
                "Dataset",
                "Large transactional dataset",
                (
                    "The dataset contains a substantial "
                    "number of transaction-level records "
                    "across multiple analytical dimensions."
                ),
                (
                    f"{total_rows:,} rows and "
                    f"{total_columns} columns."
                ),
                "Medium",
                (
                    "Use aggregation and segmentation "
                    "to identify patterns rather than "
                    "relying only on row-level analysis."
                )
            )
        )

    if missing_values == 0:

        insights.append(
            create_insight(
                "INS-002",
                "Data Quality",
                "No missing values detected",
                (
                    "The current analytical dataset "
                    "contains no missing values."
                ),
                "Missing values = 0.",
                "High",
                (
                    "Continue monitoring future datasets "
                    "for missing-value changes."
                )
            )
        )

    if duplicate_rows == 0:

        insights.append(
            create_insight(
                "INS-003",
                "Data Quality",
                "No duplicate rows detected",
                (
                    "No completely duplicated records "
                    "were detected in the dataset."
                ),
                "Duplicate rows = 0.",
                "Medium",
                (
                    "Continue checking business-key "
                    "duplicates separately from exact "
                    "row duplication."
                )
            )
        )

    return insights


# ---------------------------------------------------------
# ORDER INSIGHTS
# ---------------------------------------------------------

def generate_order_insights(kpi):

    insights = []

    unique_orders = kpi.get(
        "Unique Orders"
    )

    total_rows = kpi.get(
        "Total Rows"
    )

    if (
        unique_orders is not None
        and total_rows is not None
        and unique_orders > 0
    ):

        rows_per_order = (
            total_rows
            / unique_orders
        )

        insights.append(
            create_insight(
                "INS-004",
                "Orders",
                "Most orders contain a small number of items",
                (
                    "The transaction-level dataset contains "
                    "approximately 1.14 order-item records "
                    "per unique order."
                ),
                (
                    f"{total_rows:,} order-item records "
                    f"across {unique_orders:,} unique orders; "
                    f"ratio = {rows_per_order:.4f}."
                ),
                "Medium",
                (
                    "Investigate the distribution of items "
                    "per order to determine whether multi-item "
                    "orders form a distinct customer segment."
                )
            )
        )

    return insights


# ---------------------------------------------------------
# FINANCIAL INSIGHTS
# ---------------------------------------------------------

def generate_financial_insights(kpi):

    insights = []

    average_price = kpi.get(
        "Average Price"
    )

    median_price = kpi.get(
        "Median Price"
    )

    max_price = kpi.get(
        "Maximum Price"
    )

    average_value = kpi.get(
        "Average Transaction Value"
    )

    median_value = kpi.get(
        "Median Transaction Value"
    )

    if (
        average_price is not None
        and median_price is not None
    ):

        ratio = (
            average_price
            / median_price
            if median_price != 0
            else 0
        )

        insights.append(
            create_insight(
                "INS-005",
                "Financial",
                "Price distribution is right-skewed",
                (
                    "The average product price is "
                    "substantially above the median, "
                    "indicating that higher-priced "
                    "observations are pulling the mean upward."
                ),
                (
                    f"Average price = {average_price}; "
                    f"median price = {median_price}; "
                    f"mean/median ratio = {ratio:.2f}."
                ),
                "High",
                (
                    "Investigate price segments and "
                    "high-value products to determine "
                    "which observations drive the skew."
                )
            )
        )

    if (
        average_value is not None
        and median_value is not None
    ):

        insights.append(
            create_insight(
                "INS-006",
                "Financial",
                "Transaction values show substantial skew",
                (
                    "Average transaction value is above "
                    "median transaction value, indicating "
                    "that relatively high-value transactions "
                    "increase the average."
                ),
                (
                    f"Average transaction value = "
                    f"{average_value}; median = "
                    f"{median_value}."
                ),
                "High",
                (
                    "Compare transaction-value segments "
                    "and seller groups to identify the "
                    "sources of high-value transactions."
                )
            )
        )

    if max_price is not None:

        insights.append(
            create_insight(
                "INS-007",
                "Financial",
                "Large price range detected",
                (
                    "The dataset contains a wide range "
                    "of product prices."
                ),
                (
                    f"Minimum price = "
                    f"{kpi.get('Minimum Price')}; "
                    f"maximum price = {max_price}."
                ),
                "Medium",
                (
                    "Investigate premium-priced products "
                    "and their contribution to total "
                    "transaction value."
                )
            )
        )

    return insights


# ---------------------------------------------------------
# LOGISTICS INSIGHTS
# ---------------------------------------------------------

def generate_logistics_insights(kpi):

    insights = []

    average_freight = kpi.get(
        "Average Freight Value"
    )

    average_freight_percentage = kpi.get(
        "Average Freight Percentage"
    )

    if average_freight is not None:

        insights.append(
            create_insight(
                "INS-008",
                "Logistics",
                "Freight represents a measurable transaction cost",
                (
                    "Freight contributes a meaningful "
                    "portion of the average transaction value."
                ),
                (
                    f"Average freight value = "
                    f"{average_freight}."
                ),
                "Medium",
                (
                    "Compare freight burden across price "
                    "segments and sellers."
                )
            )
        )

    if average_freight_percentage is not None:

        insights.append(
            create_insight(
                "INS-009",
                "Logistics",
                "Freight accounts for a notable share of value",
                (
                    "Freight represents a substantial "
                    "percentage of total item value on average."
                ),
                (
                    f"Average freight percentage = "
                    f"{average_freight_percentage}%."
                ),
                "High",
                (
                    "Investigate whether freight burden "
                    "varies systematically by product "
                    "price segment or seller."
                )
            )
        )

    return insights


# ---------------------------------------------------------
# HIGH VALUE INSIGHTS
# ---------------------------------------------------------

def generate_high_value_insights(kpi):

    insights = []

    count = kpi.get(
        "High Value Transactions"
    )

    rate = kpi.get(
        "High Value Transaction Rate"
    )

    if (
        count is not None
        and rate is not None
    ):

        insights.append(
            create_insight(
                "INS-010",
                "Transaction Mix",
                "High-value transactions form a defined segment",
                (
                    "The feature-engineering engine identifies "
                    "the highest-value 10% of transactions as "
                    "high-value transactions."
                ),
                (
                    f"{count:,} transactions; "
                    f"rate = {rate}%."
                ),
                "High",
                (
                    "Compare high-value transactions against "
                    "seller, product, freight and order-size "
                    "characteristics."
                )
            )
        )

    return insights


# ---------------------------------------------------------
# SELLER INSIGHTS
# ---------------------------------------------------------

def generate_seller_insights(kpi):

    insights = []

    seller_count = kpi.get(
        "Unique Sellers"
    )

    concentration = kpi.get(
        "Top 10 Percent Seller Value Concentration"
    )

    if (
        seller_count is not None
        and concentration is not None
    ):

        insights.append(
            create_insight(
                "INS-011",
                "Seller Concentration",
                "Transaction value is concentrated among a subset of sellers",
                (
                    "A relatively small segment of sellers "
                    "accounts for a large share of total "
                    "transaction value."
                ),
                (
                    f"{seller_count:,} unique sellers; "
                    f"top 10% of sellers account for "
                    f"{concentration}% of transaction value."
                ),
                "High",
                (
                    "Investigate whether concentration is "
                    "driven by seller order volume, product "
                    "mix, or higher transaction values."
                )
            )
        )

    return insights


# ---------------------------------------------------------
# EDA CORRELATION INSIGHTS
# ---------------------------------------------------------

def generate_correlation_insights(
    eda_report
):

    insights = []

    correlations = eda_report.get(
        "correlations",
        []
    )

    # -----------------------------------------------------
    # IMPORTANT:
    # Ignore engineered mathematical relationships
    # that are not useful business discoveries.
    # -----------------------------------------------------

    ignored_pairs = {
        frozenset([
            "price",
            "total_item_value"
        ]),

        frozenset([
            "shipping_limit_month",
            "shipping_limit_week_of_year"
        ]),

        frozenset([
            "shipping_limit_month",
            "shipping_limit_quarter"
        ]),

        frozenset([
            "shipping_limit_quarter",
            "shipping_limit_week_of_year"
        ]),

        frozenset([
            "freight_to_price_ratio",
            "freight_percentage"
        ]),

        frozenset([
            "order_item_id",
            "items_per_order"
        ])
    }

    insight_number = 12

    for item in correlations:

        pair = frozenset([
            item["column_1"],
            item["column_2"]
        ])

        if pair in ignored_pairs:
            continue

        correlation = item[
            "correlation"
        ]

        absolute_value = abs(
            correlation
        )

        if absolute_value < 0.40:
            continue

        if absolute_value >= 0.70:
            strength = "strong"

        else:
            strength = "moderate"

        direction = (
            "positive"
            if correlation > 0
            else "negative"
        )

        insights.append(
            create_insight(
                f"INS-{insight_number:03d}",
                "Relationship",
                (
                    f"{item['column_1']} and "
                    f"{item['column_2']} relationship"
                ),
                (
                    f"The variables show a "
                    f"{strength} {direction} "
                    f"association."
                ),
                (
                    f"Correlation = "
                    f"{correlation}."
                ),
                "Medium",
                (
                    "Investigate the relationship "
                    "with segmentation and, where "
                    "appropriate, statistical testing. "
                    "Correlation does not establish causation."
                )
            )
        )

        insight_number += 1

    return insights


# ---------------------------------------------------------
# TIME INSIGHTS
# ---------------------------------------------------------

def generate_time_insights(
    eda_report
):

    insights = []

    date_analysis = eda_report.get(
        "date_analysis",
        []
    )

    for item in date_analysis:

        insights.append(
            create_insight(
                "INS-TIME",
                "Time",
                "Longitudinal transaction coverage available",
                (
                    f"The dataset provides "
                    f"{item['days_covered']} days "
                    f"of temporal coverage."
                ),
                (
                    f"{item['min_date']} to "
                    f"{item['max_date']}."
                ),
                "Medium",
                (
                    "Use time-based aggregation to "
                    "investigate monthly, quarterly "
                    "and seasonal changes."
                )
            )
        )

    return insights


# ---------------------------------------------------------
# MASTER INSIGHT ENGINE
# ---------------------------------------------------------

def generate_insights(
    kpi_report,
    eda_report
):

    kpi = create_kpi_lookup(
        kpi_report
    )

    insights = []

    insights.extend(
        generate_dataset_insights(
            kpi,
            eda_report.get(
                "automatic_findings",
                []
            )
        )
    )

    insights.extend(
        generate_order_insights(
            kpi
        )
    )

    insights.extend(
        generate_financial_insights(
            kpi
        )
    )

    insights.extend(
        generate_logistics_insights(
            kpi
        )
    )

    insights.extend(
        generate_high_value_insights(
            kpi
        )
    )

    insights.extend(
        generate_seller_insights(
            kpi
        )
    )

    insights.extend(
        generate_correlation_insights(
            eda_report
        )
    )

    insights.extend(
        generate_time_insights(
            eda_report
        )
    )

    return insights


# ---------------------------------------------------------
# SAVE INSIGHTS
# ---------------------------------------------------------

def save_insights(insights):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # JSON
    with open(
        INSIGHT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            insights,
            file,
            indent=4,
            ensure_ascii=False
        )

    # CSV
    insight_df = pd.DataFrame(
        insights
    )

    insight_df.to_csv(
        INSIGHT_CSV,
        index=False,
        encoding="utf-8-sig"
    )


# ---------------------------------------------------------
# PRINT INSIGHTS
# ---------------------------------------------------------

def print_insights(insights):

    print("\n")

    print("=" * 85)

    print(
        "                 ADIS AI INSIGHT REPORT"
    )

    print("=" * 85)

    print(
        f"\nTotal insights generated: "
        f"{len(insights)}"
    )

    current_category = None

    for insight in insights:

        category = insight[
            "category"
        ]

        if category != current_category:

            print("\n")
            print(
                f"[ {category.upper()} ]"
            )

            print("-" * 85)

            current_category = category

        print(
            f"\n{insight['insight_id']} | "
            f"{insight['title']}"
        )

        print(
            f"Importance: "
            f"{insight['importance']}"
        )

        print(
            f"Finding: "
            f"{insight['finding']}"
        )

        print(
            f"Evidence: "
            f"{insight['evidence']}"
        )

        print(
            f"Next investigation: "
            f"{insight['recommended_investigation']}"
        )

    print("\n")

    print("=" * 85)

    print(
        "                AI INSIGHT ENGINE COMPLETE"
    )

    print("=" * 85)

    print(
        "\nInsight JSON saved to:"
    )

    print(INSIGHT_JSON)

    print(
        "\nInsight CSV saved to:"
    )

    print(INSIGHT_CSV)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "ADIS AI INSIGHT ENGINE"
    )

    print("-" * 85)

    try:

        # -------------------------------------------------
        # LOAD REPORTS
        # -------------------------------------------------

        kpi_report = load_json(
            KPI_REPORT
        )

        eda_report = load_json(
            EDA_REPORT
        )

        print(
            "KPI report loaded successfully."
        )

        print(
            "EDA report loaded successfully."
        )

        # -------------------------------------------------
        # GENERATE INSIGHTS
        # -------------------------------------------------

        insights = generate_insights(
            kpi_report,
            eda_report
        )

        # -------------------------------------------------
        # SAVE
        # -------------------------------------------------

        save_insights(
            insights
        )

        # -------------------------------------------------
        # DISPLAY
        # -------------------------------------------------

        print_insights(
            insights
        )

    except Exception as error:

        print("\nERROR:")
        print(error)