from pathlib import Path
import json
import pandas as pd
import sys
from datetime import datetime


# ---------------------------------------------------------
# WINDOWS / UTF-8 OUTPUT FIX
# ---------------------------------------------------------

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------
# ADIS AUTOMATED REPORT ENGINE
# ---------------------------------------------------------

BASE_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
)

# ---------------------------------------------------------
# INPUT REPORTS
# ---------------------------------------------------------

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

INSIGHT_REPORT = (
    BASE_DIR
    / "reports"
    / "insights"
    / "ai_insights.json"
)

CLEANING_LOG = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaning_log.csv"
)

FEATURE_LOG = (
    BASE_DIR
    / "data"
    / "processed"
    / "feature_engineering_log.csv"
)

# ---------------------------------------------------------
# OUTPUT
# ---------------------------------------------------------

OUTPUT_DIR = (
    BASE_DIR
    / "reports"
    / "final"
)

REPORT_JSON = (
    OUTPUT_DIR
    / "adis_analysis_report.json"
)

REPORT_CSV = (
    OUTPUT_DIR
    / "adis_insights_summary.csv"
)

REPORT_HTML = (
    OUTPUT_DIR
    / "ADIS_Analysis_Report.html"
)


# ---------------------------------------------------------
# LOAD JSON
# ---------------------------------------------------------

def load_json(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required report not found: {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ---------------------------------------------------------
# LOAD CSV SAFELY
# ---------------------------------------------------------

def load_csv(file_path):

    if not file_path.exists():
        return pd.DataFrame()

    return pd.read_csv(
        file_path
    )


# ---------------------------------------------------------
# KPI LOOKUP
# ---------------------------------------------------------

def create_kpi_lookup(kpi_report):

    lookup = {}

    for item in kpi_report:

        lookup[
            item["kpi"]
        ] = item["value"]

    return lookup


# ---------------------------------------------------------
# EXECUTIVE SUMMARY
# ---------------------------------------------------------

def create_executive_summary(
    kpi,
    insights,
    eda
):

    summary = []

    total_rows = kpi.get(
        "Total Rows",
        0
    )

    total_columns = kpi.get(
        "Total Columns",
        0
    )

    unique_orders = kpi.get(
        "Unique Orders",
        0
    )

    unique_products = kpi.get(
        "Unique Products",
        0
    )

    unique_sellers = kpi.get(
        "Unique Sellers",
        0
    )

    transaction_value = kpi.get(
        "Total Transaction Value",
        0
    )

    high_value_rate = kpi.get(
        "High Value Transaction Rate",
        0
    )

    seller_concentration = kpi.get(
        "Top 10 Percent Seller Value Concentration",
        0
    )

    freight_percentage = kpi.get(
        "Average Freight Percentage",
        0
    )

    summary.append(
        (
            f"ADIS analyzed {total_rows:,} records "
            f"across {total_columns} columns."
        )
    )

    summary.append(
        (
            f"The dataset contains {unique_orders:,} "
            f"unique orders, {unique_products:,} "
            f"unique products and {unique_sellers:,} "
            f"unique sellers."
        )
    )

    summary.append(
        (
            f"Total transaction value is "
            f"{transaction_value:,.2f}."
        )
    )

    summary.append(
        (
            f"High-value transactions represent "
            f"{high_value_rate}% of records."
        )
    )

    summary.append(
        (
            f"The top 10% of sellers account for "
            f"{seller_concentration}% of transaction value."
        )
    )

    summary.append(
        (
            f"Average freight represents "
            f"{freight_percentage}% of total item value."
        )
    )

    summary.append(
        (
            f"ADIS generated {len(insights)} "
            f"structured analytical insights."
        )
    )

    return summary


# ---------------------------------------------------------
# DATA QUALITY SUMMARY
# ---------------------------------------------------------

def create_quality_summary(
    kpi,
    cleaning_log
):

    return {
        "missing_values": kpi.get(
            "Missing Values",
            0
        ),
        "duplicate_rows": kpi.get(
            "Duplicate Rows",
            0
        ),
        "cleaning_actions": len(
            cleaning_log
        )
    }


# ---------------------------------------------------------
# IMPORTANT INSIGHTS
# ---------------------------------------------------------

def select_important_insights(
    insights
):

    priority_order = {
        "High": 1,
        "Medium": 2,
        "Low": 3
    }

    sorted_insights = sorted(
        insights,
        key=lambda item:
        priority_order.get(
            item.get(
                "importance",
                "Medium"
            ),
            2
        )
    )

    return sorted_insights


# ---------------------------------------------------------
# REPORT OBJECT
# ---------------------------------------------------------

def build_report(
    eda_report,
    kpi_report,
    insights,
    cleaning_log,
    feature_log
):

    kpi = create_kpi_lookup(
        kpi_report
    )

    executive_summary = (
        create_executive_summary(
            kpi,
            insights,
            eda_report
        )
    )

    quality_summary = (
        create_quality_summary(
            kpi,
            cleaning_log
        )
    )

    important_insights = (
        select_important_insights(
            insights
        )
    )

    report = {

        "report_metadata": {
            "report_name": (
                "ADIS Automated Analysis Report"
            ),
            "generated_at": (
                datetime.now()
                .isoformat(
                    timespec="seconds"
                )
            ),
            "engine": "ADIS",
            "version": "1.0"
        },

        "executive_summary":
            executive_summary,

        "dataset_overview":
            eda_report.get(
                "overview",
                {}
            ),

        "data_quality":
            quality_summary,

        "kpis":
            kpi_report,

        "eda": {

            "numeric_analysis":
                eda_report.get(
                    "numeric_analysis",
                    []
                ),

            "categorical_analysis":
                eda_report.get(
                    "categorical_analysis",
                    []
                ),

            "date_analysis":
                eda_report.get(
                    "date_analysis",
                    []
                ),

            "correlations":
                eda_report.get(
                    "correlations",
                    []
                )
        },

        "important_insights":
            important_insights,

        "all_insights":
            insights,

        "cleaning_actions":
            cleaning_log,

        "feature_engineering_actions":
            feature_log,

        "charts":
            eda_report.get(
                "charts",
                []
            )
    }

    return report


# ---------------------------------------------------------
# SAVE JSON REPORT
# ---------------------------------------------------------

def save_json_report(report):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


# ---------------------------------------------------------
# SAVE INSIGHT CSV
# ---------------------------------------------------------

def save_insight_csv(insights):

    rows = []

    for item in insights:

        rows.append({
            "Insight ID":
                item.get(
                    "insight_id",
                    ""
                ),

            "Category":
                item.get(
                    "category",
                    ""
                ),

            "Title":
                item.get(
                    "title",
                    ""
                ),

            "Importance":
                item.get(
                    "importance",
                    ""
                ),

            "Finding":
                item.get(
                    "finding",
                    ""
                ),

            "Evidence":
                item.get(
                    "evidence",
                    ""
                ),

            "Recommended Investigation":
                item.get(
                    "recommended_investigation",
                    ""
                )
        })

    df = pd.DataFrame(
        rows
    )

    df.to_csv(
        REPORT_CSV,
        index=False,
        encoding="utf-8-sig"
    )


# ---------------------------------------------------------
# HTML HELPERS
# ---------------------------------------------------------

def html_escape(value):

    text = str(value)

    return (
        text
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


# ---------------------------------------------------------
# GENERATE HTML REPORT
# ---------------------------------------------------------

def generate_html_report(report):

    metadata = report[
        "report_metadata"
    ]

    summary = report[
        "executive_summary"
    ]

    overview = report[
        "dataset_overview"
    ]

    quality = report[
        "data_quality"
    ]

    kpis = report[
        "kpis"
    ]

    insights = report[
        "important_insights"
    ]

    charts = report[
        "charts"
    ]

    html = []

    html.append(
        "<!DOCTYPE html>"
    )

    html.append(
        "<html>"
    )

    html.append(
        "<head>"
    )

    html.append(
        "<meta charset='UTF-8'>"
    )

    html.append(
        "<title>ADIS Analysis Report</title>"
    )

    html.append(
        """
        <style>

        body {
            font-family: Arial, sans-serif;
            margin: 40px;
            background: #f5f7fa;
            color: #202124;
        }

        .header {
            background: #1f2937;
            color: white;
            padding: 30px;
            border-radius: 12px;
            margin-bottom: 25px;
        }

        .header h1 {
            margin: 0;
            font-size: 32px;
        }

        .header p {
            margin-top: 8px;
            color: #d1d5db;
        }

        .section {
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }

        .cards {
            display: grid;
            grid-template-columns:
                repeat(auto-fit, minmax(180px, 1fr));
            gap: 15px;
        }

        .card {
            background: #f9fafb;
            padding: 18px;
            border-radius: 10px;
            border: 1px solid #e5e7eb;
        }

        .card-title {
            font-size: 13px;
            color: #6b7280;
            margin-bottom: 8px;
        }

        .card-value {
            font-size: 24px;
            font-weight: bold;
        }

        .insight {
            border-left: 5px solid #374151;
            padding: 15px;
            margin: 15px 0;
            background: #f9fafb;
        }

        .importance {
            font-weight: bold;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }

        th, td {
            padding: 10px;
            border-bottom: 1px solid #e5e7eb;
            text-align: left;
        }

        th {
            background: #f3f4f6;
        }

        img {
            max-width: 100%;
            margin: 10px 0;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
        }

        ul {
            line-height: 1.7;
        }

        </style>
        """
    )

    html.append(
        "</head>"
    )

    html.append(
        "<body>"
    )

    # -----------------------------------------------------
    # HEADER
    # -----------------------------------------------------

    html.append(
        "<div class='header'>"
    )

    html.append(
        "<h1>ADIS — Automated Data Intelligence Report</h1>"
    )

    html.append(
        f"<p>Generated: "
        f"{html_escape(metadata['generated_at'])}"
        f"</p>"
    )

    html.append(
        "</div>"
    )

    # -----------------------------------------------------
    # EXECUTIVE SUMMARY
    # -----------------------------------------------------

    html.append(
        "<div class='section'>"
    )

    html.append(
        "<h2>Executive Summary</h2>"
    )

    html.append(
        "<ul>"
    )

    for item in summary:

        html.append(
            f"<li>{html_escape(item)}</li>"
        )

    html.append(
        "</ul>"
    )

    html.append(
        "</div>"
    )

    # -----------------------------------------------------
    # KPI CARDS
    # -----------------------------------------------------

    html.append(
        "<div class='section'>"
    )

    html.append(
        "<h2>Key Performance Indicators</h2>"
    )

    html.append(
        "<div class='cards'>"
    )

    selected_kpis = [
        "Total Rows",
        "Unique Orders",
        "Unique Products",
        "Unique Sellers",
        "Total Transaction Value",
        "Average Transaction Value",
        "Average Freight Percentage",
        "High Value Transaction Rate",
        "Top 10 Percent Seller Value Concentration"
    ]

    for kpi_item in kpis:

        if (
            kpi_item["kpi"]
            not in selected_kpis
        ):
            continue

        html.append(
            "<div class='card'>"
        )

        html.append(
            f"<div class='card-title'>"
            f"{html_escape(kpi_item['kpi'])}"
            f"</div>"
        )

        html.append(
            f"<div class='card-value'>"
            f"{html_escape(kpi_item['value'])}"
            f"</div>"
        )

        html.append(
            "</div>"
        )

    html.append(
        "</div>"
    )

    html.append(
        "</div>"
    )

    # -----------------------------------------------------
    # DATA QUALITY
    # -----------------------------------------------------

    html.append(
        "<div class='section'>"
    )

    html.append(
        "<h2>Data Quality</h2>"
    )

    html.append(
        "<table>"
    )

    html.append(
        "<tr>"
        "<th>Metric</th>"
        "<th>Value</th>"
        "</tr>"
    )

    for key, value in quality.items():

        html.append(
            "<tr>"
            f"<td>{html_escape(key)}</td>"
            f"<td>{html_escape(value)}</td>"
            "</tr>"
        )

    html.append(
        "</table>"
    )

    html.append(
        "</div>"
    )

    # -----------------------------------------------------
    # DATASET OVERVIEW
    # -----------------------------------------------------

    html.append(
        "<div class='section'>"
    )

    html.append(
        "<h2>Dataset Overview</h2>"
    )

    html.append(
        "<table>"
    )

    html.append(
        "<tr>"
        "<th>Metric</th>"
        "<th>Value</th>"
        "</tr>"
    )

    overview_items = [
        ("Rows", overview.get("rows", "")),
        ("Columns", overview.get("columns", "")),
        (
            "Missing Values",
            overview.get(
                "missing_values",
                ""
            )
        ),
        (
            "Duplicate Rows",
            overview.get(
                "duplicate_rows",
                ""
            )
        )
    ]

    for name, value in overview_items:

        html.append(
            "<tr>"
            f"<td>{html_escape(name)}</td>"
            f"<td>{html_escape(value)}</td>"
            "</tr>"
        )

    html.append(
        "</table>"
    )

    html.append(
        "</div>"
    )

    # -----------------------------------------------------
    # IMPORTANT INSIGHTS
    # -----------------------------------------------------

    html.append(
        "<div class='section'>"
    )

    html.append(
        "<h2>Important Analytical Insights</h2>"
    )

    for insight in insights:

        html.append(
            "<div class='insight'>"
        )

        html.append(
            f"<h3>"
            f"{html_escape(insight['title'])}"
            f"</h3>"
        )

        html.append(
            f"<p class='importance'>"
            f"Importance: "
            f"{html_escape(insight['importance'])}"
            f"</p>"
        )

        html.append(
            f"<p><strong>Finding:</strong> "
            f"{html_escape(insight['finding'])}"
            f"</p>"
        )

        html.append(
            f"<p><strong>Evidence:</strong> "
            f"{html_escape(insight['evidence'])}"
            f"</p>"
        )

        html.append(
            f"<p><strong>Recommended investigation:</strong> "
            f"{html_escape(insight['recommended_investigation'])}"
            f"</p>"
        )

        html.append(
            "</div>"
        )

    html.append(
        "</div>"
    )

    # -----------------------------------------------------
    # CHARTS
    # -----------------------------------------------------

    html.append(
        "<div class='section'>"
    )

    html.append(
        "<h2>Generated EDA Charts</h2>"
    )

    for chart in charts:

        chart_path = Path(chart)

        if chart_path.exists():

            relative_path = (
                chart_path
                .relative_to(
                    OUTPUT_DIR.parent.parent
                )
                if chart_path.is_absolute()
                else chart_path
            )

            html.append(
                f"<p>{html_escape(chart_path.name)}</p>"
            )

            html.append(
                f"<img src='{html_escape(str(chart_path))}'>"
            )

    html.append(
        "</div>"
    )

    # -----------------------------------------------------
    # FOOTER
    # -----------------------------------------------------

    html.append(
        "<div class='section'>"
    )

    html.append(
        "<h2>ADIS Analytical Method</h2>"
    )

    html.append(
        """
        <p>
        ADIS separates numerical computation from interpretation.
        Statistical calculations are performed by the Python
        analytical engines, while the insight layer interprets
        calculated evidence. Correlation is not treated as
        causation, and statistical outliers are preserved for
        investigation rather than automatically deleted.
        </p>
        """
    )

    html.append(
        "</div>"
    )

    html.append(
        "</body>"
    )

    html.append(
        "</html>"
    )

    html_content = "\n".join(
        html
    )

    with open(
        REPORT_HTML,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            html_content
        )


# ---------------------------------------------------------
# PRINT REPORT SUMMARY
# ---------------------------------------------------------

def print_report_summary(
    report
):

    print("\n")

    print("=" * 85)

    print(
        "              ADIS AUTOMATED REPORT"
    )

    print("=" * 85)

    metadata = report[
        "report_metadata"
    ]

    print(
        f"\nReport generated: "
        f"{metadata['generated_at']}"
    )

    print(
        f"Insights included: "
        f"{len(report['all_insights'])}"
    )

    print(
        f"KPIs included: "
        f"{len(report['kpis'])}"
    )

    print(
        f"Charts referenced: "
        f"{len(report['charts'])}"
    )

    print("\nEXECUTIVE SUMMARY")

    print("-" * 85)

    for item in report[
        "executive_summary"
    ]:

        print(
            f"- {item}"
        )

    print("\nIMPORTANT INSIGHTS")

    print("-" * 85)

    for insight in report[
        "important_insights"
    ]:

        print(
            f"\n{insight['insight_id']} | "
            f"{insight['title']}"
        )

        print(
            f"Importance: "
            f"{insight['importance']}"
        )

        print(
            f"Evidence: "
            f"{insight['evidence']}"
        )

    print("\n")

    print("=" * 85)

    print(
        "             AUTOMATED REPORT COMPLETE"
    )

    print("=" * 85)

    print(
        "\nJSON report saved to:"
    )

    print(REPORT_JSON)

    print(
        "\nCSV insight summary saved to:"
    )

    print(REPORT_CSV)

    print(
        "\nHTML report saved to:"
    )

    print(REPORT_HTML)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "ADIS AUTOMATED REPORT ENGINE"
    )

    print("-" * 85)

    try:

        # -------------------------------------------------
        # LOAD ALL ADIS OUTPUTS
        # -------------------------------------------------

        print(
            "\nLoading EDA report..."
        )

        eda_report = load_json(
            EDA_REPORT
        )

        print(
            "EDA report loaded."
        )

        print(
            "Loading KPI report..."
        )

        kpi_report = load_json(
            KPI_REPORT
        )

        print(
            "KPI report loaded."
        )

        print(
            "Loading AI insight report..."
        )

        insights = load_json(
            INSIGHT_REPORT
        )

        print(
            "AI insight report loaded."
        )

        # -------------------------------------------------
        # LOAD LOGS
        # -------------------------------------------------

        cleaning_log_df = load_csv(
            CLEANING_LOG
        )

        feature_log_df = load_csv(
            FEATURE_LOG
        )

        cleaning_log = (
            cleaning_log_df
            .to_dict(
                orient="records"
            )
        )

        feature_log = (
            feature_log_df
            .to_dict(
                orient="records"
            )
        )

        print(
            "Cleaning and feature logs loaded."
        )

        # -------------------------------------------------
        # BUILD FINAL REPORT
        # -------------------------------------------------

        report = build_report(
            eda_report,
            kpi_report,
            insights,
            cleaning_log,
            feature_log
        )

        # -------------------------------------------------
        # SAVE
        # -------------------------------------------------

        save_json_report(
            report
        )

        save_insight_csv(
            insights
        )

        generate_html_report(
            report
        )

        # -------------------------------------------------
        # DISPLAY
        # -------------------------------------------------

        print_report_summary(
            report
        )

    except Exception as error:

        print("\nERROR:")

        print(error)