from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import json


# ---------------------------------------------------------
# WINDOWS / UTF-8 OUTPUT FIX
# ---------------------------------------------------------

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


# ---------------------------------------------------------
# ADIS AUTONOMOUS EDA ENGINE
# ---------------------------------------------------------

INPUT_FILE = (
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\data\processed"
    r"\featured_dataset.csv"
)

OUTPUT_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\reports\eda"
)

CHART_DIR = OUTPUT_DIR / "charts"

REPORT_FILE = OUTPUT_DIR / "eda_report.json"

SUMMARY_FILE = OUTPUT_DIR / "eda_summary.csv"


# ---------------------------------------------------------
# BASIC HELPERS
# ---------------------------------------------------------

def safe_name(text):
    """
    Convert text into a safe filename.
    """

    return (
        str(text)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def get_numeric_columns(df):
    """
    Return numeric columns while excluding booleans.
    """

    return [
        column
        for column in df.select_dtypes(
            include=np.number
        ).columns
        if not pd.api.types.is_bool_dtype(
            df[column]
        )
    ]


def get_categorical_columns(df):
    """
    Return categorical/object columns.
    """

    return [
        column
        for column in df.columns
        if (
            df[column].dtype == "object"
            or
            str(df[column].dtype).startswith(
                "category"
            )
        )
    ]


def get_date_columns(df):
    """
    Detect datetime columns.
    """

    return [
        column
        for column in df.columns
        if pd.api.types.is_datetime64_any_dtype(
            df[column]
        )
    ]


# ---------------------------------------------------------
# DATASET OVERVIEW
# ---------------------------------------------------------

def dataset_overview(df):
    """
    Generate dataset-level statistics.
    """

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_values": int(
            df.isna().sum().sum()
        ),
        "duplicate_rows": int(
            df.duplicated().sum()
        ),
        "numeric_columns": get_numeric_columns(df),
        "categorical_columns": get_categorical_columns(df),
        "date_columns": get_date_columns(df)
    }


# ---------------------------------------------------------
# NUMERIC ANALYSIS
# ---------------------------------------------------------

def analyze_numeric_columns(df):
    """
    Analyze distributions of numeric columns.
    """

    results = []

    numeric_columns = get_numeric_columns(df)

    for column in numeric_columns:

        series = df[column].dropna()

        if len(series) == 0:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            (
                (series < lower_bound)
                |
                (series > upper_bound)
            ).sum()
        )

        results.append({
            "column": column,
            "count": int(len(series)),
            "mean": round(
                float(series.mean()),
                4
            ),
            "median": round(
                float(series.median()),
                4
            ),
            "std": round(
                float(series.std()),
                4
            ),
            "min": round(
                float(series.min()),
                4
            ),
            "max": round(
                float(series.max()),
                4
            ),
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "outlier_count": outlier_count,
            "outlier_percentage": round(
                outlier_count
                / len(series)
                * 100,
                2
            )
        })

    return results


# ---------------------------------------------------------
# CATEGORICAL ANALYSIS
# ---------------------------------------------------------

def analyze_categorical_columns(df):
    """
    Analyze categorical columns.

    Very high-cardinality columns are summarized
    rather than generating enormous charts.
    """

    results = []

    categorical_columns = (
        get_categorical_columns(df)
    )

    for column in categorical_columns:

        series = df[column].dropna()

        unique_count = int(
            series.nunique()
        )

        if unique_count == 0:
            continue

        top_values = (
            series
            .value_counts()
            .head(10)
        )

        distribution = []

        for value, count in top_values.items():

            distribution.append({
                "value": str(value),
                "count": int(count),
                "percentage": round(
                    count / len(series) * 100,
                    2
                )
            })

        results.append({
            "column": column,
            "unique_values": unique_count,
            "top_values": distribution
        })

    return results


# ---------------------------------------------------------
# DATE ANALYSIS
# ---------------------------------------------------------

def analyze_date_columns(df):
    """
    Analyze date ranges and time coverage.
    """

    results = []

    date_columns = get_date_columns(df)

    for column in date_columns:

        series = df[column].dropna()

        if len(series) == 0:
            continue

        results.append({
            "column": column,
            "min_date": str(series.min()),
            "max_date": str(series.max()),
            "days_covered": int(
                (
                    series.max()
                    - series.min()
                ).days
            )
        })

    return results


# ---------------------------------------------------------
# CORRELATION ANALYSIS
# ---------------------------------------------------------

def analyze_correlations(df):
    """
    Calculate correlations between numeric variables.
    """

    numeric_columns = get_numeric_columns(df)

    if len(numeric_columns) < 2:
        return []

    correlation_matrix = (
        df[numeric_columns]
        .corr()
    )

    results = []

    for i, column_a in enumerate(
        numeric_columns
    ):

        for column_b in numeric_columns[
            i + 1:
        ]:

            value = correlation_matrix.loc[
                column_a,
                column_b
            ]

            if pd.isna(value):
                continue

            results.append({
                "column_1": column_a,
                "column_2": column_b,
                "correlation": round(
                    float(value),
                    4
                ),
                "absolute_correlation": round(
                    abs(float(value)),
                    4
                )
            })

    results.sort(
        key=lambda x:
        x["absolute_correlation"],
        reverse=True
    )

    return results


# ---------------------------------------------------------
# DISTRIBUTION CHARTS
# ---------------------------------------------------------

def create_numeric_charts(df):

    CHART_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    numeric_columns = get_numeric_columns(df)

    created_charts = []

    for column in numeric_columns:

        series = df[column].dropna()

        if len(series) == 0:
            continue

        plt.figure(
            figsize=(9, 5)
        )

        plt.hist(
            series,
            bins=40
        )

        plt.title(
            f"Distribution of {column}"
        )

        plt.xlabel(column)

        plt.ylabel("Frequency")

        plt.tight_layout()

        file_path = (
            CHART_DIR
            / f"{safe_name(column)}_distribution.png"
        )

        plt.savefig(
            file_path,
            dpi=150
        )

        plt.close()

        created_charts.append(
            str(file_path)
        )

    return created_charts


# ---------------------------------------------------------
# CATEGORICAL CHARTS
# ---------------------------------------------------------

def create_categorical_charts(df):

    CHART_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    created_charts = []

    categorical_columns = (
        get_categorical_columns(df)
    )

    for column in categorical_columns:

        unique_count = (
            df[column]
            .nunique(dropna=True)
        )

        # Avoid huge charts
        if unique_count > 20:
            continue

        counts = (
            df[column]
            .value_counts()
            .head(15)
        )

        if len(counts) == 0:
            continue

        plt.figure(
            figsize=(9, 5)
        )

        counts.plot(
            kind="bar"
        )

        plt.title(
            f"Distribution of {column}"
        )

        plt.xlabel(column)

        plt.ylabel("Count")

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.tight_layout()

        file_path = (
            CHART_DIR
            / f"{safe_name(column)}_distribution.png"
        )

        plt.savefig(
            file_path,
            dpi=150
        )

        plt.close()

        created_charts.append(
            str(file_path)
        )

    return created_charts


# ---------------------------------------------------------
# TIME TREND CHARTS
# ---------------------------------------------------------

def create_time_charts(df):

    CHART_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    created_charts = []

    date_columns = get_date_columns(df)

    numeric_columns = get_numeric_columns(df)

    if not date_columns:
        return created_charts

    if not numeric_columns:
        return created_charts

    for date_column in date_columns:

        temp = df[
            [date_column] + numeric_columns
        ].dropna(
            subset=[date_column]
        ).copy()

        if len(temp) == 0:
            continue

        temp["analysis_month"] = (
            temp[date_column]
            .dt.to_period("M")
            .astype(str)
        )

        for numeric_column in numeric_columns:

            monthly = (
                temp
                .groupby("analysis_month")
                [numeric_column]
                .mean()
            )

            if len(monthly) < 2:
                continue

            plt.figure(
                figsize=(10, 5)
            )

            plt.plot(
                monthly.index,
                monthly.values
            )

            plt.title(
                f"Monthly Average of "
                f"{numeric_column}"
            )

            plt.xlabel("Month")

            plt.ylabel(
                f"Average {numeric_column}"
            )

            plt.xticks(
                rotation=45,
                ha="right"
            )

            plt.tight_layout()

            file_path = (
                CHART_DIR
                /
                f"{safe_name(date_column)}_"
                f"{safe_name(numeric_column)}_trend.png"
            )

            plt.savefig(
                file_path,
                dpi=150
            )

            plt.close()

            created_charts.append(
                str(file_path)
            )

    return created_charts


# ---------------------------------------------------------
# CORRELATION HEATMAP
# ---------------------------------------------------------

def create_correlation_chart(df):

    CHART_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    numeric_columns = get_numeric_columns(df)

    if len(numeric_columns) < 2:
        return None

    correlation = (
        df[numeric_columns]
        .corr()
    )

    plt.figure(
        figsize=(10, 8)
    )

    plt.imshow(
        correlation,
        aspect="auto"
    )

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.colorbar(
        label="Correlation"
    )

    plt.title(
        "Numeric Feature Correlation Matrix"
    )

    plt.tight_layout()

    file_path = (
        CHART_DIR
        / "correlation_matrix.png"
    )

    plt.savefig(
        file_path,
        dpi=150
    )

    plt.close()

    return str(file_path)


# ---------------------------------------------------------
# AUTOMATIC FINDINGS
# ---------------------------------------------------------

def generate_automatic_findings(
    numeric_results,
    categorical_results,
    correlations,
    date_results
):
    """
    Generate factual observations from the EDA results.

    No business conclusion is invented.
    """

    findings = []

    # Numeric findings
    for item in numeric_results:

        findings.append({
            "type": "numeric",
            "finding": (
                f"{item['column']} has a mean of "
                f"{item['mean']} and median of "
                f"{item['median']}. "
                f"IQR-based outliers represent "
                f"{item['outlier_percentage']}% "
                f"of non-null observations."
            )
        })

    # Correlation findings
    for item in correlations[:10]:

        strength = item[
            "absolute_correlation"
        ]

        if strength >= 0.70:
            level = "strong"

        elif strength >= 0.40:
            level = "moderate"

        elif strength >= 0.20:
            level = "weak"

        else:
            level = "very weak"

        findings.append({
            "type": "correlation",
            "finding": (
                f"{item['column_1']} and "
                f"{item['column_2']} show a "
                f"{level} correlation of "
                f"{item['correlation']}."
            )
        })

    # Categorical findings
    for item in categorical_results:

        if not item["top_values"]:
            continue

        top = item["top_values"][0]

        findings.append({
            "type": "categorical",
            "finding": (
                f"The most frequent value in "
                f"{item['column']} is "
                f"'{top['value']}', representing "
                f"{top['percentage']}% of "
                f"non-null observations."
            )
        })

    # Date findings
    for item in date_results:

        findings.append({
            "type": "time",
            "finding": (
                f"{item['column']} covers the "
                f"period from {item['min_date']} "
                f"to {item['max_date']} "
                f"({item['days_covered']} days)."
            )
        })

    return findings


# ---------------------------------------------------------
# SAVE EDA REPORT
# ---------------------------------------------------------

def save_report(report):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


def save_summary(
    numeric_results,
    correlations
):

    rows = []

    for item in numeric_results:

        rows.append({
            "analysis_type": "numeric",
            "column": item["column"],
            "metric": "mean",
            "value": item["mean"]
        })

        rows.append({
            "analysis_type": "numeric",
            "column": item["column"],
            "metric": "median",
            "value": item["median"]
        })

        rows.append({
            "analysis_type": "numeric",
            "column": item["column"],
            "metric": "outlier_percentage",
            "value": item[
                "outlier_percentage"
            ]
        })

    for item in correlations:

        rows.append({
            "analysis_type": "correlation",
            "column": (
                f"{item['column_1']} "
                f"vs "
                f"{item['column_2']}"
            ),
            "metric": "correlation",
            "value": item["correlation"]
        })

    summary_df = pd.DataFrame(rows)

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ---------------------------------------------------------
# PRINT REPORT
# ---------------------------------------------------------

def print_eda_report(report):

    overview = report["overview"]

    print("\n")

    print("=" * 75)

    print(
        "              ADIS AUTONOMOUS EDA REPORT"
    )

    print("=" * 75)

    print(
        f"\nRows:                 "
        f"{overview['rows']:,}"
    )

    print(
        f"Columns:              "
        f"{overview['columns']}"
    )

    print(
        f"Missing values:       "
        f"{overview['missing_values']:,}"
    )

    print(
        f"Duplicate rows:       "
        f"{overview['duplicate_rows']:,}"
    )

    print("\nNUMERIC ANALYSIS")

    print("-" * 75)

    for item in report[
        "numeric_analysis"
    ]:

        print(
            f"{item['column']:<30} "
            f"Mean: {item['mean']:<12} "
            f"Median: {item['median']:<12} "
            f"Outliers: "
            f"{item['outlier_percentage']}%"
        )

    print("\nTOP CORRELATIONS")

    print("-" * 75)

    for item in report[
        "correlations"
    ][:10]:

        print(
            f"{item['column_1']:<25} "
            f"vs "
            f"{item['column_2']:<25} "
            f"= {item['correlation']}"
        )

    print("\nAUTOMATIC FINDINGS")

    print("-" * 75)

    for finding in report[
        "automatic_findings"
    ]:

        print(
            f"- {finding['finding']}"
        )

    print("\nCHARTS CREATED")

    print("-" * 75)

    for chart in report[
        "charts"
    ]:

        print(
            f"- {chart}"
        )

    print("\n")

    print("=" * 75)

    print(
        "                 EDA COMPLETE"
    )

    print("=" * 75)

    print(
        "\nEDA report saved to:"
    )

    print(REPORT_FILE)

    print(
        "\nEDA summary saved to:"
    )

    print(SUMMARY_FILE)

    print(
        "\nCharts saved to:"
    )

    print(CHART_DIR)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "ADIS AUTONOMOUS EDA ENGINE"
    )

    print("-" * 75)

    try:

        # Load featured dataset
        df = pd.read_csv(
            INPUT_FILE
        )

        # Convert date-like columns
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

        # -------------------------------------------------
        # RUN EDA
        # -------------------------------------------------

        overview = dataset_overview(df)

        numeric_results = (
            analyze_numeric_columns(df)
        )

        categorical_results = (
            analyze_categorical_columns(df)
        )

        date_results = (
            analyze_date_columns(df)
        )

        correlations = (
            analyze_correlations(df)
        )

        # -------------------------------------------------
        # CREATE CHARTS
        # -------------------------------------------------

        charts = []

        charts.extend(
            create_numeric_charts(df)
        )

        charts.extend(
            create_categorical_charts(df)
        )

        charts.extend(
            create_time_charts(df)
        )

        correlation_chart = (
            create_correlation_chart(df)
        )

        if correlation_chart:
            charts.append(
                correlation_chart
            )

        # -------------------------------------------------
        # GENERATE FINDINGS
        # -------------------------------------------------

        findings = (
            generate_automatic_findings(
                numeric_results,
                categorical_results,
                correlations,
                date_results
            )
        )

        # -------------------------------------------------
        # BUILD REPORT
        # -------------------------------------------------

        report = {
            "overview": overview,
            "numeric_analysis": numeric_results,
            "categorical_analysis": (
                categorical_results
            ),
            "date_analysis": date_results,
            "correlations": correlations,
            "automatic_findings": findings,
            "charts": charts
        }

        # -------------------------------------------------
        # SAVE REPORTS
        # -------------------------------------------------

        save_report(report)

        save_summary(
            numeric_results,
            correlations
        )

        # -------------------------------------------------
        # PRINT REPORT
        # -------------------------------------------------

        print_eda_report(report)

    except Exception as error:

        print("\nERROR:")
        print(error)