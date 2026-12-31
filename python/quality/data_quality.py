from pathlib import Path
import pandas as pd
import numpy as np


# ---------------------------------------------------------
# ADIS DATA QUALITY ENGINE
# ---------------------------------------------------------


def detect_identifier(series, column_name):
    """
    Detect identifier-like columns.
    """

    column_lower = column_name.lower()

    id_keywords = [
        "id",
        "code",
        "uuid",
        "key"
    ]

    # Name-based identifier detection
    if any(
        keyword in column_lower
        for keyword in id_keywords
    ):
        return True

    # High-cardinality detection
    unique_ratio = (
        series.nunique(dropna=True)
        / max(len(series), 1)
    )

    if unique_ratio >= 0.90:
        return True

    return False


def check_missing_values(df):
    """
    Check missing values in every column.
    """

    results = []

    for column in df.columns:

        missing = int(
            df[column].isna().sum()
        )

        percentage = (
            missing / len(df) * 100
            if len(df) > 0
            else 0
        )

        if missing == 0:
            status = "PASS"
        elif percentage <= 5:
            status = "WARNING"
        else:
            status = "CRITICAL"

        results.append({
            "check": "Missing Values",
            "column": column,
            "issue_count": missing,
            "percentage": round(
                percentage,
                2
            ),
            "status": status
        })

    return results


def check_duplicate_rows(df):
    """
    Check completely duplicated rows.
    """

    duplicate_count = int(
        df.duplicated().sum()
    )

    percentage = (
        duplicate_count / len(df) * 100
        if len(df) > 0
        else 0
    )

    if duplicate_count == 0:
        status = "PASS"
    elif percentage <= 1:
        status = "WARNING"
    else:
        status = "CRITICAL"

    return [{
        "check": "Duplicate Rows",
        "column": "ALL",
        "issue_count": duplicate_count,
        "percentage": round(
            percentage,
            2
        ),
        "status": status
    }]


def check_duplicate_ids(df):
    """
    Check repeated identifier values.

    Repeated IDs are not automatically considered errors
    because transactional datasets naturally contain
    repeated product, seller and order identifiers.
    """

    results = []

    for column in df.columns:

        if not detect_identifier(
            df[column],
            column
        ):
            continue

        duplicate_count = int(
            df[column].duplicated().sum()
        )

        percentage = (
            duplicate_count / len(df) * 100
            if len(df) > 0
            else 0
        )

        results.append({
            "check": "Duplicate Identifier Values",
            "column": column,
            "issue_count": duplicate_count,
            "percentage": round(
                percentage,
                2
            ),
            "status": "INFO"
        })

    return results


def check_numeric_values(df):
    """
    Check genuine numeric business measures.

    Identifier columns are deliberately excluded.
    """

    results = []

    for column in df.select_dtypes(
        include=np.number
    ).columns:

        # -------------------------------------------------
        # IMPORTANT:
        # Skip identifier-like numeric columns.
        # Example: order_item_id
        # -------------------------------------------------

        if detect_identifier(
            df[column],
            column
        ):
            continue

        series = df[column].dropna()

        if len(series) == 0:
            continue

        # -------------------------------------------------
        # NEGATIVE VALUES
        # -------------------------------------------------

        negative_count = int(
            (series < 0).sum()
        )

        if negative_count == 0:
            negative_status = "PASS"
        else:
            negative_status = "WARNING"

        results.append({
            "check": "Negative Values",
            "column": column,
            "issue_count": negative_count,
            "percentage": round(
                negative_count / len(series) * 100,
                2
            ),
            "status": negative_status
        })

        # -------------------------------------------------
        # ZERO VALUES
        # -------------------------------------------------

        zero_count = int(
            (series == 0).sum()
        )

        if zero_count == 0:
            zero_status = "PASS"
        else:
            zero_status = "INFO"

        results.append({
            "check": "Zero Values",
            "column": column,
            "issue_count": zero_count,
            "percentage": round(
                zero_count / len(series) * 100,
                2
            ),
            "status": zero_status
        })

        # -------------------------------------------------
        # IQR OUTLIERS
        # -------------------------------------------------

        q1 = series.quantile(0.25)

        q3 = series.quantile(0.75)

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

        outlier_percentage = (
            outlier_count
            / len(series)
            * 100
        )

        if outlier_count == 0:
            outlier_status = "PASS"
        elif outlier_percentage <= 5:
            outlier_status = "INFO"
        else:
            outlier_status = "WARNING"

        results.append({
            "check": "Statistical Outliers",
            "column": column,
            "issue_count": outlier_count,
            "percentage": round(
                outlier_percentage,
                2
            ),
            "status": outlier_status
        })

    return results


def check_dates(df):
    """
    Check date-like columns for invalid dates.
    """

    results = []

    for column in df.columns:

        column_lower = column.lower()

        is_date_column = any(
            keyword in column_lower
            for keyword in [
                "date",
                "time",
                "timestamp",
                "datetime"
            ]
        )

        if not is_date_column:
            continue

        converted = pd.to_datetime(
            df[column],
            errors="coerce",
            format="mixed"
        )

        invalid_count = int(
            converted.isna().sum()
        )

        original_values = int(
            df[column].notna().sum()
        )

        if original_values == 0:
            percentage = 0
        else:
            percentage = (
                invalid_count
                / original_values
                * 100
            )

        if invalid_count == 0:
            status = "PASS"
        elif percentage <= 5:
            status = "WARNING"
        else:
            status = "CRITICAL"

        results.append({
            "check": "Invalid Dates",
            "column": column,
            "issue_count": invalid_count,
            "percentage": round(
                percentage,
                2
            ),
            "status": status
        })

    return results


def check_constant_columns(df):
    """
    Detect columns containing only one unique value.
    """

    results = []

    for column in df.columns:

        unique_count = df[column].nunique(
            dropna=False
        )

        if unique_count <= 1:

            results.append({
                "check": "Constant Column",
                "column": column,
                "issue_count": 1,
                "percentage": 100.0,
                "status": "WARNING"
            })

    return results


def check_high_cardinality(df):
    """
    Detect extremely high-cardinality columns.
    """

    results = []

    for column in df.columns:

        unique_count = df[column].nunique(
            dropna=True
        )

        unique_percentage = (
            unique_count / len(df) * 100
            if len(df) > 0
            else 0
        )

        if unique_percentage >= 90:

            results.append({
                "check": "High Cardinality",
                "column": column,
                "issue_count": unique_count,
                "percentage": round(
                    unique_percentage,
                    2
                ),
                "status": "INFO"
            })

    return results


def run_quality_checks(df):
    """
    Run all ADIS data-quality checks.
    """

    results = []

    results.extend(
        check_missing_values(df)
    )

    results.extend(
        check_duplicate_rows(df)
    )

    results.extend(
        check_duplicate_ids(df)
    )

    results.extend(
        check_numeric_values(df)
    )

    results.extend(
        check_dates(df)
    )

    results.extend(
        check_constant_columns(df)
    )

    results.extend(
        check_high_cardinality(df)
    )

    return results


def calculate_overall_status(results):
    """
    Determine the overall dataset quality status.
    """

    statuses = [
        result["status"]
        for result in results
    ]

    if "CRITICAL" in statuses:
        return "CRITICAL"

    if "WARNING" in statuses:
        return "REVIEW"

    return "PASS"


def print_quality_report(
    results,
    overall_status
):
    """
    Display the quality report.
    """

    print("\n")

    print("=" * 70)

    print(
        "                 "
        "ADIS DATA QUALITY REPORT"
    )

    print("=" * 70)

    print(
        f"\nOverall Status: "
        f"{overall_status}"
    )

    print("\nQUALITY CHECKS")

    print("-" * 70)

    for result in results:

        print(
            f"{result['status']:<10} | "
            f"{result['check']:<30} | "
            f"{result['column']:<25} | "
            f"Issues: "
            f"{result['issue_count']:,} "
            f"({result['percentage']}%)"
        )

    print("\n")

    print("=" * 70)

    print(
        "             "
        "END OF QUALITY REPORT"
    )

    print("=" * 70)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print("ADIS DATA QUALITY ENGINE")

    print("-" * 70)

    file_path = (
        r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
        r"\data\sample"
        r"\SQL Dataset - Neww.xlsx - Order Items.csv"
    )

    try:

        # Load dataset
        df = pd.read_csv(file_path)

        print(
            f"Dataset loaded: "
            f"{len(df):,} rows × "
            f"{len(df.columns)} columns"
        )

        # Run quality checks
        results = run_quality_checks(df)

        # Calculate overall status
        overall_status = (
            calculate_overall_status(
                results
            )
        )

        # Display report
        print_quality_report(
            results,
            overall_status
        )

    except Exception as error:

        print("\nERROR:")

        print(error)