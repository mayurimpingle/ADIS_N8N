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
# ADIS AUTONOMOUS CLEANING ENGINE
# ---------------------------------------------------------

RAW_FILE = (
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\data\sample"
    r"\SQL Dataset - Neww.xlsx - Order Items.csv"
)

OUTPUT_DIR = Path(
    r"C:\Users\jyoti\OneDrive\Desktop\ADIS"
    r"\data\processed"
)

OUTPUT_FILE = OUTPUT_DIR / "cleaned_dataset.csv"
LOG_FILE = OUTPUT_DIR / "cleaning_log.csv"


# ---------------------------------------------------------
# COLUMN TYPE DETECTION
# ---------------------------------------------------------

def detect_date_columns(df):
    """
    Detect columns that contain date/time information.
    """

    date_columns = []

    date_keywords = [
        "date",
        "time",
        "timestamp",
        "datetime"
    ]

    for column in df.columns:

        column_lower = column.lower()

        name_hint = any(
            keyword in column_lower
            for keyword in date_keywords
        )

        if not name_hint:
            continue

        sample = (
            df[column]
            .dropna()
            .astype(str)
            .head(500)
        )

        if len(sample) == 0:
            continue

        converted = pd.to_datetime(
            sample,
            errors="coerce",
            format="mixed"
        )

        success_rate = converted.notna().mean()

        if success_rate >= 0.70:
            date_columns.append(column)

    return date_columns


def detect_identifier_columns(df):
    """
    Detect identifier-like columns.
    """

    identifier_columns = []

    id_keywords = [
        "id",
        "code",
        "uuid",
        "key"
    ]

    for column in df.columns:

        column_lower = column.lower()

        if any(
            keyword in column_lower
            for keyword in id_keywords
        ):
            identifier_columns.append(column)

    return identifier_columns


# ---------------------------------------------------------
# STANDARDIZE COLUMN NAMES
# ---------------------------------------------------------

def standardize_column_names(df, log):
    """
    Standardize column names.
    """

    original_columns = df.columns.tolist()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    for old, new in zip(
        original_columns,
        df.columns
    ):

        if old != new:

            log.append({
                "action": "Standardize Column Name",
                "column": old,
                "details": f"Renamed to {new}",
                "rows_affected": 0
            })

    return df


# ---------------------------------------------------------
# REMOVE DUPLICATE ROWS
# ---------------------------------------------------------

def remove_duplicate_rows(df, log):
    """
    Remove completely duplicated rows.
    """

    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        df = df.drop_duplicates().copy()

        log.append({
            "action": "Remove Duplicate Rows",
            "column": "ALL",
            "details": (
                f"Removed {duplicate_count:,} "
                "duplicate rows"
            ),
            "rows_affected": duplicate_count
        })

    else:

        log.append({
            "action": "Duplicate Check",
            "column": "ALL",
            "details": "No duplicate rows found",
            "rows_affected": 0
        })

    return df


# ---------------------------------------------------------
# REMOVE EMPTY COLUMNS
# ---------------------------------------------------------

def remove_empty_columns(df, log):
    """
    Remove columns containing no usable data.
    """

    empty_columns = []

    for column in df.columns:

        if df[column].notna().sum() == 0:
            empty_columns.append(column)

    if empty_columns:

        original_row_count = len(df)

        df = df.drop(
            columns=empty_columns
        )

        for column in empty_columns:

            log.append({
                "action": "Remove Empty Column",
                "column": column,
                "details": (
                    "Column contained no usable values"
                ),
                "rows_affected": original_row_count
            })

    return df


# ---------------------------------------------------------
# CONVERT DATE COLUMNS
# ---------------------------------------------------------

def convert_date_columns(df, log):
    """
    Convert detected date columns into datetime format.
    """

    date_columns = detect_date_columns(df)

    if not date_columns:

        log.append({
            "action": "Date Detection",
            "column": "NONE",
            "details": "No date columns detected",
            "rows_affected": 0
        })

        return df

    for column in date_columns:

        before_dtype = str(
            df[column].dtype
        )

        converted = pd.to_datetime(
            df[column],
            errors="coerce",
            format="mixed"
        )

        invalid_count = int(
            (
                df[column].notna()
                & converted.isna()
            ).sum()
        )

        df[column] = converted

        log.append({
            "action": "Convert Date Column",
            "column": column,
            "details": (
                f"{before_dtype} -> datetime; "
                f"{invalid_count} invalid values"
            ),
            "rows_affected": invalid_count
        })

    return df


# ---------------------------------------------------------
# CONVERT NUMERIC COLUMNS
# ---------------------------------------------------------

def convert_numeric_columns(df, log):
    """
    Convert columns that are numeric-like
    into numeric types.

    Identifier columns are excluded.
    """

    identifier_columns = (
        detect_identifier_columns(df)
    )

    for column in df.columns:

        if column in identifier_columns:
            continue

        if df[column].dtype != "object":
            continue

        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        original_non_null = int(
            df[column].notna().sum()
        )

        converted_non_null = int(
            converted.notna().sum()
        )

        if (
            original_non_null > 0
            and converted_non_null
            / original_non_null >= 0.95
        ):

            df[column] = converted

            log.append({
                "action": "Convert Numeric Column",
                "column": column,
                "details": (
                    "Converted text-like values "
                    "to numeric"
                ),
                "rows_affected": 0
            })

    return df


# ---------------------------------------------------------
# HANDLE MISSING VALUES
# ---------------------------------------------------------

def handle_missing_values(df, log):
    """
    Handle missing values safely.

    Numeric columns:
        Fill with median.

    Text/categorical columns:
        Fill with Unknown.

    Identifier columns:
        Preserve missing values.
    """

    identifier_columns = (
        detect_identifier_columns(df)
    )

    for column in df.columns:

        missing_count = int(
            df[column].isna().sum()
        )

        if missing_count == 0:
            continue

        # Identifier columns
        if column in identifier_columns:

            log.append({
                "action": "Preserve Missing Identifier",
                "column": column,
                "details": (
                    "Missing identifier values "
                    "were preserved"
                ),
                "rows_affected": missing_count
            })

            continue

        # Numeric columns
        if pd.api.types.is_numeric_dtype(
            df[column]
        ):

            median_value = df[column].median()

            if pd.isna(median_value):

                log.append({
                    "action": "Missing Numeric Values",
                    "column": column,
                    "details": (
                        "No valid median available; "
                        "values preserved"
                    ),
                    "rows_affected": missing_count
                })

            else:

                df[column] = (
                    df[column]
                    .fillna(median_value)
                )

                log.append({
                    "action": "Fill Missing Values",
                    "column": column,
                    "details": (
                        f"Filled with median "
                        f"{median_value}"
                    ),
                    "rows_affected": missing_count
                })

        # Text / categorical columns
        else:

            df[column] = (
                df[column]
                .fillna("Unknown")
            )

            log.append({
                "action": "Fill Missing Values",
                "column": column,
                "details": (
                    "Filled text missing values "
                    "with 'Unknown'"
                ),
                "rows_affected": missing_count
            })

    return df


# ---------------------------------------------------------
# CLEANING PIPELINE
# ---------------------------------------------------------

def clean_dataset(df):

    log = []

    original_rows = len(df)
    original_columns = len(df.columns)

    # 1. Standardize column names
    df = standardize_column_names(
        df,
        log
    )

    # 2. Remove completely duplicated rows
    df = remove_duplicate_rows(
        df,
        log
    )

    # 3. Remove completely empty columns
    df = remove_empty_columns(
        df,
        log
    )

    # 4. Convert date columns
    df = convert_date_columns(
        df,
        log
    )

    # 5. Convert numeric columns
    df = convert_numeric_columns(
        df,
        log
    )

    # 6. Handle missing values
    df = handle_missing_values(
        df,
        log
    )

    # IMPORTANT:
    # Statistical outliers are NOT deleted automatically.
    # They will be investigated later by ADIS.

    log.append({
        "action": "Outlier Preservation",
        "column": "NUMERIC COLUMNS",
        "details": (
            "Statistical outliers preserved "
            "for later investigation"
        ),
        "rows_affected": 0
    })

    # Final summary
    log.append({
        "action": "Cleaning Summary",
        "column": "DATASET",
        "details": (
            f"Rows: {original_rows:,} -> "
            f"{len(df):,}; "
            f"Columns: {original_columns} -> "
            f"{len(df.columns)}"
        ),
        "rows_affected": (
            original_rows - len(df)
        )
    })

    return df, log


# ---------------------------------------------------------
# SAVE OUTPUTS
# ---------------------------------------------------------

def save_outputs(df, log):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save cleaned dataset
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Save cleaning log
    log_df = pd.DataFrame(log)

    log_df.to_csv(
        LOG_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ---------------------------------------------------------
# PRINT CLEANING REPORT
# ---------------------------------------------------------

def print_cleaning_report(
    original_df,
    cleaned_df,
    log
):

    print("\n")

    print("=" * 70)

    print(
        "              ADIS CLEANING REPORT"
    )

    print("=" * 70)

    print(
        f"\nOriginal rows:       "
        f"{len(original_df):,}"
    )

    print(
        f"Cleaned rows:        "
        f"{len(cleaned_df):,}"
    )

    print(
        f"Rows removed:        "
        f"{len(original_df) - len(cleaned_df):,}"
    )

    print(
        f"Original columns:    "
        f"{len(original_df.columns)}"
    )

    print(
        f"Cleaned columns:     "
        f"{len(cleaned_df.columns)}"
    )

    print(
        f"\nCleaning actions:    "
        f"{len(log)}"
    )

    print("\nACTIONS PERFORMED")

    print("-" * 70)

    for item in log:

        print(
            f"{item['action']:<30} | "
            f"{item['column']:<25} | "
            f"{item['details']}"
        )

    print("\n")

    print("=" * 70)

    print(
        "             CLEANING COMPLETE"
    )

    print("=" * 70)

    print(
        "\nCleaned dataset saved to:"
    )

    print(OUTPUT_FILE)

    print(
        "\nCleaning log saved to:"
    )

    print(LOG_FILE)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print(
        "ADIS AUTONOMOUS CLEANING ENGINE"
    )

    print("-" * 70)

    try:

        # Load raw dataset
        original_df = pd.read_csv(
            RAW_FILE
        )

        print(
            f"Dataset loaded: "
            f"{len(original_df):,} rows x "
            f"{len(original_df.columns)} columns"
        )

        # Run autonomous cleaning
        cleaned_df, log = clean_dataset(
            original_df.copy()
        )

        # Save outputs
        save_outputs(
            cleaned_df,
            log
        )

        # Print report
        print_cleaning_report(
            original_df,
            cleaned_df,
            log
        )

    except Exception as error:

        print("\nERROR:")
        print(error)