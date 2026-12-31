from pathlib import Path
import pandas as pd


# ---------------------------------------------------------
# ADIS DATA PROFILER
# ---------------------------------------------------------

def detect_date_column(series, column_name):
    """
    Detect whether a column contains date/time values.
    """

    date_keywords = [
        "date",
        "time",
        "timestamp",
        "datetime"
    ]

    name_hint = any(
        keyword in column_name.lower()
        for keyword in date_keywords
    )

    # Only attempt parsing for text-like columns
    if not name_hint and not (
        series.dtype == "object"
        or pd.api.types.is_string_dtype(series)
    ):
        return False

    sample = series.dropna().astype(str).head(500)

    if len(sample) == 0:
        return False

    converted = pd.to_datetime(
        sample,
        errors="coerce",
        format="mixed"
    )

    success_rate = converted.notna().mean()

    # Strong date-name indicator
    if name_hint and success_rate >= 0.70:
        return True

    # Strong date parsing success
    if success_rate >= 0.95:
        return True

    return False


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


def detect_column_type(series, column_name):
    """
    Automatically classify a column.
    """

    # Boolean
    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    # Date
    if detect_date_column(series, column_name):
        return "date"

    # Identifier
    if detect_identifier(series, column_name):
        return "identifier"

    # Numeric
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    # Text / categorical
    if (
        pd.api.types.is_string_dtype(series)
        or series.dtype == "object"
    ):

        unique_ratio = (
            series.nunique(dropna=True)
            / max(len(series), 1)
        )

        # Very high-cardinality text
        if unique_ratio >= 0.50:
            return "text/high-cardinality"

        return "categorical"

    return "unknown"


def profile_dataset(df):
    """
    Create a complete profile of the dataset.
    """

    profile = {}

    # -----------------------------------------------------
    # DATASET LEVEL INFORMATION
    # -----------------------------------------------------

    profile["rows"] = len(df)

    profile["columns"] = len(df.columns)

    profile["duplicate_rows"] = int(
        df.duplicated().sum()
    )

    profile["total_missing_values"] = int(
        df.isna().sum().sum()
    )

    profile["column_profiles"] = []

    # -----------------------------------------------------
    # COLUMN LEVEL PROFILING
    # -----------------------------------------------------

    for column in df.columns:

        series = df[column]

        column_type = detect_column_type(
            series,
            column
        )

        missing_count = int(
            series.isna().sum()
        )

        missing_percentage = (
            missing_count / len(df) * 100
            if len(df) > 0
            else 0
        )

        unique_count = int(
            series.nunique(dropna=True)
        )

        unique_percentage = (
            unique_count / len(df) * 100
            if len(df) > 0
            else 0
        )

        column_info = {

            "column": column,

            "type": column_type,

            "data_type": str(
                series.dtype
            ),

            "missing_count": missing_count,

            "missing_percentage": round(
                missing_percentage,
                2
            ),

            "unique_values": unique_count,

            "unique_percentage": round(
                unique_percentage,
                2
            )
        }

        # -------------------------------------------------
        # NUMERIC STATISTICS
        # -------------------------------------------------

        if column_type == "numeric":

            column_info["min"] = float(
                series.min()
            )

            column_info["max"] = float(
                series.max()
            )

            column_info["mean"] = round(
                float(series.mean()),
                2
            )

            column_info["median"] = round(
                float(series.median()),
                2
            )

            column_info["std"] = round(
                float(series.std()),
                2
            )

        # -------------------------------------------------
        # DATE STATISTICS
        # -------------------------------------------------

        elif column_type == "date":

            converted = pd.to_datetime(
                series,
                errors="coerce",
                format="mixed"
            )

            column_info["min_date"] = str(
                converted.min()
            )

            column_info["max_date"] = str(
                converted.max()
            )

        profile["column_profiles"].append(
            column_info
        )

    # -----------------------------------------------------
    # COLUMN GROUPS
    # -----------------------------------------------------

    profile["numeric_columns"] = [
        item["column"]
        for item in profile["column_profiles"]
        if item["type"] == "numeric"
    ]

    profile["date_columns"] = [
        item["column"]
        for item in profile["column_profiles"]
        if item["type"] == "date"
    ]

    profile["identifier_columns"] = [
        item["column"]
        for item in profile["column_profiles"]
        if item["type"] == "identifier"
    ]

    profile["categorical_columns"] = [
        item["column"]
        for item in profile["column_profiles"]
        if item["type"] == "categorical"
    ]

    profile["text_columns"] = [
        item["column"]
        for item in profile["column_profiles"]
        if item["type"] == "text/high-cardinality"
    ]

    return profile


def print_profile(profile):
    """
    Print the profile in a readable format.
    """

    print("\n")
    print("=" * 65)
    print("                 ADIS DATA PROFILE")
    print("=" * 65)

    print(
        f"Rows:                  "
        f"{profile['rows']:,}"
    )

    print(
        f"Columns:               "
        f"{profile['columns']}"
    )

    print(
        f"Duplicate rows:        "
        f"{profile['duplicate_rows']:,}"
    )

    print(
        f"Total missing values:  "
        f"{profile['total_missing_values']:,}"
    )

    # -----------------------------------------------------
    # COLUMN GROUPS
    # -----------------------------------------------------

    print("\nCOLUMN GROUPS")
    print("-" * 65)

    print(
        f"Numeric:               "
        f"{len(profile['numeric_columns'])}"
    )

    print(
        f"Dates:                 "
        f"{len(profile['date_columns'])}"
    )

    print(
        f"Identifiers:           "
        f"{len(profile['identifier_columns'])}"
    )

    print(
        f"Categorical:           "
        f"{len(profile['categorical_columns'])}"
    )

    print(
        f"Text/High-cardinality: "
        f"{len(profile['text_columns'])}"
    )

    # -----------------------------------------------------
    # COLUMN DETAILS
    # -----------------------------------------------------

    print("\nCOLUMN DETAILS")
    print("-" * 65)

    for item in profile["column_profiles"]:

        print(
            f"\nColumn: {item['column']}"
        )

        print(
            f"  Semantic type: "
            f"{item['type']}"
        )

        print(
            f"  Data type:     "
            f"{item['data_type']}"
        )

        print(
            f"  Missing:       "
            f"{item['missing_count']:,} "
            f"({item['missing_percentage']}%)"
        )

        print(
            f"  Unique:        "
            f"{item['unique_values']:,} "
            f"({item['unique_percentage']}%)"
        )

        # Numeric details
        if item["type"] == "numeric":

            print(
                f"  Min:           "
                f"{item['min']}"
            )

            print(
                f"  Max:           "
                f"{item['max']}"
            )

            print(
                f"  Mean:          "
                f"{item['mean']}"
            )

            print(
                f"  Median:        "
                f"{item['median']}"
            )

            print(
                f"  Std Dev:       "
                f"{item['std']}"
            )

        # Date details
        elif item["type"] == "date":

            print(
                f"  Start date:    "
                f"{item['min_date']}"
            )

            print(
                f"  End date:      "
                f"{item['max_date']}"
            )

    print("\n")
    print("=" * 65)
    print("              END OF DATA PROFILE")
    print("=" * 65)


# ---------------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------------

if __name__ == "__main__":

    print("ADIS DATA PROFILER")
    print("-" * 65)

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

        # Generate profile
        profile = profile_dataset(df)

        # Display profile
        print_profile(profile)

    except Exception as error:

        print("\nERROR:")
        print(error)