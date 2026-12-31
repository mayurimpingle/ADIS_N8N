from pathlib import Path
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def load_dataset(file_path):
    """
    Load a CSV or Excel dataset into a pandas DataFrame.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {path.suffix}. "
            f"Supported types: {SUPPORTED_EXTENSIONS}"
        )

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    return df


def get_dataset_summary(df):
    """
    Generate a basic summary of the loaded dataset.
    """

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "column_names": df.columns.tolist(),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 2
        )
    }


if __name__ == "__main__":

    print("ADIS DATA INGESTION ENGINE")
    print("-" * 40)

    # Your actual dataset location
    file_path = r"C:\Users\jyoti\OneDrive\Desktop\ADIS\data\sample\SQL Dataset - Neww.xlsx - Order Items.csv"

    try:
        df = load_dataset(file_path)

        summary = get_dataset_summary(df)

        print("Dataset loaded successfully!")
        print(f"Rows: {summary['rows']}")
        print(f"Columns: {summary['columns']}")
        print(f"Memory: {summary['memory_usage_mb']} MB")

        print("\nColumns:")

        for column in summary["column_names"]:
            print(f"  - {column}")

    except Exception as error:
        print(f"\nERROR: {error}")