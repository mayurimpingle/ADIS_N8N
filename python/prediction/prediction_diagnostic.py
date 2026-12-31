from pathlib import Path
import pandas as pd

BASE_DIR = Path(r"C:\Users\jyoti\OneDrive\Desktop\ADIS")

DATA_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "featured_dataset.csv"
)

df = pd.read_csv(DATA_PATH)

df["shipping_limit_date"] = pd.to_datetime(
    df["shipping_limit_date"],
    errors="coerce"
)

df["month"] = (
    df["shipping_limit_date"]
    .dt.to_period("M")
    .dt.to_timestamp()
)

monthly = (
    df.groupby("month")
    .agg(
        sellers=("seller_id", "nunique"),
        orders=("order_id", "nunique"),
        items=("order_id", "count"),
        value=("total_item_value", "sum")
    )
    .reset_index()
)

print("=" * 90)
print("ADIS PREDICTION DATA DIAGNOSTIC")
print("=" * 90)

print("\nMonthly activity:")

print(
    monthly.to_string(index=False)
)

print("\nLast 12 calendar months:")

print(
    monthly.tail(12).to_string(index=False)
)

print("\nDataset date range:")
print(
    df["shipping_limit_date"].min(),
    "to",
    df["shipping_limit_date"].max()
)

print("\nSeller-month activity in final 12 months:")

seller_month = (
    df.groupby(
        ["seller_id", "month"]
    )
    .agg(
        value=("total_item_value", "sum"),
        orders=("order_id", "nunique")
    )
    .reset_index()
)

last_months = monthly["month"].tail(12)

sm = seller_month[
    seller_month["month"].isin(last_months)
].copy()

sm["active"] = (
    sm["value"] > 0
).astype(int)

summary = (
    sm.groupby("month")
    .agg(
        active_sellers=("active", "sum"),
        total_seller_months=("seller_id", "count"),
        value=("value", "sum")
    )
    .reset_index()
)

summary["activity_rate"] = (
    summary["active_sellers"]
    / summary["total_seller_months"]
)

print(
    summary.to_string(index=False)
)

print("=" * 90)