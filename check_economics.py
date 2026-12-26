
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

orders = pd.read_csv(
    BASE_DIR / "data/cleaned/delivered_orders.csv"
)

stores = pd.read_csv(
    BASE_DIR / "data/raw/stores.csv"
)

orders["created_at"] = pd.to_datetime(orders["created_at"])

launch_date = pd.Timestamp("2026-09-28").date()

orders["order_date"] = orders["created_at"].dt.date
orders["hour"] = orders["created_at"].dt.hour

orders["period"] = orders["hour"].apply(
    lambda h: "Night" if 0 <= h < 4 else "Day"
)

print("\n========== DATE RANGE ==========")
print("First order:", orders["order_date"].min())
print("Last order:", orders["order_date"].max())
print("Launch date:", launch_date)

print("\n========== NIGHT ORDERS ==========")

night = orders[orders["period"] == "Night"]

print("All night orders:", len(night))

print(
    "Night orders before launch:",
    len(night[night["order_date"] < launch_date])
)

print(
    "Night orders since launch:",
    len(night[night["order_date"] >= launch_date])
)

print("\n========== STORE INFORMATION ==========")

print("Total stores:", len(stores))

print(
    "Night-enabled stores:",
    stores["night_enabled"].astype(str).str.lower()
    .isin(["true", "1", "yes"]).sum()
)

print("\n========== NIGHT STORE COVERAGE ==========")

night_after_launch = night[
    night["order_date"] >= launch_date
]

store_night_counts = (
    night_after_launch.groupby(
        ["store_id", "order_date"]
    )
    .size()
)

all_dates = pd.date_range(
    launch_date,
    orders["order_date"].max(),
    freq="D"
).date

enabled_stores = stores[
    stores["night_enabled"].astype(str).str.lower()
    .isin(["true", "1", "yes"])
]

expected_store_nights = (
    len(enabled_stores) * len(all_dates)
)

active_store_nights = len(store_night_counts)

print("Expected store-nights:", expected_store_nights)
print("Active store-nights:", active_store_nights)
print(
    "Zero-order store-nights:",
    expected_store_nights - active_store_nights
)

print("\n========== VALIDATION COMPLETE ==========")
