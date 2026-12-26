
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

# Load orders
orders = pd.read_csv(DATA_DIR / "orders.csv")

print("\n========== DATA QUALITY AUDIT ==========\n")

# 1. Duplicate analysis
print("1. DUPLICATE ANALYSIS")

print("Total rows:", len(orders))
print("Exact duplicate rows:", orders.duplicated().sum())
print("Duplicate order IDs:", orders["order_id"].duplicated().sum())


# 2. City analysis
print("\n2. CITY SPELLING ANALYSIS")

print(orders["city"].value_counts(dropna=False))


# 3. Timestamp analysis
print("\n3. TIMESTAMP ANALYSIS")

timestamps = orders["created_at"].astype(str)

utc_rows = timestamps.str.endswith("Z").sum()
non_utc_rows = len(timestamps) - utc_rows

print("UTC timestamp rows:", utc_rows)
print("Without explicit timezone:", non_utc_rows)


# 4. Order status analysis
print("\n4. ORDER STATUS ANALYSIS")

print(orders["status"].value_counts(dropna=False))


# 5. Test orders
print("\n5. TEST ORDER ANALYSIS")

print(orders["is_test"].value_counts(dropna=False))


# 6. Negative values
print("\n6. NEGATIVE VALUE ANALYSIS")

for column in ["gmv", "discount", "delivery_fee"]:

    print(
        column,
        "negative rows:",
        (orders[column] < 0).sum()
    )


# 7. Missing values
print("\n7. MISSING VALUES")

print(orders.isnull().sum())


# 8. Delivery time analysis
print("\n8. DELIVERY TIME ANALYSIS")

print("Missing delivery times:",
      orders["delivered_minutes"].isnull().sum())

print("Zero or negative delivery times:",
      (orders["delivered_minutes"].dropna() <= 0).sum())


# 9. Customer and store relationships
print("\n9. RELATIONSHIP CHECK")

customers = pd.read_csv(DATA_DIR / "customers.csv")
stores = pd.read_csv(DATA_DIR / "stores.csv")
riders = pd.read_csv(DATA_DIR / "riders.csv")

print("Unknown customers:",
      (~orders["customer_id"].isin(customers["customer_id"])).sum())

print("Unknown stores:",
      (~orders["store_id"].isin(stores["store_id"])).sum())

print("Unknown riders:",
      (~orders["rider_id"].isin(riders["rider_id"])).sum())


print("\n========== AUDIT COMPLETED ==========")
