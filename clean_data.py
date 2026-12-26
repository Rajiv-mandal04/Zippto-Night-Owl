
import pandas as pd
import json
from pathlib import Path

# 1. PATHS

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "cleaned"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

orders = pd.read_csv(RAW_DIR / "orders.csv")

initial_rows = len(orders)

print("\n========== DATA CLEANING STARTED ==========")
print("Original rows:", initial_rows)

# 2. REMOVE EXACT DUPLICATES

exact_duplicates = orders.duplicated().sum()

orders = orders.drop_duplicates().copy()

print("\nExact duplicates removed:", exact_duplicates)

# 3. STANDARDIZE CITY NAMES

city_mapping = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",

    "mumbai": "Mumbai",
    "bombay": "Mumbai",

    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",

    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad"
}

orders["city"] = (
    orders["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

print("\nCity standardization completed.")

# 4. CONVERT TIMESTAMPS TO IST

def convert_to_ist(value):

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Kolkata")

    return timestamp.tz_convert("Asia/Kolkata")


orders["created_at"] = orders["created_at"].apply(convert_to_ist)

print("Timestamps converted to IST.")

# 5. REMOVE DUPLICATE ORDER IDs

orders["source_priority"] = (
    orders["source_system"]
    .map({"app": 1, "legacy_pos": 2})
    .fillna(3)
)

orders = orders.sort_values(
    ["source_priority", "order_id"]
)

duplicate_order_rows = orders.duplicated(
    subset="order_id"
).sum()

orders = orders.drop_duplicates(
    subset="order_id",
    keep="first"
).copy()

orders.drop(columns=["source_priority"], inplace=True)

print("Duplicate order rows removed:", duplicate_order_rows)

# ==========================================
# 6. EXCLUDE TEST ORDERS
# ==========================================

test_orders = orders[orders["is_test"] == True].copy()

orders = orders[orders["is_test"] == False].copy()

print("Test orders excluded:", len(test_orders))

# ==========================================
# 7. SEPARATE ORDER STATUSES
# ==========================================

delivered = orders[
    orders["status"] == "DELIVERED"
].copy()

refunded = orders[
    orders["status"] == "REFUNDED"
].copy()

cancelled = orders[
    orders["status"] == "CANCELLED"
].copy()

# ==========================================
# 8. SAVE CLEANED FILES
# ==========================================

delivered.to_csv(
    CLEAN_DIR / "delivered_orders.csv",
    index=False
)

refunded.to_csv(
    CLEAN_DIR / "refunded_orders.csv",
    index=False
)

cancelled.to_csv(
    CLEAN_DIR / "cancelled_orders.csv",
    index=False
)

# Save excluded test records for audit
test_orders.to_csv(
    CLEAN_DIR / "excluded_test_orders.csv",
    index=False
)

# ==========================================
# 9. CLEANING SUMMARY
# ==========================================

summary = {
    "original_rows": initial_rows,
    "exact_duplicates_removed": int(exact_duplicates),
    "duplicate_order_rows_removed": int(duplicate_order_rows),
    "test_orders_excluded": int(len(test_orders)),
    "delivered_orders": int(len(delivered)),
    "refunded_orders": int(len(refunded)),
    "cancelled_orders": int(len(cancelled))
}

with open(CLEAN_DIR / "cleaning_summary.json", "w") as file:
    json.dump(summary, file, indent=4)

print("\n========== CLEANING SUMMARY ==========")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nCleaned files saved in:", CLEAN_DIR)
print("\n========== CLEANING COMPLETED ==========")
