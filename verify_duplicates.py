
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

orders = pd.read_csv(DATA_DIR / "orders.csv")

# Convert all timestamps to IST correctly
def convert_to_ist(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        # Naive timestamps are treated as IST
        return timestamp.tz_localize("Asia/Kolkata")

    # Explicit timezone timestamps are converted to IST
    return timestamp.tz_convert("Asia/Kolkata")


orders["created_at_ist"] = orders["created_at"].apply(convert_to_ist)

duplicates = orders[
    orders.duplicated(subset="order_id", keep=False)
].copy()

print("\n========== DUPLICATE VERIFICATION ==========")

# 1. Check timestamps after IST conversion
timestamp_counts = (
    duplicates.groupby("order_id")["created_at_ist"].nunique()
)

print("\n1. Duplicate IDs with different IST timestamps:")
print((timestamp_counts > 1).sum())

# 2. Check all business fields except known source differences
ignore_columns = [
    "order_id",
    "created_at",
    "created_at_ist",
    "source_system",
    "city"
]

compare_columns = [
    col for col in orders.columns
    if col not in ignore_columns
]

different_records = (
    duplicates.groupby("order_id")[compare_columns]
    .nunique()
    .gt(1)
    .any(axis=1)
)

print("\n2. Duplicate IDs with different business data:")
print(different_records.sum())

# 3. Check source system combinations
source_combinations = (
    duplicates.groupby("order_id")["source_system"]
    .agg(lambda x: " | ".join(sorted(set(x.astype(str)))))
)

print("\n3. Source system combinations:")
print(source_combinations.value_counts())

# 4. Check city variations
city_combinations = (
    duplicates.groupby("order_id")["city"]
    .nunique()
)

print("\n4. Duplicate IDs with different city spellings:")
print((city_combinations > 1).sum())

print("\n========== VERIFICATION COMPLETED ==========")
