
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw"

orders = pd.read_csv(DATA_DIR / "orders.csv")

# Find every row whose order_id appears more than once
duplicates = orders[
    orders.duplicated(subset="order_id", keep=False)
].copy()

print("\n========== DUPLICATE ORDER INVESTIGATION ==========")

print("\nTotal rows with duplicated order IDs:", len(duplicates))
print("Unique duplicated order IDs:", duplicates["order_id"].nunique())

print("\n1. Example duplicate order IDs:")
print(duplicates["order_id"].value_counts().head(10))

print("\n2. Sample duplicate records:")
print(
    duplicates.sort_values("order_id")
    .head(20)
    .to_string(index=False)
)

print("\n3. Status combinations:")
status_combinations = (
    duplicates.groupby("order_id")["status"]
    .agg(lambda x: " | ".join(x.astype(str)))
)

print(status_combinations.value_counts().head(15))

print("\n4. Duplicate IDs with multiple statuses:")
multiple_status = duplicates.groupby("order_id")["status"].nunique()
print((multiple_status > 1).sum())

print("\n5. Duplicate IDs with different GMV values:")
different_gmv = duplicates.groupby("order_id")["gmv"].nunique()
print((different_gmv > 1).sum())

print("\n6. Duplicate IDs with different timestamps:")
different_timestamps = duplicates.groupby("order_id")["created_at"].nunique()
print((different_timestamps > 1).sum())

print("\n========== INVESTIGATION COMPLETED ==========")
