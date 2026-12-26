
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "data" / "cleaned"

delivered = pd.read_csv(CLEAN_DIR / "delivered_orders.csv")
refunded = pd.read_csv(CLEAN_DIR / "refunded_orders.csv")
cancelled = pd.read_csv(CLEAN_DIR / "cancelled_orders.csv")
test = pd.read_csv(CLEAN_DIR / "excluded_test_orders.csv")

print("\n========== CLEANED DATA VALIDATION ==========")

print("\n1. DATASET ROW COUNTS")

print("Delivered:", len(delivered))
print("Refunded:", len(refunded))
print("Cancelled:", len(cancelled))
print("Test:", len(test))

print("\n2. DUPLICATE CHECK")

print("Duplicate delivered IDs:", delivered["order_id"].duplicated().sum())
print("Duplicate refunded IDs:", refunded["order_id"].duplicated().sum())
print("Duplicate cancelled IDs:", cancelled["order_id"].duplicated().sum())

print("\n3. CITY VALIDATION")

print(delivered["city"].value_counts())

print("\n4. TIMESTAMP VALIDATION")

delivered["created_at"] = pd.to_datetime(delivered["created_at"], utc=True)

print("Timezone:", delivered["created_at"].dt.tz)
print("Missing timestamps:", delivered["created_at"].isna().sum())

print("\n5. STATUS VALIDATION")

print("Delivered status:", delivered["status"].unique())
print("Refunded status:", refunded["status"].unique())
print("Cancelled status:", cancelled["status"].unique())

print("\n6. NEGATIVE GMV CHECK")

print("Negative delivered GMV:", (delivered["gmv"] < 0).sum())
print("Negative refunded GMV:", (refunded["gmv"] < 0).sum())

print("\n7. FINAL RECONCILIATION")

total = len(delivered) + len(refunded) + len(cancelled) + len(test)

print("Total categorized records:", total)
print("Difference from original rows:", 340249 - total)

print("\n========== VALIDATION COMPLETED ==========")
