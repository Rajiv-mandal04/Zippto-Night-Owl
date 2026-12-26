
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "data" / "cleaned"

delivered = pd.read_csv(CLEAN_DIR / "delivered_orders.csv")
refunded = pd.read_csv(CLEAN_DIR / "refunded_orders.csv")

print("\n========== REFUND INVESTIGATION ==========")

# 1. Refund GMV analysis
print("\n1. REFUND AMOUNT ANALYSIS")

print("Refund records:", len(refunded))
print("Total refunded GMV:", refunded["gmv"].sum())
print("Average refund GMV:", refunded["gmv"].mean())
print("Positive refund GMV:", (refunded["gmv"] > 0).sum())
print("Negative refund GMV:", (refunded["gmv"] < 0).sum())

# 2. Check whether refund IDs exist in delivered orders
print("\n2. ORDER ID RELATIONSHIP")

delivered_ids = set(delivered["order_id"])
refunded_ids = set(refunded["order_id"])

print("Refund IDs also in delivered:", len(refunded_ids & delivered_ids))
print("Refund IDs not in delivered:", len(refunded_ids - delivered_ids))

# 3. Customer relationship
print("\n3. CUSTOMER RELATIONSHIP")

delivered_customers = set(delivered["customer_id"])
refunded_customers = set(refunded["customer_id"])

print(
    "Refund customers also in delivered:",
    len(refunded_customers & delivered_customers)
)

# 4. Sample refunded records
print("\n4. SAMPLE REFUNDED RECORDS")

columns = [
    "order_id",
    "customer_id",
    "city",
    "created_at",
    "status",
    "gmv",
    "discount",
    "delivery_fee"
]

print(refunded[columns].head(15).to_string(index=False))

# 5. Refund records by city
print("\n5. REFUNDS BY CITY")

print(
    refunded.groupby("city")
    .agg(
        refund_records=("order_id", "count"),
        refund_gmv=("gmv", "sum")
    )
)

print("\n========== INVESTIGATION COMPLETED ==========")
