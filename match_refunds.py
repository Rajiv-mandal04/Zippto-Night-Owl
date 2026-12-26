
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CLEAN_DIR = BASE_DIR / "data" / "cleaned"

delivered = pd.read_csv(CLEAN_DIR / "delivered_orders.csv")
refunded = pd.read_csv(CLEAN_DIR / "refunded_orders.csv")

# Remove refund suffix
refunded["original_order_id"] = (
    refunded["order_id"].str.replace(r"-R$", "", regex=True)
)

# Match refund records with original delivered orders
matched = refunded.merge(
    delivered,
    left_on="original_order_id",
    right_on="order_id",
    how="left",
    suffixes=("_refund", "_original"),
    indicator=True
)

print("\n========== REFUND MATCHING ANALYSIS ==========")

print("\n1. MATCHING RESULTS")

print(matched["_merge"].value_counts())

matched_records = matched[matched["_merge"] == "both"].copy()

print("\nMatched refunds:", len(matched_records))
print("Unmatched refunds:", len(matched) - len(matched_records))

# 2. Refund amount comparison
matched_records["refund_amount"] = matched_records["gmv_refund"].abs()

matched_records["refund_exceeds_original"] = (
    matched_records["refund_amount"] >
    matched_records["gmv_original"]
)

print("\n2. REFUND AMOUNT CHECK")

print(
    "Refunds exceeding original GMV:",
    matched_records["refund_exceeds_original"].sum()
)

print("Total matched refund amount:", matched_records["refund_amount"].sum())
print("Total original GMV of matched orders:", matched_records["gmv_original"].sum())

# 3. City comparison
print("\n3. CITY MISMATCH")

print(
    "Different cities:",
    (matched_records["city_refund"] != matched_records["city_original"]).sum()
)

# 4. Timestamp comparison
matched_records["refund_time"] = pd.to_datetime(
    matched_records["created_at_refund"], utc=True
)

matched_records["original_time"] = pd.to_datetime(
    matched_records["created_at_original"], utc=True
)

matched_records["time_difference_hours"] = (
    matched_records["refund_time"] -
    matched_records["original_time"]
).dt.total_seconds() / 3600

print("\n4. REFUND TIMING")

print("Negative time differences:", (matched_records["time_difference_hours"] < 0).sum())

print(
    matched_records["time_difference_hours"].describe()
)

# 5. Sample matches
print("\n5. SAMPLE MATCHED RECORDS")

print(
    matched_records[
        [
            "original_order_id",
            "gmv_original",
            "gmv_refund",
            "city_original",
            "time_difference_hours"
        ]
    ].head(15).to_string(index=False)
)

print("\n========== MATCHING COMPLETED ==========")
