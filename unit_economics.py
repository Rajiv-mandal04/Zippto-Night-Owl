
import pandas as pd
import json
from pathlib import Path

# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CLEANED_DIR = BASE_DIR / "data" / "cleaned"
RAW_DIR = BASE_DIR / "data" / "raw"

OUTPUT_DIR = CLEANED_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

orders = pd.read_csv(CLEANED_DIR / "delivered_orders.csv")
refunds = pd.read_csv(CLEANED_DIR / "refunded_orders.csv")
stores = pd.read_csv(RAW_DIR / "stores.csv")
rider_costs = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")

with open(RAW_DIR / "cost_sheet.json", "r") as file:
    cost_sheet = json.load(file)

print("All files loaded successfully.")


# ==========================================
# 3. DATA TYPE CONVERSION
# ==========================================

orders["created_at"] = pd.to_datetime(orders["created_at"])
refunds["created_at"] = pd.to_datetime(refunds["created_at"])

orders["gmv"] = pd.to_numeric(orders["gmv"])
orders["discount"] = pd.to_numeric(orders["discount"])
orders["delivery_fee"] = pd.to_numeric(orders["delivery_fee"])

refunds["gmv"] = pd.to_numeric(refunds["gmv"])


# ==========================================
# 4. REFUND MATCHING
# ==========================================

# Remove -R suffix from refund order IDs.
refunds["original_order_id"] = (
    refunds["order_id"].str.replace(r"-R$", "", regex=True)
)

# Refund amounts are negative.
# Convert to positive values for subtraction.
refunds["refund_amount"] = refunds["gmv"].abs()

refund_summary = (
    refunds.groupby("original_order_id")["refund_amount"]
    .sum()
    .reset_index()
)

orders = orders.merge(
    refund_summary,
    left_on="order_id",
    right_on="original_order_id",
    how="left"
)

orders["refund_amount"] = orders["refund_amount"].fillna(0)

print(
    "Refunds matched:",
    orders["refund_amount"].gt(0).sum()
)


# ==========================================
# 5. REVENUE CALCULATION
# ==========================================

gross_margin_rate = cost_sheet["gross_margin_on_goods"]

orders["net_gmv_after_refund"] = (
    orders["gmv"] - orders["refund_amount"]
)

orders["goods_revenue"] = (
    orders["net_gmv_after_refund"] - orders["discount"]
) * gross_margin_rate

orders["net_revenue"] = (
    orders["goods_revenue"] + orders["delivery_fee"]
)


# ==========================================
# 6. RIDER COST
# ==========================================

orders["hour"] = orders["created_at"].dt.hour

orders = orders.merge(
    rider_costs,
    on="hour",
    how="left"
)

if orders["rider_cost_per_order"].isna().any():
    raise ValueError(
        "Some orders do not have a matching rider cost."
    )


# ==========================================
# 7. PACKAGING COST
# ==========================================

packaging_cost = cost_sheet["packaging_cost_per_order"]

orders["packaging_cost"] = packaging_cost


# ==========================================
# 8. NIGHT / DAY CLASSIFICATION
# ==========================================

orders["order_date"] = orders["created_at"].dt.date

orders["period"] = orders["hour"].apply(
    lambda hour: "Night" if 0 <= hour < 4 else "Day"
)

orders["hour_band"] = orders["hour"].apply(
    lambda hour: f"{hour:02d}:00-{hour + 1:02d}:00"
    if 0 <= hour < 4 else "Day"
)


# ==========================================
# 9. NIGHT STORE COST
# ==========================================

launch_date = pd.Timestamp("2026-09-28").date()

night_orders = orders[
    (orders["period"] == "Night") &
    (orders["order_date"] >= launch_date)
].copy()

night_enabled_stores = stores[
    stores["night_enabled"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    )
].copy()

night_store_cost = cost_sheet[
    "night_store_cost_per_store_per_night_inr"
]

# Generate all store-night combinations.
last_date = orders["order_date"].max()

dates = pd.date_range(
    start=launch_date,
    end=last_date,
    freq="D"
).date

store_nights = pd.MultiIndex.from_product(
    [night_enabled_stores["store_id"], dates],
    names=["store_id", "order_date"]
).to_frame(index=False)

store_nights = store_nights.merge(
    night_enabled_stores[["store_id", "city"]],
    on="store_id",
    how="left"
)

# Every night-enabled store incurs fixed cost.
store_nights["fixed_cost"] = night_store_cost

# Count night orders per store and date.
store_night_counts = (
    night_orders.groupby(["store_id", "order_date"])
    .size()
    .reset_index(name="night_order_count")
)

store_nights = store_nights.merge(
    store_night_counts,
    on=["store_id", "order_date"],
    how="left"
)

store_nights["night_order_count"] = (
    store_nights["night_order_count"].fillna(0).astype(int)
)

# Allocate fixed cost among orders in each store-night.
store_nights["allocated_cost"] = 0.0

active = store_nights["night_order_count"] > 0

store_nights.loc[active, "allocated_cost"] = (
    store_nights.loc[active, "fixed_cost"] /
    store_nights.loc[active, "night_order_count"]
)

# Identify zero-order store-night costs.
zero_order_costs = store_nights[
    store_nights["night_order_count"] == 0
].groupby(["city", "order_date"])["fixed_cost"].sum()

# Allocate zero-order store costs across other
# night orders in the same city and date.
city_night_counts = (
    night_orders.groupby(["city", "order_date"])
    .size()
)

extra_cost_per_order = (
    zero_order_costs / city_night_counts
).rename("extra_zero_store_cost_per_order")

night_orders = night_orders.merge(
    store_nights[
        ["store_id", "order_date", "allocated_cost"]
    ],
    on=["store_id", "order_date"],
    how="left"
)

night_orders["allocated_cost"] = (
    night_orders["allocated_cost"].fillna(0)
)

night_orders = night_orders.merge(
    extra_cost_per_order.reset_index(),
    on=["city", "order_date"],
    how="left"
)

night_orders["extra_zero_store_cost_per_order"] = (
    night_orders["extra_zero_store_cost_per_order"].fillna(0)
)

night_orders["night_store_cost"] = (
    night_orders["allocated_cost"] +
    night_orders["extra_zero_store_cost_per_order"]
)


# ==========================================
# 10. MERGE NIGHT STORE COST BACK
# ==========================================

orders = orders.merge(
    night_orders[
        ["order_id", "night_store_cost"]
    ],
    on="order_id",
    how="left"
)

orders["night_store_cost"] = (
    orders["night_store_cost"].fillna(0)
)


# ==========================================
# 11. CONTRIBUTION MARGIN
# ==========================================

orders["contribution_margin"] = (
    orders["net_revenue"]
    - orders["rider_cost_per_order"]
    - orders["packaging_cost"]
    - orders["night_store_cost"]
)


# ==========================================
# 12. FILTER DATA SINCE LAUNCH
# ==========================================

# Keep all 16 weeks in the detailed order-level file.
# Use only post-launch orders for business summaries.

analysis_orders = orders[
    orders["order_date"] >= launch_date
].copy()

print("\nOrders across all 16 weeks:", len(orders))
print("Orders since launch:", len(analysis_orders))


# ==========================================
# 13. NIGHT VS DAY SUMMARY
# ==========================================

period_summary = (
    analysis_orders.groupby("period")
    .agg(
        total_orders=("order_id", "count"),
        total_revenue=("net_revenue", "sum"),
        total_rider_cost=("rider_cost_per_order", "sum"),
        total_packaging_cost=("packaging_cost", "sum"),
        total_night_store_cost=("night_store_cost", "sum"),
        total_contribution_margin=("contribution_margin", "sum")
    )
    .reset_index()
)

period_summary["margin_per_order"] = (
    period_summary["total_contribution_margin"] /
    period_summary["total_orders"]
)


# ==========================================
# 14. CITY-WISE SUMMARY
# ==========================================

city_summary = (
    analysis_orders.groupby(["city", "period"])
    .agg(
        total_orders=("order_id", "count"),
        total_revenue=("net_revenue", "sum"),
        total_contribution_margin=("contribution_margin", "sum")
    )
    .reset_index()
)

city_summary["margin_per_order"] = (
    city_summary["total_contribution_margin"] /
    city_summary["total_orders"]
)


# ==========================================
# 15. NIGHT HOUR SUMMARY
# ==========================================

hour_summary = (
    analysis_orders[
        analysis_orders["period"] == "Night"
    ]
    .groupby("hour_band")
    .agg(
        total_orders=("order_id", "count"),
        total_revenue=("net_revenue", "sum"),
        total_contribution_margin=("contribution_margin", "sum")
    )
    .reset_index()
)

hour_summary["margin_per_order"] = (
    hour_summary["total_contribution_margin"] /
    hour_summary["total_orders"]
)


# ==========================================
# 16. SAVE OUTPUTS
# ==========================================

orders.to_csv(
    OUTPUT_DIR / "orders_with_economics.csv",
    index=False
)

period_summary.to_csv(
    OUTPUT_DIR / "period_economics.csv",
    index=False
)

city_summary.to_csv(
    OUTPUT_DIR / "city_economics.csv",
    index=False
)

hour_summary.to_csv(
    OUTPUT_DIR / "hour_economics.csv",
    index=False
)

store_nights.to_csv(
    OUTPUT_DIR / "store_night_cost_audit.csv",
    index=False
)


# ==========================================
# 17. PRINT RESULTS
# ==========================================

print("\n========== NIGHT VS DAY ==========")
print(period_summary.round(2).to_string(index=False))

print("\n========== CITY ECONOMICS ==========")
print(city_summary.round(2).to_string(index=False))

print("\n========== NIGHT HOUR ECONOMICS ==========")
print(hour_summary.round(2).to_string(index=False))

print("\n========== STORE COST AUDIT ==========")

print("Total store-nights:", len(store_nights))

print(
    "Zero-order store-nights:",
    (store_nights["night_order_count"] == 0).sum()
)

print(
    "Total fixed store cost:",
    round(store_nights["fixed_cost"].sum(), 2)
)

print("\nAll economics files saved successfully.")
