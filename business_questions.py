
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PATHS AND FILES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"
CLEANED_DIR = BASE_DIR / "data" / "cleaned"

OUTPUT_DIR = BASE_DIR / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LAUNCH_DATE = pd.Timestamp("2026-09-28").date()

orders = pd.read_csv(CLEANED_DIR / "orders_with_economics.csv")
refunds = pd.read_csv(CLEANED_DIR / "refunded_orders.csv")
assignments = pd.read_csv(RAW_DIR / "experiment_assignment.csv")

# ==========================================
# 2. PREPARE DATA
# ==========================================

orders["created_at"] = pd.to_datetime(orders["created_at"])
refunds["created_at"] = pd.to_datetime(refunds["created_at"])

orders["order_date"] = orders["created_at"].dt.date
orders["hour"] = orders["created_at"].dt.hour

orders["period"] = orders["hour"].apply(
    lambda h: "Night" if 0 <= h < 4 else "Day"
)

orders["is_night"] = orders["period"] == "Night"

# Orders since launch
post_launch = orders[
    orders["order_date"] >= LAUNCH_DATE
].copy()

# ==========================================
# QUESTION 1
# Total delivered orders across all 16 weeks
# ==========================================

q1 = len(orders)

# ==========================================
# QUESTION 2
# Net GMV by city since launch
# ==========================================

refunds["original_order_id"] = (
    refunds["order_id"].str.replace(r"-R$", "", regex=True)
)

refunds["refund_amount"] = refunds["gmv"].abs()

refund_map = refunds.groupby(
    "original_order_id"
)["refund_amount"].sum()

post_launch["refund_amount"] = (
    post_launch["order_id"].map(refund_map).fillna(0)
)

post_launch["net_gmv"] = (
    post_launch["gmv"] - post_launch["refund_amount"]
)

q2 = (
    post_launch.groupby("city")
    .agg(
        gross_gmv=("gmv", "sum"),
        refunds=("refund_amount", "sum"),
        net_gmv=("net_gmv", "sum")
    )
    .reset_index()
    .sort_values("net_gmv", ascending=False)
)

# ==========================================
# QUESTION 3
# Night order share since launch
# ==========================================

night_orders = post_launch[
    post_launch["is_night"]
]

q3 = (
    len(night_orders) / len(post_launch)
) * 100

# ==========================================
# QUESTION 4
# AOV: Night vs Day
# ==========================================

q4 = (
    post_launch.groupby("period")
    .agg(
        total_orders=("order_id", "count"),
        total_gmv=("gmv", "sum")
    )
    .reset_index()
)

q4["aov"] = (
    q4["total_gmv"] / q4["total_orders"]
)

# ==========================================
# QUESTION 5
# On-time delivery percentage
# ==========================================

post_launch["on_time"] = (
    post_launch["delivered_minutes"]
    <= post_launch["promised_minutes"]
)

q5 = (
    post_launch.groupby("period")
    .agg(
        total_orders=("order_id", "count"),
        orders_with_delivery_time=("on_time", "count"),
        on_time_orders=("on_time", "sum")
    )
    .reset_index()
)

q5["on_time_percentage"] = (
    q5["on_time_orders"] /
    q5["orders_with_delivery_time"] * 100
)

# ==========================================
# QUESTION 6
# Contribution margin per order
# ==========================================

q6 = (
    post_launch.groupby("period")
    .agg(
        total_orders=("order_id", "count"),
        total_contribution_margin=(
            "contribution_margin", "sum"
        )
    )
    .reset_index()
)

q6["margin_per_order"] = (
    q6["total_contribution_margin"] /
    q6["total_orders"]
)

# ==========================================
# QUESTION 7
# City with worst night contribution margin
# ==========================================

q7 = (
    post_launch[post_launch["is_night"]]
    .groupby("city")
    .agg(
        night_orders=("order_id", "count"),
        total_margin=("contribution_margin", "sum")
    )
    .reset_index()
)

q7["margin_per_order"] = (
    q7["total_margin"] / q7["night_orders"]
)

q7 = q7.sort_values("margin_per_order")

# ==========================================
# QUESTION 8
# Night repeat customer rate
# ==========================================

customer_night_orders = (
    night_orders.groupby("customer_id")
    .size()
)

customers_with_night_orders = len(customer_night_orders)

repeat_customers = (
    customer_night_orders >= 2
).sum()

q8 = (
    repeat_customers / customers_with_night_orders
) * 100

# ==========================================
# QUESTION 9
# Refund rate: Night vs Day
# ==========================================

q9 = (
    post_launch.groupby("period")
    .agg(
        gross_gmv=("gmv", "sum"),
        refunded_gmv=("refund_amount", "sum")
    )
    .reset_index()
)

q9["refund_rate_percentage"] = (
    q9["refunded_gmv"] / q9["gross_gmv"] * 100
)

# ==========================================
# QUESTION 10
# Duplicate order rows removed
# ==========================================

q10 = 3702

# 1,133 exact duplicate rows + 2,569
# additional duplicate order records removed.

# ==========================================
# QUESTION 11
# Raw rows with UTC timestamps
# ==========================================

raw_orders = pd.read_csv(
    RAW_DIR / "orders.csv",
    usecols=["created_at"]
)

utc_rows = (
    raw_orders["created_at"]
    .astype(str)
    .str.endswith("Z")
)

q11 = int(utc_rows.sum())

# ==========================================
# QUESTION 12
# Experiment: Night orders per assigned user
# ==========================================

assignments["assigned_at"] = pd.to_datetime(
    assignments["assigned_at"]
)

# One assigned customer should have one assignment.
if assignments["customer_id"].duplicated().any():
    raise ValueError(
        "Duplicate customer assignments found. "
        "Investigate before calculating experiment results."
    )

# Count night orders per customer since launch.
customer_night_counts = (
    night_orders.groupby("customer_id")
    .size()
    .rename("night_orders")
)

experiment = assignments.merge(
    customer_night_counts,
    on="customer_id",
    how="left"
)

experiment["night_orders"] = (
    experiment["night_orders"].fillna(0)
)

q12 = (
    experiment.groupby("experiment_group")
    .agg(
        assigned_users=("customer_id", "nunique"),
        total_night_orders=("night_orders", "sum")
    )
    .reset_index()
)

q12["night_orders_per_user"] = (
    q12["total_night_orders"] /
    q12["assigned_users"]
)

# Calculate percentage lift.
rates = q12.set_index(
    "experiment_group"
)["night_orders_per_user"]

if "free_delivery" not in rates.index or "control" not in rates.index:
    raise ValueError(
        "Expected experiment groups 'free_delivery' and 'control'. "
        f"Found: {list(rates.index)}"
    )

free_rate = rates["free_delivery"]
control_rate = rates["control"]

if control_rate == 0:
    lift = float("nan")
else:
    lift = (
        (free_rate - control_rate) /
        control_rate
    ) * 100

# ==========================================
# SAVE REPORTS
# ==========================================

q2.to_csv(OUTPUT_DIR / "q2_net_gmv_by_city.csv", index=False)
q4.to_csv(OUTPUT_DIR / "q4_aov.csv", index=False)
q5.to_csv(OUTPUT_DIR / "q5_on_time_delivery.csv", index=False)
q6.to_csv(OUTPUT_DIR / "q6_contribution_margin.csv", index=False)
q7.to_csv(OUTPUT_DIR / "q7_city_night_profitability.csv", index=False)
q9.to_csv(OUTPUT_DIR / "q9_refund_rate.csv", index=False)
q12.to_csv(OUTPUT_DIR / "q12_experiment_results.csv", index=False)

# ==========================================
# PRINT ALL ANSWERS
# ==========================================

print("\n========== ZIPPTO BUSINESS QUESTIONS ==========")

print("\nQ1. Total delivered orders (16 weeks):")
print(f"{q1:,}")

print("\nQ2. Net GMV by city since launch:")
print(q2.round(2).to_string(index=False))

print("\nQ3. Night order share since launch:")
print(f"{q3:.2f}%")

print("\nQ4. Average order value: Night vs Day:")
print(q4.round(2).to_string(index=False))

print("\nQ5. On-time delivery: Night vs Day:")
print(q5.round(2).to_string(index=False))

print("\nQ6. Contribution margin per order:")
print(q6.round(2).to_string(index=False))

print("\nQ7. City with worst night profitability:")
print(q7.round(2).to_string(index=False))

print("\nQ8. Night repeat customer rate:")
print(f"{q8:.2f}%")
print(f"Repeat customers: {repeat_customers:,}")
print(f"Customers with night orders: {customers_with_night_orders:,}")

print("\nQ9. Refund rate: Night vs Day:")
print(q9.round(2).to_string(index=False))

print("\nQ10. Duplicate order rows removed:")
print(f"{q10:,}")

print("\nQ11. Raw rows with UTC timestamps:")
print(f"{q11:,}")

print("\nQ12. Experiment results:")
print(q12.round(4).to_string(index=False))
print(f"\nFree delivery lift: {lift:.2f}%")

print("\nAll business question reports saved successfully.")
