
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CLEANED_DIR = BASE_DIR / "data" / "cleaned"
RAW_DIR = BASE_DIR / "data" / "raw"

orders = pd.read_csv(
    CLEANED_DIR / "orders_with_economics.csv"
)

assignments = pd.read_csv(
    RAW_DIR / "experiment_assignment.csv"
)

# ==========================================
# 1. TIMEZONE STANDARDIZATION
# ==========================================

def convert_to_ist(value):
    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Kolkata")

    return timestamp.tz_convert("Asia/Kolkata")


orders["created_at"] = pd.to_datetime(
    orders["created_at"], utc=True
).dt.tz_convert("Asia/Kolkata")

assignments["assigned_at"] = (
    assignments["assigned_at"]
    .apply(convert_to_ist)
)

LAUNCH_DATE = pd.Timestamp(
    "2026-09-28"
).date()

orders["order_date"] = orders["created_at"].dt.date
orders["hour"] = orders["created_at"].dt.hour

orders["period"] = orders["hour"].apply(
    lambda h: "Night" if 0 <= h < 4 else "Day"
)

post_launch = orders[
    orders["order_date"] >= LAUNCH_DATE
].copy()


# ==========================================
# 2. DELIVERY TIME VALIDATION
# ==========================================

print("\n========== DELIVERY TIME VALIDATION ==========")

print("Total post-launch orders:", len(post_launch))

print(
    "Missing delivered_minutes:",
    post_launch["delivered_minutes"].isna().sum()
)

print(
    "Missing promised_minutes:",
    post_launch["promised_minutes"].isna().sum()
)

valid_delivery = post_launch.dropna(
    subset=["delivered_minutes", "promised_minutes"]
).copy()

valid_delivery["on_time"] = (
    valid_delivery["delivered_minutes"]
    <= valid_delivery["promised_minutes"]
)

print("\nOn-time delivery using valid records:")

print(
    valid_delivery.groupby("period")
    .agg(
        valid_orders=("order_id", "count"),
        on_time_orders=("on_time", "sum"),
        on_time_percentage=("on_time", "mean")
    )
    .assign(
        on_time_percentage=lambda x:
        x["on_time_percentage"] * 100
    )
    .round(2)
)


# ==========================================
# 3. EXPERIMENT ASSIGNMENT VALIDATION
# ==========================================

print("\n========== EXPERIMENT VALIDATION ==========")

print(
    "Total assigned users:",
    assignments["customer_id"].nunique()
)

print("\nExperiment group sizes:")

print(
    assignments.groupby("experiment_group")
    ["customer_id"].nunique()
)


# ==========================================
# 4. MATCH NIGHT ORDERS WITH ASSIGNMENTS
# ==========================================

night_orders = post_launch[
    post_launch["period"] == "Night"
].copy()

experiment_orders = night_orders.merge(
    assignments[
        ["customer_id", "experiment_group", "assigned_at"]
    ],
    on="customer_id",
    how="inner"
)

# Check that order happened after assignment.
experiment_orders["after_assignment"] = (
    experiment_orders["created_at"]
    >= experiment_orders["assigned_at"]
)

print("\nMatched night orders:", len(experiment_orders))

print(
    "Night orders before assignment:",
    (~experiment_orders["after_assignment"]).sum()
)

print(
    "Night orders after assignment:",
    experiment_orders["after_assignment"].sum()
)


# ==========================================
# 5. ASSIGNMENT DATE RANGE
# ==========================================

print("\nAssignment date range:")

print("First:", assignments["assigned_at"].min())

print("Last:", assignments["assigned_at"].max())


# ==========================================
# 6. CUSTOMER-LEVEL VALIDATION
# ==========================================

print("\n========== CUSTOMER VALIDATION ==========")

print(
    "Unique assigned customers:",
    assignments["customer_id"].nunique()
)

print(
    "Customers with matched night orders:",
    experiment_orders["customer_id"].nunique()
)

print(
    "Customers with at least one post-assignment night order:",
    experiment_orders.loc[
        experiment_orders["after_assignment"],
        "customer_id"
    ].nunique()
)

print("\n========== VALIDATION COMPLETE ==========")
