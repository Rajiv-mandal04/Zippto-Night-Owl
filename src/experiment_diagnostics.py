
import pandas as pd
import numpy as np

# ==========================================
# LOAD DATA
# ==========================================

orders = pd.read_csv(
    "data/cleaned/orders_with_economics.csv"
)

assignments = pd.read_csv(
    "data/raw/experiment_assignment.csv"
)

customers = pd.read_csv(
    "data/raw/customers.csv"
)

# ==========================================
# FILTER EXPERIMENT ORDERS
# ==========================================

orders["created_at"] = pd.to_datetime(
    orders["created_at"], utc=True
).dt.tz_convert("Asia/Kolkata")

launch_date = pd.Timestamp(
    "2026-09-28", tz="Asia/Kolkata"
)

night_orders = orders[
    (orders["period"] == "Night") &
    (orders["created_at"] >= launch_date)
].copy()

night_orders = night_orders.merge(
    assignments,
    on="customer_id",
    how="inner"
)

# ==========================================
# 1. REVENUE AND COST COMPARISON
# ==========================================

print("\n========== REVENUE AND COST BY GROUP ==========")

cost_columns = [
    "gmv",
    "discount",
    "delivery_fee",
    "refund_amount",
    "net_revenue",
    "rider_cost_per_order",
    "packaging_cost",
    "night_store_cost",
    "contribution_margin"
]

group_costs = night_orders.groupby(
    "experiment_group"
)[cost_columns].mean()

print(group_costs.round(2).to_string())

# ==========================================
# 2. DELIVERY FEE ANALYSIS
# ==========================================

print("\n========== DELIVERY FEE ANALYSIS ==========")

delivery_analysis = night_orders.groupby(
    "experiment_group"
).agg(
    total_orders=("order_id", "count"),
    average_delivery_fee=("delivery_fee", "mean"),
    zero_delivery_fee_orders=(
        "delivery_fee",
        lambda x: (x == 0).sum()
    ),
    total_delivery_fee=("delivery_fee", "sum")
)

delivery_analysis["zero_fee_percentage"] = (
    delivery_analysis["zero_delivery_fee_orders"] /
    delivery_analysis["total_orders"] * 100
)

print(delivery_analysis.round(2).to_string())

# ==========================================
# 3. CITY DISTRIBUTION BALANCE
# ==========================================

print("\n========== CUSTOMER CITY BALANCE ==========")

print("Customer columns:", customers.columns.tolist())

if "city" in customers.columns:

    customer_groups = assignments.merge(
        customers[["customer_id", "city"]],
        on="customer_id",
        how="left"
    )

    city_balance = pd.crosstab(
        customer_groups["city"],
        customer_groups["experiment_group"],
        normalize="columns"
    ) * 100

    print(city_balance.round(2).to_string())

else:
    print("City column not found in customers.csv")

# ==========================================
# 4. CITY-WISE ORDER DISTRIBUTION
# ==========================================

print("\n========== CITY-WISE NIGHT ORDERS ==========")

city_orders = night_orders.groupby(
    ["city", "experiment_group"]
).agg(
    orders=("order_id", "count"),
    average_margin=("contribution_margin", "mean"),
    average_gmv=("gmv", "mean"),
    average_rider_cost=("rider_cost_per_order", "mean")
).round(2)

print(city_orders.to_string())

# ==========================================
# 5. HOUR-WISE DISTRIBUTION
# ==========================================

print("\n========== HOUR-WISE EXPERIMENT DISTRIBUTION ==========")

hour_analysis = night_orders.groupby(
    ["hour", "experiment_group"]
).agg(
    orders=("order_id", "count"),
    average_margin=("contribution_margin", "mean")
).round(2)

print(hour_analysis.to_string())

# ==========================================
# 6. CUSTOMER SIGNUP DATE BALANCE
# ==========================================

print("\n========== CUSTOMER DATA COLUMNS ==========")

print(customers.dtypes.to_string())

date_columns = [
    col for col in customers.columns
    if "date" in col.lower() or "signup" in col.lower()
]

for column in date_columns:

    print(f"\nDistribution of {column}:")

    date_balance = assignments.merge(
        customers[["customer_id", column]],
        on="customer_id",
        how="left"
    )

    print(
        date_balance.groupby("experiment_group")[column]
        .agg(["count", "min", "max"])
        .to_string()
    )

print("\n========== DIAGNOSTICS COMPLETE ==========")

from scipy.stats import chi2_contingency

print("\n========== RANDOMIZATION BALANCE TEST ==========")

# 1. City distribution test

city_table = pd.crosstab(
    customer_groups["city"],
    customer_groups["experiment_group"]
)

chi2, p_value, dof, expected = chi2_contingency(city_table)

print("\nCity balance:")
print(city_table)

print("Chi-square p-value:", p_value)

# 2. Signup month distribution test

signup_data = assignments.merge(
    customers[["customer_id", "signup_date"]],
    on="customer_id",
    how="left"
)

signup_data["signup_date"] = pd.to_datetime(
    signup_data["signup_date"]
)

signup_data["signup_month"] = (
    signup_data["signup_date"].dt.to_period("M").astype(str)
)

signup_table = pd.crosstab(
    signup_data["signup_month"],
    signup_data["experiment_group"]
)

chi2, p_value, dof, expected = chi2_contingency(
    signup_table
)

print("\nSignup month distribution:")
print(signup_table)

print("Chi-square p-value:", p_value)

print("\n========== BALANCE CHECK COMPLETE ==========")
