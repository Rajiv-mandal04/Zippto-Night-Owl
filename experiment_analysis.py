
import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from pathlib import Path

# ==========================================
# 1. LOAD DATA
# ==========================================

orders_path = "data/cleaned/orders_with_economics.csv"
assignments_path = "data/raw/experiment_assignment.csv"

orders = pd.read_csv(orders_path)
assignments = pd.read_csv(assignments_path)

Path("reports").mkdir(exist_ok=True)

print("\n========== EXPERIMENT ANALYSIS ==========")

# ==========================================
# 2. CONVERT TIMESTAMPS
# ==========================================

orders["created_at"] = pd.to_datetime(
    orders["created_at"], utc=True
).dt.tz_convert("Asia/Kolkata")

assignments["assigned_at"] = pd.to_datetime(
    assignments["assigned_at"]
).dt.tz_localize("Asia/Kolkata")

# ==========================================
# 3. FILTER NIGHT ORDERS AFTER ASSIGNMENT
# ==========================================

launch_date = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")

night_orders = orders[
    (orders["period"] == "Night") &
    (orders["created_at"] >= launch_date)
].copy()

# Match orders with experiment groups
night_orders = night_orders.merge(
    assignments,
    on="customer_id",
    how="inner"
)

# Only consider orders after customer assignment
night_orders = night_orders[
    night_orders["created_at"] >= night_orders["assigned_at"]
].copy()

print("\nNight orders after assignment:", len(night_orders))

# ==========================================
# 4. CREATE CUSTOMER-LEVEL DATA
# ==========================================

customer_metrics = night_orders.groupby(
    ["customer_id", "experiment_group"]
).agg(
    night_orders=("order_id", "count"),
    total_gmv=("gmv", "sum"),
    total_net_gmv=("net_gmv_after_refund", "sum"),
    total_contribution_margin=("contribution_margin", "sum")
).reset_index()

# Include customers with zero night orders
experiment_data = assignments.merge(
    customer_metrics,
    on=["customer_id", "experiment_group"],
    how="left"
)

# Fill zero-order customers with zero values
metric_columns = [
    "night_orders",
    "total_gmv",
    "total_net_gmv",
    "total_contribution_margin"
]

experiment_data[metric_columns] = (
    experiment_data[metric_columns].fillna(0)
)

experiment_data["converted"] = (
    experiment_data["night_orders"] > 0
).astype(int)

experiment_data["avg_order_value"] = np.where(
    experiment_data["night_orders"] > 0,
    experiment_data["total_gmv"] / experiment_data["night_orders"],
    np.nan
)

experiment_data.to_csv(
    "reports/experiment_customer_level.csv",
    index=False
)

# ==========================================
# 5. GROUP PERFORMANCE
# ==========================================

summary = experiment_data.groupby(
    "experiment_group"
).agg(
    assigned_users=("customer_id", "nunique"),
    converted_users=("converted", "sum"),
    total_night_orders=("night_orders", "sum"),
    total_gmv=("total_gmv", "sum"),
    total_net_gmv=("total_net_gmv", "sum"),
    total_contribution_margin=(
        "total_contribution_margin", "sum"
    )
)

summary["conversion_rate"] = (
    summary["converted_users"] /
    summary["assigned_users"] * 100
)

summary["orders_per_user"] = (
    summary["total_night_orders"] /
    summary["assigned_users"]
)

summary["gmv_per_user"] = (
    summary["total_gmv"] /
    summary["assigned_users"]
)

summary["margin_per_user"] = (
    summary["total_contribution_margin"] /
    summary["assigned_users"]
)

summary["margin_per_order"] = (
    summary["total_contribution_margin"] /
    summary["total_night_orders"]
)

# AOV based on actual night orders
summary["aov"] = (
    summary["total_gmv"] /
    summary["total_night_orders"]
)

print("\n========== GROUP PERFORMANCE ==========")
print(summary.round(3).to_string())

summary.to_csv("reports/experiment_group_summary.csv")

# ==========================================
# 6. CONVERSION RATE SIGNIFICANCE TEST
# ==========================================

control = experiment_data[
    experiment_data["experiment_group"] == "control"
]

treatment = experiment_data[
    experiment_data["experiment_group"] == "free_delivery"
]

control_converted = control["converted"].sum()
treatment_converted = treatment["converted"].sum()

control_users = len(control)
treatment_users = len(treatment)

counts = np.array([
    treatment_converted,
    control_converted
])

sample_sizes = np.array([
    treatment_users,
    control_users
])

z_stat, conversion_p_value = proportions_ztest(
    counts, sample_sizes
)

p_treatment = treatment_converted / treatment_users
p_control = control_converted / control_users

conversion_difference = p_treatment - p_control

conversion_se = np.sqrt(
    p_treatment * (1 - p_treatment) / treatment_users
    +
    p_control * (1 - p_control) / control_users
)

conversion_ci_low = (
    conversion_difference - 1.96 * conversion_se
)

conversion_ci_high = (
    conversion_difference + 1.96 * conversion_se
)

# ==========================================
# 7. WELCH T-TEST + CONFIDENCE INTERVAL
# ==========================================

def compare_means(treatment_values, control_values):

    treatment_values = np.asarray(treatment_values, dtype=float)
    control_values = np.asarray(control_values, dtype=float)

    difference = (
        np.mean(treatment_values) -
        np.mean(control_values)
    )

    treatment_var = np.var(treatment_values, ddof=1)
    control_var = np.var(control_values, ddof=1)

    treatment_n = len(treatment_values)
    control_n = len(control_values)

    se = np.sqrt(
        treatment_var / treatment_n +
        control_var / control_n
    )

    numerator = (
        treatment_var / treatment_n +
        control_var / control_n
    ) ** 2

    denominator = (
        (treatment_var / treatment_n) ** 2 /
        (treatment_n - 1)
        +
        (control_var / control_n) ** 2 /
        (control_n - 1)
    )

    degrees_freedom = numerator / denominator

    critical_value = stats.t.ppf(
        0.975, degrees_freedom
    )

    ci_low = difference - critical_value * se
    ci_high = difference + critical_value * se

    test = stats.ttest_ind(
        treatment_values,
        control_values,
        equal_var=False
    )

    return {
        "treatment_mean": np.mean(treatment_values),
        "control_mean": np.mean(control_values),
        "difference": difference,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": test.pvalue
    }


# ==========================================
# 8. TEST FREQUENCY, GMV AND MARGIN
# ==========================================

tests = {}

tests["Orders per user"] = compare_means(
    treatment["night_orders"],
    control["night_orders"]
)

tests["GMV per user"] = compare_means(
    treatment["total_gmv"],
    control["total_gmv"]
)

tests["Contribution margin per user"] = compare_means(
    treatment["total_contribution_margin"],
    control["total_contribution_margin"]
)

# AOV is compared at order level, not customer level
treatment_orders = night_orders[
    night_orders["experiment_group"] == "free_delivery"
]

control_orders = night_orders[
    night_orders["experiment_group"] == "control"
]

tests["AOV per order"] = compare_means(
    treatment_orders["gmv"],
    control_orders["gmv"]
)

# Contribution margin per order
tests["Margin per order"] = compare_means(
    treatment_orders["contribution_margin"],
    control_orders["contribution_margin"]
)

# ==========================================
# 9. PRINT STATISTICAL RESULTS
# ==========================================

print("\n========== STATISTICAL SIGNIFICANCE ==========")

print("\nConversion Rate:")
print("Control:", round(p_control * 100, 2), "%")
print("Free Delivery:", round(p_treatment * 100, 2), "%")
print("Difference:", round(conversion_difference * 100, 2), "percentage points")
print("95% CI:", round(conversion_ci_low * 100, 2),
      "to", round(conversion_ci_high * 100, 2))
print("P-value:", conversion_p_value)

for metric, result in tests.items():

    print(f"\n{metric}")

    print("Control mean:", round(result["control_mean"], 2))
    print("Treatment mean:", round(result["treatment_mean"], 2))

    print("Difference:", round(result["difference"], 2))

    print(
        "95% CI:",
        round(result["ci_low"], 2),
        "to",
        round(result["ci_high"], 2)
    )

    print("P-value:", round(result["p_value"], 6))

# ==========================================
# 10. WEEKLY NOVELTY ANALYSIS
# ==========================================

night_orders["week"] = (
    night_orders["created_at"]
    .dt.to_period("W-SUN")
    .apply(lambda x: x.start_time)
)

weekly_orders = night_orders.groupby(
    ["week", "experiment_group"]
).agg(
    total_orders=("order_id", "count"),
    converted_users=("customer_id", "nunique")
).reset_index()

weekly = weekly_orders.pivot(
    index="week",
    columns="experiment_group",
    values=["total_orders", "converted_users"]
).fillna(0)

# Use the full assigned group sizes as denominator
weekly["control_orders_per_user"] = (
    weekly[("total_orders", "control")] / control_users
)

weekly["free_delivery_orders_per_user"] = (
    weekly[("total_orders", "free_delivery")] / treatment_users
)

weekly["orders_per_user_lift_pct"] = (
    (
        weekly["free_delivery_orders_per_user"] /
        weekly["control_orders_per_user"]
    ) - 1
) * 100

weekly["control_weekly_conversion_pct"] = (
    weekly[("converted_users", "control")] /
    control_users * 100
)

weekly["free_delivery_weekly_conversion_pct"] = (
    weekly[("converted_users", "free_delivery")] /
    treatment_users * 100
)

weekly.to_csv("reports/experiment_weekly_trend.csv")

print("\n========== WEEKLY EXPERIMENT TREND ==========")
print(
    weekly[
        [
            "control_orders_per_user",
            "free_delivery_orders_per_user",
            "orders_per_user_lift_pct",
            "control_weekly_conversion_pct",
            "free_delivery_weekly_conversion_pct"
        ]
    ].round(3).to_string()
)

# ==========================================
# 11. SAVE STATISTICAL RESULTS
# ==========================================

statistical_results = []

statistical_results.append({
    "metric": "Conversion rate",
    "control_mean": p_control,
    "treatment_mean": p_treatment,
    "difference": conversion_difference,
    "ci_low": conversion_ci_low,
    "ci_high": conversion_ci_high,
    "p_value": conversion_p_value
})

for metric, result in tests.items():

    statistical_results.append({
        "metric": metric,
        **result
    })

statistical_results = pd.DataFrame(statistical_results)

statistical_results.to_csv(
    "reports/experiment_statistical_results.csv",
    index=False
)

print("\n========== ANALYSIS COMPLETE ==========")

print("\nFiles saved:")
print("1. reports/experiment_customer_level.csv")
print("2. reports/experiment_group_summary.csv")
print("3. reports/experiment_statistical_results.csv")
print("4. reports/experiment_weekly_trend.csv")
