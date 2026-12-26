
import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATA
# ==========================================

orders = pd.read_csv(
    "data/cleaned/orders_with_economics.csv"
)

assignments = pd.read_csv(
    "data/raw/experiment_assignment.csv"
)

# ==========================================
# 2. FILTER NIGHT ORDERS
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
# 3. CUSTOMER-LEVEL AGGREGATION
# ==========================================

customer_data = night_orders.groupby(
    ["customer_id", "experiment_group"]
).agg(
    order_count=("order_id", "count"),
    total_gmv=("gmv", "sum"),
    total_margin=("contribution_margin", "sum")
).reset_index()

control = customer_data[
    customer_data["experiment_group"] == "control"
].copy()

treatment = customer_data[
    customer_data["experiment_group"] == "free_delivery"
].copy()

# ==========================================
# 4. CLUSTER BOOTSTRAP FUNCTION
# ==========================================

def cluster_bootstrap(
    treatment_data,
    control_data,
    metric,
    iterations=5000,
    seed=42
):

    rng = np.random.default_rng(seed)

    treatment_values = treatment_data[
        metric
    ].to_numpy(dtype=float)

    control_values = control_data[
        metric
    ].to_numpy(dtype=float)

    treatment_n = len(treatment_values)
    control_n = len(control_values)

    # Calculate observed metric difference
    observed_difference = (
        treatment_values.mean() -
        control_values.mean()
    )

    bootstrap_differences = []

    for _ in range(iterations):

        treatment_sample = rng.choice(
            treatment_values,
            size=treatment_n,
            replace=True
        )

        control_sample = rng.choice(
            control_values,
            size=control_n,
            replace=True
        )

        difference = (
            treatment_sample.mean() -
            control_sample.mean()
        )

        bootstrap_differences.append(difference)

    bootstrap_differences = np.array(
        bootstrap_differences
    )

    ci_low, ci_high = np.percentile(
        bootstrap_differences,
        [2.5, 97.5]
    )

    # Approximate two-sided bootstrap p-value
    centered = (
        bootstrap_differences -
        observed_difference
    )

    p_value = min(
        1.0,
        2 * min(
            np.mean(centered <= -abs(observed_difference)),
            np.mean(centered >= abs(observed_difference))
        )
    )

    return {
        "metric": metric,
        "control_mean": control_values.mean(),
        "treatment_mean": treatment_values.mean(),
        "difference": observed_difference,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bootstrap_p_value": p_value
    }


# ==========================================
# 5. AOV AND MARGIN PER ORDER
# ==========================================

# For ratios, bootstrap customer-level totals
# and order counts together.

def cluster_ratio_bootstrap(
    treatment_data,
    control_data,
    numerator,
    denominator,
    iterations=5000,
    seed=42
):

    rng = np.random.default_rng(seed)

    def calculate_ratio(data):
        return (
            data[numerator].sum() /
            data[denominator].sum()
        )

    observed_difference = (
        calculate_ratio(treatment_data) -
        calculate_ratio(control_data)
    )

    treatment_n = len(treatment_data)
    control_n = len(control_data)

    treatment_indices = np.arange(treatment_n)
    control_indices = np.arange(control_n)

    treatment_num = treatment_data[
        numerator
    ].to_numpy(dtype=float)

    treatment_den = treatment_data[
        denominator
    ].to_numpy(dtype=float)

    control_num = control_data[
        numerator
    ].to_numpy(dtype=float)

    control_den = control_data[
        denominator
    ].to_numpy(dtype=float)

    differences = []

    for _ in range(iterations):

        t_idx = rng.choice(
            treatment_indices,
            treatment_n,
            replace=True
        )

        c_idx = rng.choice(
            control_indices,
            control_n,
            replace=True
        )

        treatment_ratio = (
            treatment_num[t_idx].sum() /
            treatment_den[t_idx].sum()
        )

        control_ratio = (
            control_num[c_idx].sum() /
            control_den[c_idx].sum()
        )

        differences.append(
            treatment_ratio - control_ratio
        )

    differences = np.array(differences)

    ci_low, ci_high = np.percentile(
        differences,
        [2.5, 97.5]
    )

    centered = differences - observed_difference

    p_value = min(
        1.0,
        2 * min(
            np.mean(centered <= -abs(observed_difference)),
            np.mean(centered >= abs(observed_difference))
        )
    )

    return {
        "control_mean": calculate_ratio(control_data),
        "treatment_mean": calculate_ratio(treatment_data),
        "difference": observed_difference,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bootstrap_p_value": p_value
    }


# ==========================================
# 6. RUN BOOTSTRAP TESTS
# ==========================================

print("\n========== CUSTOMER-LEVEL BOOTSTRAP ==========")

results = []

# AOV per order
aov_result = cluster_ratio_bootstrap(
    treatment,
    control,
    numerator="total_gmv",
    denominator="order_count"
)

results.append({
    "metric": "AOV per order",
    **aov_result
})

# Contribution margin per order
margin_result = cluster_ratio_bootstrap(
    treatment,
    control,
    numerator="total_margin",
    denominator="order_count"
)

results.append({
    "metric": "Contribution margin per order",
    **margin_result
})

# Contribution margin per customer with orders
margin_customer_result = cluster_bootstrap(
    treatment,
    control,
    metric="total_margin"
)

results.append({
    "metric": "Margin per ordering customer",
    **margin_customer_result
})

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print(
    results_df.round(4).to_string(index=False)
)

# Save report
results_df.to_csv(
    "reports/experiment_cluster_bootstrap.csv",
    index=False
)

print("\nSaved: reports/experiment_cluster_bootstrap.csv")
print("\nBOOTSTRAP ANALYSIS COMPLETE")
