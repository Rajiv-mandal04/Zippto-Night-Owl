import pandas as pd

orders_path = "data/cleaned/orders_with_economics.csv"
assignment_path = "data/raw/experiment_assignment.csv"

orders = pd.read_csv(orders_path)
assignments = pd.read_csv(assignment_path)

print("\n========== ORDERS DATA ==========")
print("Shape:", orders.shape)
print("\nColumns:")
print(orders.columns.tolist())
print("\nSample:")
print(orders.head(3).to_string())

print("\n========== EXPERIMENT ASSIGNMENTS ==========")
print("Shape:", assignments.shape)
print("\nColumns:")
print(assignments.columns.tolist())
print("\nSample:")
print(assignments.head(3).to_string())

print("\n========== DATA TYPES ==========")
print(orders.dtypes)

print("\n========== EXPERIMENT GROUPS ==========")
print(assignments["experiment_group"].value_counts())