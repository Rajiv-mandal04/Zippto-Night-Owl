
import pandas as pd
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Raw dataset directory
DATA_DIR = BASE_DIR / "data" / "raw"

files = [
    "orders.csv",
    "customers.csv",
    "stores.csv",
    "riders.csv",
    "experiment_assignment.csv",
    "cost_rider_by_hour.csv"
]

for file in files:

    file_path = DATA_DIR / file

    print("\n" + "=" * 60)
    print("FILE:", file)
    print("=" * 60)

    if not file_path.exists():
        print("File not found:", file_path)
        continue

    df = pd.read_csv(file_path)

    print("\nShape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 Rows:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isnull().sum())

# Inspect JSON cost sheet
json_path = DATA_DIR / "cost_sheet.json"

if json_path.exists():
    print("\n" + "=" * 60)
    print("COST SHEET")
    print("=" * 60)

    import json

    with open(json_path, "r") as file:
        cost_data = json.load(file)

    print(json.dumps(cost_data, indent=4))
