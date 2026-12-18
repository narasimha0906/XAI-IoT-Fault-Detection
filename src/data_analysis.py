
from pathlib import Path
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Dataset directory
DATASET_DIR = BASE_DIR / "dataset" / "raw"

# Find CSV files automatically
csv_files = list(DATASET_DIR.rglob("*.csv"))

if not csv_files:
    print("No CSV files found in dataset/raw/")
    raise SystemExit(1)

print("=" * 60)
print("IOT NETWORK DATASET ANALYSIS")
print("=" * 60)

print("\nNumber of CSV files:", len(csv_files))

for file in csv_files:
    print("File name:", file.name)
    print("File size:", round(file.stat().st_size / 1024**2, 2), "MB")

# Load only 10,000 rows initially
df = pd.read_csv(csv_files[0], nrows=10000)

print("\n1. Sample Dataset Shape:")
print(df.shape)

print("\n2. First 5 Rows:")
print(df.head())

print("\n3. Column Names:")
for i, column in enumerate(df.columns, start=1):
    print(i, column)

print("\n4. Data Types:")
print(df.dtypes)

print("\n5. Missing Values:")
print(df.isnull().sum())

print("\n6. Duplicate Rows in Sample:")
print(df.duplicated().sum())

print("\n7. Statistical Summary:")
print(df.describe())

print("\n8. Sample Memory Usage:")
print(round(df.memory_usage(deep=True).sum() / 1024**2, 2), "MB")

print("\nDataset inspection completed successfully!")
