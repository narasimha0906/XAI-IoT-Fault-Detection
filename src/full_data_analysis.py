
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import time

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR / "dataset" / "raw" / "8class_data.csv"
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Check dataset
if not DATASET_PATH.exists():
    print("Dataset file not found!")
    raise SystemExit(1)

# Configuration
CHUNK_SIZE = 10000

total_rows = 0
total_chunks = 0

class_counts = Counter()
missing_counts = Counter()
infinite_counts = Counter()

start_time = time.time()

print("=" * 60)
print("FULL DATASET ANALYSIS")
print("=" * 60)

# Read dataset chunk by chunk
for chunk in pd.read_csv(
    DATASET_PATH,
    chunksize=CHUNK_SIZE
):

    total_chunks += 1
    total_rows += len(chunk)

    # Count class labels
    class_counts.update(
        chunk["label"].value_counts().to_dict()
    )

    # Count missing values
    missing_counts.update(
        chunk.isnull().sum().to_dict()
    )

    # Count infinite values
    numeric_data = chunk.select_dtypes(
        include=[np.number]
    )

    infinite_counts.update(
        np.isinf(numeric_data).sum().to_dict()
    )

    # Display progress
    if total_chunks % 10 == 0:
        print(
            f"Processed {total_rows:,} records..."
        )

# Final results
print("\n" + "=" * 60)
print("FINAL DATASET SUMMARY")
print("=" * 60)

print("\nTotal records:", total_rows)
print("Total chunks:", total_chunks)
print("Number of classes:", len(class_counts))

print("\nCLASS DISTRIBUTION")

for label, count in sorted(class_counts.items()):

    percentage = (count / total_rows) * 100

    print(
        f"Class {label}: {count:,} "
        f"records ({percentage:.2f}%)"
    )

print("\nMISSING VALUES")

print("Total missing values:",
      sum(missing_counts.values()))

for column, count in missing_counts.items():
    if count > 0:
        print(column, ":", count)

print("\nINFINITE VALUES")

print("Total infinite values:",
      sum(infinite_counts.values()))

for column, count in infinite_counts.items():
    if count > 0:
        print(column, ":", count)

# Save class distribution
distribution = pd.DataFrame(
    sorted(class_counts.items()),
    columns=["Class", "Count"]
)

distribution["Percentage"] = (
    distribution["Count"] / total_rows * 100
)

distribution.to_csv(
    RESULTS_DIR / "class_distribution.csv",
    index=False
)

# Execution time
elapsed_time = time.time() - start_time

print("\nExecution time:",
      round(elapsed_time, 2), "seconds")

print("\nClass distribution saved successfully!")

print("\nFull dataset analysis completed!")
