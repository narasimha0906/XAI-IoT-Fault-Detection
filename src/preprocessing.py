
from pathlib import Path
import pandas as pd
import numpy as np

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR / "dataset" / "raw" / "8class_data.csv"
)

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
CHUNK_SIZE = 10000
MAX_PER_CLASS = 10000
RANDOM_STATE = 42

rng = np.random.default_rng(RANDOM_STATE)

# Original class distribution
class_counts = {
    0: 78222,
    1: 900,
    2: 2415365,
    3: 574352,
    4: 186924,
    5: 25232,
    6: 34771,
    7: 1747
}

# Calculate sampling probabilities
sampling_rates = {
    label: min(1.0, MAX_PER_CLASS / count)
    for label, count in class_counts.items()
}

sampled_chunks = []
total_rows = 0

print("=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

# Read column names
columns = pd.read_csv(
    DATASET_PATH, nrows=0
).columns

# Reduce memory usage
dtypes = {
    col: "float32"
    for col in columns
    if col != "label"
}

dtypes["label"] = "int8"

print("\nReading and sampling dataset...")

# Process data in chunks
for chunk in pd.read_csv(
    DATASET_PATH,
    chunksize=CHUNK_SIZE,
    dtype=dtypes
):

    total_rows += len(chunk)

    # Remove invalid values
    chunk = chunk.replace(
        [np.inf, -np.inf], np.nan
    )

    chunk = chunk.dropna()

    # Random sampling based on class
    probabilities = chunk["label"].map(
        sampling_rates
    ).to_numpy()

    random_values = rng.random(len(chunk))

    sampled = chunk[
        random_values < probabilities
    ]

    if not sampled.empty:
        sampled_chunks.append(sampled.copy())

    if total_rows % 500000 == 0:
        print(f"Processed {total_rows:,} records")

# Combine sampled records
df = pd.concat(
    sampled_chunks,
    ignore_index=True
)

del sampled_chunks

print("\nOriginal records:", total_rows)
print("Sampled records:", len(df))

# Remove exact duplicate records
before = len(df)

df = df.drop_duplicates()

print(
    "Duplicate records removed:",
    before - len(df)
)

# Remove records with identical features
# but conflicting class labels
feature_columns = [
    col for col in df.columns
    if col != "label"
]

conflicting = df.duplicated(
    subset=feature_columns,
    keep=False
)

print(
    "Conflicting records removed:",
    conflicting.sum()
)

df = df.loc[~conflicting].copy()

# Shuffle dataset
df = df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("\nFINAL DATASET SHAPE")
print(df.shape)

print("\nFINAL CLASS DISTRIBUTION")
print(df["label"].value_counts().sort_index())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nMemory usage:")
print(
    round(
        df.memory_usage(deep=True).sum()
        / 1024**2, 2
    ),
    "MB"
)

# Save processed dataset
output_path = (
    PROCESSED_DIR / "sampled_data.csv"
)

df.to_csv(output_path, index=False)

print("\nProcessed dataset saved at:")
print(output_path)

print("\nData preprocessing completed!")
