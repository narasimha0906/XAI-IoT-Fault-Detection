
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

DATASET_PATH = PROCESSED_DIR / "sampled_data.csv"

RANDOM_STATE = 42

print("=" * 60)
print("TRAINING, VALIDATION AND TESTING SPLIT")
print("=" * 60)

# Load processed dataset
df = pd.read_csv(DATASET_PATH)

# Optimize memory usage
for column in df.columns:
    if column != "label":
        df[column] = df[column].astype("float32")

df["label"] = df["label"].astype("int8")

print("\nTotal records:", len(df))

# Split into 70% training and 30% temporary
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df["label"]
)

# Split temporary data into validation and testing
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_df["label"]
)

print("\nDATASET SHAPES")

print("Training dataset:", train_df.shape)
print("Validation dataset:", val_df.shape)
print("Testing dataset:", test_df.shape)

# Compare class distributions
distribution = pd.DataFrame({
    "Original": df["label"].value_counts(),
    "Training": train_df["label"].value_counts(),
    "Validation": val_df["label"].value_counts(),
    "Testing": test_df["label"].value_counts()
}).sort_index()

print("\nCLASS DISTRIBUTION")
print(distribution)

# Verify that records do not overlap
assert set(train_df.index).isdisjoint(val_df.index)
assert set(train_df.index).isdisjoint(test_df.index)
assert set(val_df.index).isdisjoint(test_df.index)

print("\nNo overlapping row indices found.")

# Save datasets
train_df.to_csv(
    PROCESSED_DIR / "train_data.csv",
    index=False
)

val_df.to_csv(
    PROCESSED_DIR / "validation_data.csv",
    index=False
)

test_df.to_csv(
    PROCESSED_DIR / "test_data.csv",
    index=False
)

distribution.to_csv(
    BASE_DIR / "results" / "split_distribution.csv"
)

print("\nAll datasets saved successfully!")

print("\nDataset splitting completed!")
