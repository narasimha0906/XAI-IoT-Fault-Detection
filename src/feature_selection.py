
from pathlib import Path
import pandas as pd
import numpy as np
import json
import time
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
RANDOM_STATE = 42
TOP_FEATURES = 25

start_time = time.time()

print("=" * 60)
print("FEATURE SELECTION")
print("=" * 60)

# Load training dataset
train_df = pd.read_csv(
    PROCESSED_DIR / "train_data.csv"
)

# Separate input features and target
X_train = train_df.drop(
    columns=["label"]
).astype("float32")

y_train = train_df["label"].astype("int8")

print("\nTraining records:", len(X_train))
print("Original features:", X_train.shape[1])

# ---------------------------------------
# Step 1: Remove constant features
# ---------------------------------------

constant_features = [
    column for column in X_train.columns
    if X_train[column].nunique() <= 1
]

print("\nConstant features:")
print(constant_features)

X_train = X_train.drop(
    columns=constant_features
)

print(
    "Features after constant removal:",
    X_train.shape[1]
)

# ---------------------------------------
# Step 2: Train lightweight Random Forest
# ---------------------------------------

print("\nCalculating feature importance...")

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=1
)

model.fit(X_train, y_train)

# ---------------------------------------
# Step 3: Rank features
# ---------------------------------------

importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

print("\nFEATURE IMPORTANCE RANKING")
print(importance_df.to_string(index=False))

# Select top features
selected_features = (
    importance_df["Feature"]
    .head(TOP_FEATURES)
    .tolist()
)

print("\nSELECTED FEATURES")

for i, feature in enumerate(
    selected_features, start=1
):
    print(f"{i}. {feature}")

print(
    "\nTotal selected features:",
    len(selected_features)
)

# ---------------------------------------
# Step 4: Save feature information
# ---------------------------------------

importance_df.to_csv(
    RESULTS_DIR / "feature_importance.csv",
    index=False
)

with open(
    RESULTS_DIR / "selected_features.json",
    "w"
) as file:
    json.dump(
        selected_features,
        file,
        indent=4
    )

# ---------------------------------------
# Step 5: Apply feature selection
# ---------------------------------------

files = {
    "train_data.csv": "train_selected.csv",
    "validation_data.csv": "validation_selected.csv",
    "test_data.csv": "test_selected.csv"
}

for input_file, output_file in files.items():

    df = pd.read_csv(
        PROCESSED_DIR / input_file,
        usecols=selected_features + ["label"]
    )

    selected_df = df[
        selected_features + ["label"]
    ]

    selected_df.to_csv(
        PROCESSED_DIR / output_file,
        index=False
    )

    print(
        f"\n{output_file}:",
        selected_df.shape
    )

# ---------------------------------------
# Step 6: Feature importance graph
# ---------------------------------------

plot_df = importance_df.head(
    TOP_FEATURES
).sort_values("Importance")

plt.figure(figsize=(12, 9))

plt.barh(
    plot_df["Feature"],
    plot_df["Importance"],
    color="steelblue"
)

plt.title(
    "Random Forest - Top Feature Importance"
)

plt.xlabel("Feature Importance")
plt.ylabel("Network Traffic Features")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

# Execution time
elapsed_time = time.time() - start_time

print(
    "\nExecution time:",
    round(elapsed_time, 2),
    "seconds"
)

print("\nFeature importance graph saved!")
print("Selected feature datasets saved!")
print("\nFeature selection completed successfully!")
