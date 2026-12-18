
from class_mapping import get_class_name
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

# Load class distribution
df = pd.read_csv(
    RESULTS_DIR / "class_distribution.csv"
)

df["Class"] = df["Class"].apply(get_class_name)

sns.set_theme(style="whitegrid")

print("Generating dataset visualizations...")

# -----------------------------------------
# Graph 1: Class distribution
# -----------------------------------------

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    data=df,
    x="Class",
    y="Count",
    color="steelblue"
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.0f", fontsize=9)

plt.title("IoT Network Dataset - Class Distribution")
plt.xlabel("Class Label")
plt.ylabel("Number of Records")
plt.ylim(0, df["Count"].max() * 1.15)

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "class_distribution.png",
    dpi=300
)

plt.close()

print("Graph 1 saved successfully")

# -----------------------------------------
# Graph 2: Log-scale distribution
# -----------------------------------------

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    data=df,
    x="Class",
    y="Count",
    color="teal"
)

plt.yscale("log")

plt.title("Class Distribution - Logarithmic Scale")
plt.xlabel("Class Label")
plt.ylabel("Number of Records (Log Scale)")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "log_class_distribution.png",
    dpi=300
)

plt.close()

print("Graph 2 saved successfully")

# -----------------------------------------
# Graph 3: Percentage distribution
# -----------------------------------------

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    data=df,
    x="Percentage",
    y="Class",
    color="mediumpurple"
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f%%",
        padding=4
    )

plt.title("Class Percentage Distribution")
plt.xlabel("Percentage of Records")
plt.ylabel("Class Label")
plt.xlim(0, 100)

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "percentage_distribution.png",
    dpi=300
)

plt.close()

print("Graph 3 saved successfully")

# -----------------------------------------
# Graph 4: Majority vs other classes
# -----------------------------------------

majority_index = df["Count"].idxmax()

majority_class = df.loc[majority_index, "Class"]
majority_count = df.loc[majority_index, "Count"]

other_count = df["Count"].sum() - majority_count

plt.figure(figsize=(8, 8))

plt.pie(
    [majority_count, other_count],
    labels=[
        f"Majority Class ({majority_class})",
        "All Other Classes"
    ],
    autopct="%1.2f%%",
    startangle=90,
    colors=["steelblue", "lightgray"],
    wedgeprops={"width": 0.4}
)

plt.title("Majority Class vs Other Classes")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "class_imbalance.png",
    dpi=300
)

plt.close()

print("Graph 4 saved successfully")

print("\nAll visualizations generated successfully!")
print("Graphs saved in:", GRAPHS_DIR)
