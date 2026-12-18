
from class_mapping import get_class_name
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)

from sklearn.preprocessing import label_binarize

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# ==========================================
# LOAD BEST MODEL
# ==========================================

model = joblib.load(
    MODELS_DIR / "best_model.pkl"
)

with open(
    MODELS_DIR / "model_metadata.json"
) as file:
    metadata = json.load(file)

model_name = metadata["best_model"]
features = metadata["features"]

classes = np.asarray(model.classes_)

class_names = [
    get_class_name(label)
    for label in classes
]

print("\nSelected model:", model_name)

# ==========================================
# LOAD TEST DATASET
# ==========================================

test_df = pd.read_csv(
    PROCESSED_DIR / "test_selected.csv"
)

X_test = test_df[features].astype("float32")

y_test = test_df["label"].astype("int32")

print("Testing records:", len(X_test))
print("Input features:", X_test.shape[1])

# ==========================================
# MAKE PREDICTIONS
# ==========================================

start_time = time.perf_counter()

y_pred = model.predict(X_test)

prediction_time = (
    time.perf_counter() - start_time
)

y_prob = model.predict_proba(X_test)

latency = (
    prediction_time / len(X_test)
) * 1000

# ==========================================
# PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

roc_auc = roc_auc_score(
    y_test,
    y_prob,
    labels=classes,
    multi_class="ovr",
    average="macro"
)

print("\nTEST PERFORMANCE")

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall: {recall:.4f}")
print(f"Macro F1-score: {macro_f1:.4f}")
print(f"Weighted F1-score: {weighted_f1:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")
print(f"Macro ROC-AUC: {roc_auc:.4f}")

print(
    f"Total Prediction Time: "
    f"{prediction_time:.4f} seconds"
)

print(
    f"Average Batch Prediction Time per Record: "
    f"{latency:.4f} ms"
)

# Save test metrics

metrics = {
    "Model": model_name,
    "Test Records": len(X_test),
    "Accuracy": accuracy,
    "Macro Precision": precision,
    "Macro Recall": recall,
    "Macro F1": macro_f1,
    "Weighted F1": weighted_f1,
    "Balanced Accuracy": balanced_acc,
    "Macro ROC-AUC": roc_auc,
    "Prediction Time (s)": prediction_time,
    "Batch Time per Record (ms)": latency
}

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "test_metrics.csv",
    index=False
)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        labels=classes,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)

report = classification_report(
    y_test,
    y_pred,
    labels=classes,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    RESULTS_DIR / "classification_report.csv"
)

# ==========================================
# GRAPH 1: CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(f"{model_name} - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nConfusion matrix saved!")

# ==========================================
# GRAPH 2: NORMALIZED CONFUSION MATRIX
# ==========================================

cm_normalized = confusion_matrix(
    y_test,
    y_pred,
    labels=classes,
    normalize="true"
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2%",
    cmap="Greens",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title(
    f"{model_name} - Normalized Confusion Matrix"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "normalized_confusion_matrix.png",
    dpi=300
)

plt.close()

print("Normalized confusion matrix saved!")

# ==========================================
# GRAPH 3: CLASS-WISE PERFORMANCE
# ==========================================

class_report = report_df.loc[
    class_names,
    ["precision", "recall", "f1-score"]
]

class_report.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

plt.title("Class-wise Model Performance")
plt.xlabel("Class")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "classwise_performance.png",
    dpi=300
)

plt.close()

print("Class-wise performance graph saved!")

# ==========================================
# GRAPH 4: MULTICLASS ROC CURVES
# ==========================================

y_test_binary = label_binarize(
    y_test,
    classes=classes
)

plt.figure(figsize=(10, 8))

for i, label in enumerate(classes):

    fpr, tpr, _ = roc_curve(
        y_test_binary[:, i],
        y_prob[:, i]
    )

    class_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{get_class_name(label)} (AUC={class_auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Random Classifier"
)

plt.title(f"{model_name} - Multiclass ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "roc_curves.png",
    dpi=300
)

plt.close()

print("ROC curves saved!")

# ==========================================
# GRAPH 5: MODEL COMPARISON
# ==========================================

comparison = pd.read_csv(
    RESULTS_DIR / "model_comparison.csv"
)

comparison.set_index("Model")[
    [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1"
    ]
].plot(
    kind="bar",
    figsize=(12, 7),
    width=0.8
)

plt.title("Validation Performance Comparison")
plt.xlabel("Machine Learning Model")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "model_comparison.png",
    dpi=300
)

plt.close()

print("Model comparison graph saved!")

# ==========================================
# GRAPH 6: TRAINING TIME COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

ax = sns.barplot(
    data=comparison,
    x="Model",
    y="Training Time (s)",
    color="steelblue"
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f")

plt.title("Model Training Time Comparison")
plt.ylabel("Training Time (seconds)")
plt.xlabel("Model")

plt.ylim(
    0,
    comparison["Training Time (s)"].max() * 1.2
)

plt.tight_layout()

plt.savefig(
    GRAPHS_DIR / "training_time_comparison.png",
    dpi=300
)

plt.close()

print("Training time comparison graph saved!")

# ==========================================
# SAVE PREDICTION RESULTS
# ==========================================

predictions = pd.DataFrame({
    "Actual_Label": y_test.to_numpy(),
    "Predicted_Label": y_pred,
    "Prediction_Score": np.max(y_prob, axis=1),
    "Correct_Prediction": (
        y_test.to_numpy() == y_pred
    )
})

predictions.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

print("\nTest predictions saved!")
print("All evaluation results saved!")
print("\nMODEL EVALUATION COMPLETED!")
