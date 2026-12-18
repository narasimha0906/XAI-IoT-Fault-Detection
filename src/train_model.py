
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import time
import gc
import json

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.utils.class_weight import (
    compute_class_weight,
    compute_sample_weight
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

print("=" * 60)
print("MACHINE LEARNING MODEL TRAINING")
print("=" * 60)

# ==========================================
# LOAD DATASETS
# ==========================================

train_df = pd.read_csv(
    PROCESSED_DIR / "train_selected.csv"
)

val_df = pd.read_csv(
    PROCESSED_DIR / "validation_selected.csv"
)

X_train = train_df.drop(
    columns=["label"]
).astype("float32")

y_train = train_df["label"].astype("int32")

X_val = val_df.drop(
    columns=["label"]
).astype("float32")

y_val = val_df["label"].astype("int32")

del train_df, val_df
gc.collect()

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# ==========================================
# CLASS IMBALANCE HANDLING
# ==========================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(label): float(weight)
    for label, weight in zip(classes, weights)
}

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

print("\nCLASS WEIGHTS")

for label, weight in class_weights.items():
    print(f"Class {label}: {weight:.4f}")

# ==========================================
# MODEL CONFIGURATIONS
# ==========================================

models = {

    "Decision Tree": DecisionTreeClassifier(
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=len(classes),
        eval_metric="mlogloss",
        tree_method="hist",
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=1
    )
}

results = []

best_score = -1
best_model_name = None

# ==========================================
# TRAIN AND VALIDATE EACH MODEL
# ==========================================

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    start_time = time.time()

    if model_name == "XGBoost":

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights
        )

    else:

        model.fit(X_train, y_train)

    training_time = time.time() - start_time

    # Validation predictions
    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_val,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_val,
        y_pred,
        average="weighted",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_val,
        y_pred
    )

    # Save model
    filename = (
        model_name.lower().replace(" ", "_")
        + ".pkl"
    )

    model_path = MODELS_DIR / filename

    joblib.dump(model, model_path)

    model_size = (
        model_path.stat().st_size / 1024**2
    )

    # Store evaluation results
    results.append({

        "Model": model_name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Balanced Accuracy": balanced_acc,
        "Training Time (s)": training_time,
        "Model Size (MB)": model_size

    })

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"Training Time: {training_time:.2f} seconds")
    print(f"Model Size: {model_size:.2f} MB")

    print("Model saved:", filename)

    # Select best model using macro F1
    if macro_f1 > best_score:

        best_score = macro_f1
        best_model_name = model_name

        joblib.dump(
            model,
            MODELS_DIR / "best_model.pkl"
        )

    gc.collect()

# ==========================================
# MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    results_df.round(4).to_string(index=False)
)

print("\nBEST MODEL:", best_model_name)
print(f"Best Macro F1-score: {best_score:.4f}")

# Save model metadata
metadata = {
    "best_model": best_model_name,
    "validation_macro_f1": float(best_score),
    "features": X_train.columns.tolist(),
    "classes": classes.tolist(),
    "random_state": RANDOM_STATE
}

with open(
    MODELS_DIR / "model_metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)

print("\nAll models saved successfully!")
print("Model comparison results saved!")
print("\nMODEL TRAINING COMPLETED!")
