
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

from lime.lime_tabular import LimeTabularExplainer

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LIME_DIR = RESULTS_DIR / "lime"

LIME_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
NUM_FEATURES = 10
NUM_SAMPLES = 5000

start_time = time.time()

print("=" * 60)
print("LIME EXPLAINABLE AI")
print("=" * 60)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = joblib.load(
    MODELS_DIR / "best_model.pkl"
)

with open(
    MODELS_DIR / "model_metadata.json"
) as file:

    metadata = json.load(file)

features = metadata["features"]

classes = np.asarray(model.classes_)

class_names = [
    get_class_name(label) for label in classes
]

print("\nModel:", metadata["best_model"])
print("Number of features:", len(features))
print("Number of classes:", len(classes))

# ==========================================
# LOAD DATASETS
# ==========================================

train_df = pd.read_csv(
    PROCESSED_DIR / "train_selected.csv"
)

test_df = pd.read_csv(
    PROCESSED_DIR / "test_selected.csv"
)

X_train = train_df[features].astype("float32")

X_test = test_df[features].astype("float32")

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# ==========================================
# SELECT SAME RECORD USED IN SHAP
# ==========================================

sample_index = X_test.sample(
    n=min(200, len(X_test)),
    random_state=RANDOM_STATE
).index[0]

sample = X_test.loc[[sample_index]]

actual_class = test_df.loc[
    sample_index, "label"
]

predicted_class = model.predict(sample)[0]

probabilities = model.predict_proba(sample)[0]

class_index = int(
    np.where(classes == predicted_class)[0][0]
)

prediction_score = probabilities[class_index]

print("\nINDIVIDUAL PREDICTION")

print("Test row index:", sample_index)
print("Actual class:", get_class_name(actual_class))
print("Predicted class:", get_class_name(predicted_class))

print(
    f"Prediction score: "
    f"{prediction_score * 100:.2f}%"
)

print(
    "Correct prediction:",
    actual_class == predicted_class
)

# ==========================================
# CREATE LIME EXPLAINER
# ==========================================

print("\nCreating LIME explainer...")

explainer = LimeTabularExplainer(

    training_data=X_train.to_numpy(),

    feature_names=features,

    class_names=class_names,

    mode="classification",

    discretize_continuous=True,

    random_state=RANDOM_STATE
)

# Convert generated samples into DataFrame
# to preserve model feature names

def predict_function(data):

    input_df = pd.DataFrame(
        data,
        columns=features
    ).astype("float32")

    return model.predict_proba(input_df)

# ==========================================
# GENERATE LIME EXPLANATION
# ==========================================

print("\nGenerating LIME explanation...")
print("Please wait...")

explanation = explainer.explain_instance(

    data_row=sample.iloc[0].to_numpy(),

    predict_fn=predict_function,

    labels=(class_index,),

    num_features=NUM_FEATURES,

    num_samples=NUM_SAMPLES
)

# ==========================================
# EXTRACT EXPLANATION
# ==========================================

explanation_list = explanation.as_list(
    label=class_index
)

explanation_df = pd.DataFrame(
    explanation_list,
    columns=["Feature_Rule", "LIME_Weight"]
)

explanation_df["Contribution"] = np.where(

    explanation_df["LIME_Weight"] > 0,

    "Supports prediction",

    "Opposes prediction"
)

print("\nLIME FEATURE CONTRIBUTIONS")

print(
    explanation_df.to_string(index=False)
)

explanation_df.to_csv(
    LIME_DIR / "lime_explanation.csv",
    index=False
)

# ==========================================
# GRAPH 1: LIME EXPLANATION
# ==========================================

fig = explanation.as_pyplot_figure(
    label=class_index
)

fig.set_size_inches(12, 7)

plt.title(
    f"LIME Explanation - {get_class_name(predicted_class)}"
)

plt.tight_layout()

plt.savefig(
    LIME_DIR / "lime_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nLIME explanation graph saved!")

# ==========================================
# GRAPH 2: CLASS PROBABILITIES
# ==========================================

plt.figure(figsize=(10, 6))

colors = [
    "seagreen" if i == class_index
    else "steelblue"
    for i in range(len(classes))
]

bars = plt.bar(
    class_names,
    probabilities * 100,
    color=colors
)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.title("Individual Prediction Scores")
plt.xlabel("Network Traffic Class")
plt.ylabel("Prediction Score (%)")
plt.ylim(0, 110)

plt.tight_layout()

plt.savefig(
    LIME_DIR / "prediction_probabilities.png",
    dpi=300
)

plt.close()

print("Prediction probability graph saved!")

# ==========================================
# SAVE INTERACTIVE HTML EXPLANATION
# ==========================================

explanation.save_to_file(
    str(LIME_DIR / "lime_explanation.html"),
    labels=[class_index]
)

print("LIME HTML explanation saved!")

# ==========================================
# LOCAL EXPLANATION FIDELITY
# ==========================================

local_prediction = float(
    np.asarray(
        explanation.local_pred
    ).ravel()[0]
)

local_fidelity = float(explanation.score)

print("\nLIME LOCAL EXPLANATION QUALITY")

print(
    f"Original model output: "
    f"{prediction_score:.6f}"
)

print(
    f"Local surrogate output: "
    f"{local_prediction:.6f}"
)

print(
    f"Local fidelity (R-squared): "
    f"{local_fidelity:.6f}"
)

print(
    f"Absolute prediction difference: "
    f"{abs(prediction_score - local_prediction):.6f}"
)

# ==========================================
# SAVE SUMMARY
# ==========================================

summary = {

    "model": metadata["best_model"],

    "test_row_index": int(sample_index),

    "actual_class": int(actual_class),

    "actual_class_name": get_class_name(actual_class),

    "predicted_class": int(predicted_class),

    "predicted_class_name": get_class_name(predicted_class),

    "prediction_score": float(prediction_score),

    "correct_prediction": bool(
        actual_class == predicted_class
    ),

    "local_prediction": local_prediction,

    "local_fidelity": local_fidelity,

    "num_samples": NUM_SAMPLES,

    "num_features": NUM_FEATURES
}

with open(
    LIME_DIR / "lime_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

elapsed_time = time.time() - start_time

print(
    f"\nExecution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nAll LIME explanations saved!")
print("\nLIME IMPLEMENTATION COMPLETED!")
