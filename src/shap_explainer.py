
from class_mapping import get_class_name
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
import time
import shap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
SHAP_DIR = RESULTS_DIR / "shap"

SHAP_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLE_SIZE = 200

start_time = time.time()

print("=" * 60)
print("SHAP EXPLAINABLE AI")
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

print("\nModel:", metadata["best_model"])
print("Number of features:", len(features))
print("Number of classes:", len(classes))

# ==========================================
# LOAD TEST DATA
# ==========================================

test_df = pd.read_csv(
    PROCESSED_DIR / "test_selected.csv"
)

X_test = test_df[features].astype("float32")

# Select a small sample to reduce memory usage

X_sample = X_test.sample(
    n=min(SAMPLE_SIZE, len(X_test)),
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("\nSHAP sample shape:", X_sample.shape)

# ==========================================
# CREATE SHAP EXPLAINER
# ==========================================

print("\nCreating SHAP TreeExplainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")
print("Please wait...")

shap_values = explainer(X_sample)

values = np.asarray(shap_values.values)

print("\nSHAP values shape:", values.shape)

# ==========================================
# GLOBAL FEATURE IMPORTANCE
# ==========================================

# Average absolute SHAP values
# across samples and output classes

global_importance = np.abs(values).mean(
    axis=(0, 2)
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Mean_Absolute_SHAP": global_importance
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

print("\nGLOBAL SHAP FEATURE IMPORTANCE")

print(
    importance_df.to_string(index=False)
)

importance_df.to_csv(
    SHAP_DIR / "global_shap_importance.csv",
    index=False
)

# ==========================================
# GRAPH 1: GLOBAL SHAP IMPORTANCE
# ==========================================

plot_df = importance_df.head(20).sort_values(
    "Mean_Absolute_SHAP"
)

plt.figure(figsize=(11, 8))

plt.barh(
    plot_df["Feature"],
    plot_df["Mean_Absolute_SHAP"],
    color="steelblue"
)

plt.title("Global SHAP Feature Importance")
plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Network Traffic Features")

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "global_shap_importance.png",
    dpi=300
)

plt.close()

print("\nGlobal SHAP importance graph saved!")

# ==========================================
# CLASS-WISE SHAP IMPORTANCE
# ==========================================

class_importance = pd.DataFrame({
    "Feature": features
})

for i, label in enumerate(classes):

    class_importance[get_class_name(label)] = (
        np.abs(values[:, :, i]).mean(axis=0)
    )

class_importance.to_csv(
    SHAP_DIR / "classwise_shap_importance.csv",
    index=False
)

print("Class-wise SHAP importance saved!")

# ==========================================
# INDIVIDUAL PREDICTION
# ==========================================

sample_index = 0

sample = X_sample.iloc[[sample_index]]

predicted_class = model.predict(sample)[0]

probabilities = model.predict_proba(sample)[0]

class_index = np.where(
    classes == predicted_class
)[0][0]

prediction_score = probabilities[class_index]

print("\nINDIVIDUAL PREDICTION")

print("Predicted class:", get_class_name(predicted_class))

print(
    f"Prediction score: "
    f"{prediction_score * 100:.2f}%"
)

# ==========================================
# GRAPH 2: SHAP BEESWARM PLOT
# ==========================================

shap.plots.beeswarm(
    shap_values[:, :, class_index],
    max_display=15,
    show=False
)

plt.title(
    f"SHAP Beeswarm - {get_class_name(predicted_class)}"
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP beeswarm plot saved!")

# ==========================================
# GRAPH 3: SHAP WATERFALL PLOT
# ==========================================

shap.plots.waterfall(
    shap_values[sample_index, :, class_index],
    max_display=15,
    show=False
)

plt.title(
    f"SHAP Waterfall - {get_class_name(predicted_class)}"
)

plt.tight_layout()

plt.savefig(
    SHAP_DIR / "shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("SHAP waterfall plot saved!")

# ==========================================
# INDIVIDUAL FEATURE CONTRIBUTIONS
# ==========================================

local_values = values[
    sample_index, :, class_index
]

local_df = pd.DataFrame({
    "Feature": features,
    "Feature_Value": sample.iloc[0].to_numpy(),
    "SHAP_Value": local_values
})

local_df["Absolute_SHAP"] = (
    local_df["SHAP_Value"].abs()
)

local_df = local_df.sort_values(
    by="Absolute_SHAP",
    ascending=False
)

print("\nTOP 10 CONTRIBUTING FEATURES")

print(
    local_df.head(10).to_string(index=False)
)

local_df.to_csv(
    SHAP_DIR / "local_shap_explanation.csv",
    index=False
)

# ==========================================
# VERIFY SHAP ADDITIVITY
# ==========================================

base_value = float(
    shap_values.base_values[
        sample_index, class_index
    ]
)

reconstructed_output = (
    base_value + local_values.sum()
)

print("\nSHAP ADDITIVITY CHECK")

print(f"Base value: {base_value:.6f}")

print(
    f"Sum of SHAP values: "
    f"{local_values.sum():.6f}"
)

print(
    f"Reconstructed output: "
    f"{reconstructed_output:.6f}"
)

print(
    f"Model prediction score: "
    f"{prediction_score:.6f}"
)

print(
    "Absolute difference:",
    abs(reconstructed_output - prediction_score)
)

# ==========================================
# SAVE EXPLANATION SUMMARY
# ==========================================

summary = {
    "model": metadata["best_model"],
    "sample_size": len(X_sample),
    "predicted_class": int(predicted_class),
    "predicted_class_name": get_class_name(predicted_class),
    "prediction_score": float(prediction_score),
    "base_value": base_value,
    "reconstructed_output": float(
        reconstructed_output
    ),
    "top_global_feature": str(
        importance_df.iloc[0]["Feature"]
    )
}

with open(
    SHAP_DIR / "shap_summary.json",
    "w"
) as file:

    json.dump(summary, file, indent=4)

elapsed_time = time.time() - start_time

print(
    f"\nExecution time: "
    f"{elapsed_time:.2f} seconds"
)

print("\nAll SHAP explanations saved!")
print("\nSHAP IMPLEMENTATION COMPLETED!")
