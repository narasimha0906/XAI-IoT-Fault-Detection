
from class_mapping import get_class_name
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
import time

from lime.lime_tabular import LimeTabularExplainer

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODELS_DIR = BASE_DIR / "models"
LIME_DIR = BASE_DIR / "results" / "lime"

LIME_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 60)
print("LIME CONFIGURATION EXPERIMENT")
print("=" * 60)

# Load model
model = joblib.load(
    MODELS_DIR / "best_model.pkl"
)

with open(
    MODELS_DIR / "model_metadata.json"
) as file:
    metadata = json.load(file)

features = metadata["features"]
classes = np.asarray(model.classes_)

# Load datasets
train_df = pd.read_csv(
    PROCESSED_DIR / "train_selected.csv"
)

test_df = pd.read_csv(
    PROCESSED_DIR / "test_selected.csv"
)

X_train = train_df[features].astype("float32")
X_test = test_df[features].astype("float32")

# Use the same record from SHAP and LIME
sample_index = 4635

sample = X_test.loc[[sample_index]]

predicted_class = model.predict(sample)[0]

class_index = int(
    np.where(classes == predicted_class)[0][0]
)

original_output = float(
    model.predict_proba(sample)[0, class_index]
)

print("\nTest row:", sample_index)
print("Predicted class:", get_class_name(predicted_class))
print(f"Original output: {original_output:.6f}")

# Prediction function
def predict_function(data):

    df = pd.DataFrame(
        data,
        columns=features
    ).astype("float32")

    return model.predict_proba(df)

# Experimental configurations
configurations = [

    (5000, 10, True),

    (10000, 10, True),

    (5000, 15, True),

    (10000, 25, True),

    (5000, 10, False),

    (10000, 25, False)

]

results = []

# Run experiments
for i, config in enumerate(
    configurations, start=1
):

    num_samples, num_features, discretize = config

    print("\n" + "=" * 60)
    print("EXPERIMENT", i)
    print("=" * 60)

    print("Samples:", num_samples)
    print("Features:", num_features)
    print("Discretization:", discretize)

    start_time = time.perf_counter()

    explainer = LimeTabularExplainer(

        training_data=X_train.to_numpy(),

        feature_names=features,

        class_names=[
    get_class_name(c) for c in classes
],

        mode="classification",

        discretize_continuous=discretize,

        random_state=RANDOM_STATE

    )

    explanation = explainer.explain_instance(

        data_row=sample.iloc[0].to_numpy(),

        predict_fn=predict_function,

        labels=(class_index,),

        num_features=num_features,

        num_samples=num_samples

    )

    local_output = float(
        np.asarray(
            explanation.local_pred
        ).ravel()[0]
    )

    fidelity = float(explanation.score)

    difference = abs(
        original_output - local_output
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    results.append({

        "Experiment": i,

        "Samples": num_samples,

        "Features": num_features,

        "Discretization": discretize,

        "Original_Output": original_output,

        "Local_Output": local_output,

        "Fidelity_R2": fidelity,

        "Absolute_Difference": difference,

        "Execution_Time": elapsed_time

    })

    print(f"\nLocal output: {local_output:.6f}")
    print(f"Fidelity R2: {fidelity:.6f}")
    print(f"Difference: {difference:.6f}")
    print(f"Execution time: {elapsed_time:.2f} s")

    # Save each explanation
    explanation_df = pd.DataFrame(

        explanation.as_list(label=class_index),

        columns=["Feature_Rule", "LIME_Weight"]

    )

    explanation_df.to_csv(

        LIME_DIR / f"experiment_{i}.csv",

        index=False

    )

# Compare results
results_df = pd.DataFrame(results)

results_df.to_csv(

    LIME_DIR / "lime_optimization_results.csv",

    index=False

)

print("\n" + "=" * 60)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 60)

print(
    results_df.round(6).to_string(index=False)
)

best_fidelity = results_df.loc[
    results_df["Fidelity_R2"].idxmax()
]

lowest_difference = results_df.loc[
    results_df["Absolute_Difference"].idxmin()
]

print("\nHIGHEST FIDELITY CONFIGURATION")
print(best_fidelity.to_string())

print("\nLOWEST PREDICTION DIFFERENCE")
print(lowest_difference.to_string())

print("\nExperiment results saved successfully!")
print("LIME OPTIMIZATION EXPERIMENT COMPLETED!")
