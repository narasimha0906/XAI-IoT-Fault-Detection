
if __package__:
    from .class_mapping import get_class_name
else:
    from class_mapping import get_class_name

from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
import time

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# FAULT PREDICTION CLASS
# ==========================================

class FaultPredictor:

    def __init__(self):

        self.model = joblib.load(
            MODELS_DIR / "best_model.pkl"
        )

        with open(
            MODELS_DIR / "model_metadata.json"
        ) as file:

            self.metadata = json.load(file)

        self.features = self.metadata["features"]

        self.model_name = self.metadata["best_model"]

        self.classes = np.asarray(
            self.model.classes_
        )

        # Class names supported by third-party dataset evidence
        self.class_names = {
            int(label): get_class_name(label)
            for label in self.classes
        }

    # ======================================
    # INPUT VALIDATION
    # ======================================

    def validate_input(self, data):

        if not isinstance(data, pd.DataFrame):

            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if data.empty:

            raise ValueError(
                "Input dataset is empty."
            )

        if data.columns.duplicated().any():

            raise ValueError(
                "Duplicate column names detected."
            )

        missing_features = [

            feature
            for feature in self.features
            if feature not in data.columns

        ]

        if missing_features:

            raise ValueError(
                f"Missing features: {missing_features}"
            )

        # Select features in correct order

        validated_data = data[
            self.features
        ].copy()

        # Convert input values to numeric

        validated_data = validated_data.apply(
            pd.to_numeric,
            errors="raise"
        ).astype("float32")

        # Check missing values

        if validated_data.isnull().any().any():

            raise ValueError(
                "Input contains missing values."
            )

        # Check infinite values

        if not np.isfinite(
            validated_data.to_numpy()
        ).all():

            raise ValueError(
                "Input contains infinite values."
            )

        return validated_data

    # ======================================
    # SINGLE RECORD PREDICTION
    # ======================================

    def predict_single(self, data):

        validated_data = self.validate_input(data)

        if len(validated_data) != 1:

            raise ValueError(
                "Exactly one record is required."
            )

        start_time = time.perf_counter()

        probabilities = self.model.predict_proba(
            validated_data
        )[0]

        class_index = int(
            np.argmax(probabilities)
        )

        predicted_class = int(
            self.classes[class_index]
        )

        prediction_time = (
            time.perf_counter() - start_time
        ) * 1000

        prediction_score = float(
            probabilities[class_index]
        )

        class_probabilities = {

            self.class_names[int(label)]: float(prob)

            for label, prob in zip(
                self.classes,
                probabilities
            )

        }

        result = {

            "model": self.model_name,

            "predicted_class": predicted_class,

            "class_name": self.class_names[
                predicted_class
            ],

            "prediction_score": prediction_score,

            "prediction_time_ms": prediction_time,

            "class_probabilities": class_probabilities

        }

        return result

    # ======================================
    # MULTIPLE RECORD PREDICTION
    # ======================================

    def predict_batch(self, data):

        validated_data = self.validate_input(data)

        start_time = time.perf_counter()

        probabilities = self.model.predict_proba(
            validated_data
        )

        class_indices = np.argmax(
            probabilities,
            axis=1
        )

        predictions = self.classes[class_indices]

        scores = np.max(
            probabilities,
            axis=1
        )

        elapsed_time = (
            time.perf_counter() - start_time
        )

        results = pd.DataFrame({

            "Predicted_Class": predictions,

            "Class_Name": [

                self.class_names[int(label)]

                for label in predictions

            ],

            "Prediction_Score": scores

        })

        results["Prediction_Score_Percent"] = (
            results["Prediction_Score"] * 100
        )

        return results, elapsed_time


# ==========================================
# TEST PREDICTION MODULE
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("IOT FAULT PREDICTION MODULE")
    print("=" * 60)

    predictor = FaultPredictor()

    print("\nModel:", predictor.model_name)

    print(
        "Required features:",
        len(predictor.features)
    )

    print(
        "Supported classes:",
        len(predictor.classes)
    )

    # Load test dataset

    test_df = pd.read_csv(
        PROCESSED_DIR / "test_selected.csv"
    )

    # ======================================
    # TEST 1: SINGLE RECORD
    # ======================================

    print("\n" + "=" * 60)
    print("TEST 1: SINGLE RECORD PREDICTION")
    print("=" * 60)

    sample_index = 4635

    sample = test_df.iloc[[sample_index]]

    actual_class = int(
        sample["label"].iloc[0]
    )

    result = predictor.predict_single(sample)

    print("\nTest row:", sample_index)

    print("Actual class:", actual_class)

    print(
        "Predicted class:",
        result["predicted_class"]
    )

    print(
        f"Prediction score: "
        f"{result['prediction_score'] * 100:.2f}%"
    )

    print(
        f"Prediction time: "
        f"{result['prediction_time_ms']:.4f} ms"
    )

    print(
        "Correct prediction:",
        actual_class == result["predicted_class"]
    )

    print("\nCLASS PROBABILITIES")

    for name, probability in (
        result["class_probabilities"].items()
    ):

        print(
            f"{name}: {probability * 100:.4f}%"
        )

    # Save single prediction

    result["actual_class"] = actual_class

    with open(
        RESULTS_DIR / "single_prediction.json",
        "w"
    ) as file:

        json.dump(result, file, indent=4)

    # ======================================
    # TEST 2: BATCH PREDICTION
    # ======================================

    print("\n" + "=" * 60)
    print("TEST 2: BATCH PREDICTION")
    print("=" * 60)

    batch = test_df.head(100)

    batch_results, elapsed_time = (
        predictor.predict_batch(batch)
    )

    batch_results.insert(
        0,
        "Actual_Class",
        batch["label"].to_numpy()
    )

    batch_results["Correct_Prediction"] = (

        batch_results["Actual_Class"]

        == batch_results["Predicted_Class"]

    )

    correct = int(
        batch_results[
            "Correct_Prediction"
        ].sum()
    )

    accuracy = correct / len(batch_results)

    print("\nRecords processed:", len(batch_results))

    print("Correct predictions:", correct)

    print(
        "Incorrect predictions:",
        len(batch_results) - correct
    )

    print(
        f"Batch accuracy: {accuracy * 100:.2f}%"
    )

    print(
        f"Processing time: {elapsed_time:.4f} s"
    )

    print("\nFIRST 10 PREDICTIONS")

    print(
        batch_results.head(10)
        .round(4)
        .to_string(index=False)
    )

    batch_results.to_csv(

        RESULTS_DIR / "batch_predictions.csv",

        index=False

    )

    # ======================================
    # TEST 3: INVALID INPUT
    # ======================================

    print("\n" + "=" * 60)
    print("TEST 3: INPUT VALIDATION")
    print("=" * 60)

    invalid_sample = sample.drop(
        columns=[predictor.features[0]]
    )

    try:

        predictor.predict_single(
            invalid_sample
        )

        print("Validation test: FAILED")

    except ValueError as error:

        print("Error detected:", error)

        print("Validation test: PASSED")

    print("\nAll prediction results saved!")

    print(
        "\nPREDICTION MODULE COMPLETED!"
    )
