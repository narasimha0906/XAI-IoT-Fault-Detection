
from src.class_mapping import CLASS_NAMES, get_class_name, get_traffic_status
from pathlib import Path
import json
import time

import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from src.predict import FaultPredictor

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="XAI IoT Fault Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
SHAP_DIR = RESULTS_DIR / "shap"
LIME_DIR = RESULTS_DIR / "lime"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

# ==========================================
# CACHE MODEL AND DATA
# ==========================================

@st.cache_resource
def load_predictor():
    return FaultPredictor()


@st.cache_data
def load_test_data():
    return pd.read_csv(
        PROCESSED_DIR / "test_selected.csv"
    )


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_shap_explainer():
    predictor = load_predictor()
    return shap.TreeExplainer(predictor.model)


predictor = load_predictor()

test_df = load_test_data()

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def show_image(path, caption=None):

    if path.exists():

        st.image(
            str(path),
            caption=caption,
            width="stretch"
        )

    else:

        st.warning(
            f"File not found: {path.name}"
        )


def show_prediction(result):

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Class",
        result["class_name"]
    )

    col2.metric(
        "Prediction Score",
        f"{result['prediction_score'] * 100:.2f}%"
    )

    col3.metric(
        "Prediction Time",
        f"{result['prediction_time_ms']:.2f} ms"
    )

    probabilities = pd.DataFrame({

        "Class": list(
            result["class_probabilities"].keys()
        ),

        "Score": list(
            result["class_probabilities"].values()
        )

    })

    probabilities["Score"] *= 100

    st.subheader("Class Prediction Scores")

    st.bar_chart(
        probabilities.set_index("Class")
    )

    st.caption(
        "Prediction scores are not calibrated "
        "confidence probabilities."
    )


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🛡️ XAI-IoT")

st.sidebar.caption(
    "Intelligent Network Monitoring"
)

st.sidebar.divider()

page = st.sidebar.radio(

    "Navigation",

    [

        "🏠 Overview",

        "📊 Dataset Analysis",

        "📈 Model Performance",

        "🔍 Fault Prediction",

        "🧠 Explainable AI",

        "📁 Batch Prediction",

        "ℹ️ About Project"

    ]

)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.success("Model loaded successfully")

st.sidebar.write(
    "**Model:**", predictor.model_name
)

st.sidebar.write(
    "**Features:**", len(predictor.features)
)

st.sidebar.write(
    "**Classes:**", len(predictor.classes)
)

st.sidebar.caption(
    "Research prototype | Offline analysis"
)

# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "🏠 Overview":

    st.title(
        "Explainable AI-Based Fault "
        "Detection in IoT Networks"
    )

    st.markdown(
        "Machine learning and Explainable AI "
        "for intelligent network anomaly detection."
    )

    metrics = load_csv(
        RESULTS_DIR / "test_metrics.csv"
    ).iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Accuracy",
        f"{metrics['Accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Macro F1-score",
        f"{metrics['Macro F1'] * 100:.2f}%"
    )

    col3.metric(
        "ROC-AUC",
        f"{metrics['Macro ROC-AUC'] * 100:.2f}%"
    )

    col4.metric(
        "Network Classes",
        len(predictor.classes)
    )

    st.divider()

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Original Records",
        "3,317,513"
    )

    col2.metric(
        "Processed Records",
        "62,371"
    )

    col3.metric(
        "Training Records",
        "43,659"
    )

    col4.metric(
        "Selected Features",
        "25 / 46"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Model Comparison")

        show_image(
            GRAPHS_DIR / "model_comparison.png"
        )

    with right:

        st.subheader("Global SHAP Importance")

        show_image(
            SHAP_DIR / "global_shap_importance.png"
        )

    st.info(
        "This dashboard uses a trained Random "
        "Forest model with SHAP and LIME "
        "explanation methods. Evaluation metrics "
        "are from the sampled dataset."
    )

# ==========================================
# PAGE 2: DATASET ANALYSIS
# ==========================================

elif page == "📊 Dataset Analysis":

    st.title("Dataset Analysis")

    st.subheader("Dataset Information")

    st.write(
        "Dataset: CICIoT2023-derived "
        "eight-class dataset from Mendeley Data."
    )

    st.markdown(
        "[View dataset source]"
        "(https://data.mendeley.com/datasets/x36s52ybfw/1)"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Records", "3,317,513"
    )

    col2.metric(
        "Original Features", "46"
    )

    col3.metric(
        "Classes", "8"
    )

    st.subheader("Original Class Distribution")

    distribution = load_csv(
        RESULTS_DIR / "class_distribution.csv"
    ).copy()

    distribution.insert(
        1,
        "Class Name",
        distribution["Class"].apply(get_class_name)
    )

    st.dataframe(
        distribution,
        width="stretch",
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        show_image(
            GRAPHS_DIR / "class_distribution.png"
        )

    with right:

        show_image(
            GRAPHS_DIR / "log_class_distribution.png"
        )

    st.subheader("Dataset Splitting")

    split_distribution = load_csv(
        RESULTS_DIR / "split_distribution.csv"
    ).copy()

    split_distribution.insert(
        1,
        "Class Name",
        split_distribution["label"].apply(get_class_name)
    )

    st.dataframe(
        split_distribution,
        width="stretch",
        hide_index=True
    )

    st.subheader("Feature Selection")

    show_image(
        GRAPHS_DIR / "feature_importance.png"
    )

    st.subheader("Selected Features")

    st.dataframe(

        pd.DataFrame({

            "Feature": predictor.features

        }),

        width="stretch",
        hide_index=True

    )

# ==========================================
# PAGE 3: MODEL PERFORMANCE
# ==========================================

elif page == "📈 Model Performance":

    st.title("Model Performance")

    comparison = load_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    st.subheader("Validation Model Comparison")

    st.dataframe(
        comparison.round(4),
        width="stretch",
        hide_index=True
    )

    show_image(
        GRAPHS_DIR / "model_comparison.png"
    )

    st.subheader("Selected Model Test Results")

    st.dataframe(

        load_csv(
            RESULTS_DIR / "test_metrics.csv"
        ).round(4),

        width="stretch",
        hide_index=True

    )

    tab1, tab2, tab3, tab4 = st.tabs([

        "Confusion Matrix",

        "Normalized Matrix",

        "ROC Curves",

        "Class-wise Performance"

    ])

    with tab1:

        show_image(
            GRAPHS_DIR / "confusion_matrix.png"
        )

    with tab2:

        show_image(
            GRAPHS_DIR /
            "normalized_confusion_matrix.png"
        )

    with tab3:

        show_image(
            GRAPHS_DIR / "roc_curves.png"
        )

    with tab4:

        show_image(
            GRAPHS_DIR /
            "classwise_performance.png"
        )

    st.subheader("Classification Report")

    report = load_csv(
        RESULTS_DIR / "classification_report.csv"
    ).copy()

    report = report.rename(
        columns={"Unnamed: 0": "Class Name"}
    )

    accuracy_mask = report["Class Name"] == "accuracy"

    report.loc[accuracy_mask, "precision"] = float("nan")
    report.loc[accuracy_mask, "recall"] = float("nan")
    report.loc[accuracy_mask, "support"] = report.loc[
        report["Class Name"].isin(CLASS_NAMES.values()),
        "support"
    ].sum()

    report["support"] = report["support"].astype(int)

    st.dataframe(
        report.round(4),
        width="stretch",
        hide_index=True
    )

    st.warning(
        "Minority classes Brute Force and Web attacks "
        "have lower F1-scores and require further investigation."
    )

# ==========================================
# PAGE 4: INDIVIDUAL FAULT PREDICTION
# ==========================================

elif page == "🔍 Fault Prediction":

    st.title("Individual Fault Prediction")

    st.write(
        "Select an existing network record or "
        "manually enter the required features."
    )

    input_mode = st.radio(

        "Input Method",

        [

            "Select Test Record",

            "Manual Input"

        ],

        horizontal=True

    )

    if input_mode == "Select Test Record":

        row_index = st.number_input(

            "Select Test Record Index",

            min_value=0,

            max_value=len(test_df) - 1,

            value=4635,

            step=1

        )

        input_data = test_df.iloc[
            [int(row_index)]
        ][predictor.features].copy()

        actual_class = int(
            test_df.iloc[int(row_index)]["label"]
        )

        st.write(
    "**Actual Class:**",
    get_class_name(actual_class)
)

    else:

        actual_class = None

        input_values = {}

        columns = st.columns(3)

        for i, feature in enumerate(
            predictor.features
        ):

            with columns[i % 3]:

                input_values[feature] = (
                    st.number_input(

                        feature,

                        value=float(
                            test_df.iloc[4635][feature]
                        ),

                        format="%.6f",

                        key=f"input_{feature}"

                    )
                )

        input_data = pd.DataFrame(
            [input_values]
        )

    with st.expander("View Input Features"):

        st.dataframe(

            input_data.T.rename(
                columns={
                    input_data.index[0]: "Value"
                }
            ),

            width="stretch"

        )

    generate_shap = st.checkbox(

        "Generate SHAP Explanation",

        value=True

    )

    if st.button(
        "Detect Network Anomaly",
        type="primary"
    ):

        try:

            with st.spinner(
                "Analyzing network traffic..."
            ):

                result = predictor.predict_single(
                    input_data
                )

            st.success("Prediction completed")

            show_prediction(result)

            if actual_class is not None:

                if (
                    actual_class
                    == result["predicted_class"]
                ):

                    st.success(
                        "Correct classification"
                    )

                else:

                    st.error(
                        "Incorrect classification. "
                        f"Actual class: {actual_class}"
                    )

            if generate_shap:

                st.divider()

                st.subheader(
                    "Dynamic SHAP Explanation"
                )

                with st.spinner(
                    "Calculating feature contributions..."
                ):

                    validated_data = (
                        predictor.validate_input(
                            input_data
                        )
                    )

                    explainer = load_shap_explainer()

                    explanation = explainer(
                        validated_data
                    )

                    class_index = int(

                        np.where(

                            predictor.classes

                            == result["predicted_class"]

                        )[0][0]

                    )

                    local_explanation = (
                        explanation[
                            0, :, class_index
                        ]
                    )

                    shap.plots.waterfall(

                        local_explanation,

                        max_display=15,

                        show=False

                    )

                    fig = plt.gcf()

                    st.pyplot(fig)

                    plt.close(fig)

                    contributions = pd.DataFrame({

                        "Feature": predictor.features,

                        "SHAP Value":
                            local_explanation.values

                    })

                    contributions["Importance"] = (

                        contributions[
                            "SHAP Value"
                        ].abs()

                    )

                    contributions = (
                        contributions.sort_values(

                            "Importance",

                            ascending=False

                        )
                    )

                    st.subheader(
                        "Feature Contribution Details"
                    )

                    st.dataframe(

                        contributions.round(6),

                        width="stretch",

                        hide_index=True

                    )

                    reconstructed = float(

                        local_explanation.base_values

                        + local_explanation.values.sum()

                    )

                    st.write(

                        "SHAP reconstructed output:",

                        round(reconstructed, 6)

                    )

                    st.caption(
                        "Positive contributions increase "
                        "the selected class output. "
                        "Negative contributions decrease it."
                    )

        except Exception as error:

            st.error(str(error))

# ==========================================
# PAGE 5: EXPLAINABLE AI
# ==========================================

elif page == "🧠 Explainable AI":

    st.title("Explainable AI Analysis")

    st.info(
        "These are saved research explanations. "
        "The local SHAP and LIME plots correspond "
        "to test record 4635."
    )

    tab1, tab2, tab3 = st.tabs([

        "SHAP Analysis",

        "LIME Analysis",

        "SHAP vs LIME"

    ])

    with tab1:

        st.subheader("Global Feature Importance")

        show_image(
            SHAP_DIR / "global_shap_importance.png"
        )

        st.dataframe(

            load_csv(
                SHAP_DIR /
                "global_shap_importance.csv"
            ),

            width="stretch",

            hide_index=True

        )

        st.subheader("SHAP Beeswarm Plot")

        show_image(
            SHAP_DIR / "shap_beeswarm.png"
        )

        st.subheader("SHAP Waterfall Plot")

        show_image(
            SHAP_DIR / "shap_waterfall.png"
        )

        st.subheader("Class-wise SHAP Importance")

        st.dataframe(

            load_csv(
                SHAP_DIR /
                "classwise_shap_importance.csv"
            ),

            width="stretch",

            hide_index=True

        )

    with tab2:

        st.subheader("LIME Local Explanation")

        show_image(
            LIME_DIR / "lime_explanation.png"
        )

        st.dataframe(

            load_csv(
                LIME_DIR / "lime_explanation.csv"
            ),

            width="stretch",

            hide_index=True

        )

        with open(
            LIME_DIR / "lime_summary.json"
        ) as file:

            lime_summary = json.load(file)

        col1, col2 = st.columns(2)

        col1.metric(

            "Local Fidelity R²",

            f"{lime_summary['local_fidelity']:.4f}"

        )

        difference = abs(

            lime_summary["prediction_score"]

            - lime_summary["local_prediction"]

        )

        col2.metric(

            "Absolute Output Difference",

            f"{difference:.4f}"

        )

        st.warning(
            "The LIME explanation has low local "
            "fidelity for this record and should "
            "be interpreted cautiously."
        )

        html_path = (
            LIME_DIR / "lime_explanation.html"
        )

        if html_path.exists():

            st.download_button(

                "Download Interactive LIME Explanation",

                data=html_path.read_bytes(),

                file_name="lime_explanation.html",

                mime="text/html"

            )

    with tab3:

        st.subheader("Explanation Comparison")

        with open(
            SHAP_DIR / "shap_summary.json"
        ) as file:

            shap_summary = json.load(file)

        with open(
            LIME_DIR / "lime_summary.json"
        ) as file:

            lime_summary = json.load(file)

        comparison = pd.DataFrame({

            "Metric": [

                "Original Model Output",

                "Explanation Output",

                "Absolute Difference"

            ],

            "SHAP": [

                shap_summary["prediction_score"],

                shap_summary["reconstructed_output"],

                abs(

                    shap_summary["prediction_score"]

                    - shap_summary["reconstructed_output"]

                )

            ],

            "LIME": [

                lime_summary["prediction_score"],

                lime_summary["local_prediction"],

                abs(

                    lime_summary["prediction_score"]

                    - lime_summary["local_prediction"]

                )

            ]

        })

        st.dataframe(

            comparison.round(6),

            width="stretch",

            hide_index=True

        )

        st.subheader("LIME Configuration Experiments")

        st.dataframe(

            load_csv(
                LIME_DIR /
                "lime_optimization_results.csv"
            ).round(4),

            width="stretch",

            hide_index=True

        )

        st.info(
            "SHAP is the primary explanation method "
            "in this prototype. The comparison is "
            "preliminary and based on one local record."
        )

# ==========================================
# PAGE 6: BATCH PREDICTION
# ==========================================

elif page == "📁 Batch Prediction":

    st.title("Batch Network Traffic Prediction")

    st.write(
        "Upload a CSV file containing the "
        "required network traffic features."
    )

    template = test_df[
        predictor.features
    ].head(10)

    st.download_button(

        "Download Sample CSV",

        data=template.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="sample_network_data.csv",

        mime="text/csv"

    )

    uploaded_file = st.file_uploader(

        "Upload Network Traffic CSV",

        type=["csv"]

    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(

                uploaded_file,

                nrows=10001

            )

            if len(uploaded_df) > 10000:

                st.error(
                    "Maximum 10,000 records "
                    "per batch."
                )

                st.stop()

            st.subheader("Uploaded Data Preview")

            st.dataframe(

                uploaded_df.head(10),

                width="stretch"

            )

            st.write(
                "Total records:", len(uploaded_df)
            )

            if st.button(

                "Run Batch Prediction",

                type="primary"

            ):

                with st.spinner(
                    "Processing network records..."
                ):

                    results, elapsed_time = (
                        predictor.predict_batch(
                            uploaded_df
                        )
                    )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Records Processed",
                    len(results)
                )

                col2.metric(
                    "Processing Time",
                    f"{elapsed_time:.3f} s"
                )

                col3.metric(

                    "Average Prediction Score",

                    f"{results['Prediction_Score_Percent'].mean():.2f}%"

                )

                if "label" in uploaded_df.columns:

                    actual = pd.to_numeric(

                        uploaded_df["label"],

                        errors="raise"

                    ).to_numpy()

                    results["Actual_Class"] = actual

                    results["Correct_Prediction"] = (

                        results["Predicted_Class"]

                        == actual

                    )

                    accuracy = results[
                        "Correct_Prediction"
                    ].mean()

                    st.metric(

                        "Batch Accuracy",

                        f"{accuracy * 100:.2f}%"

                    )

                st.subheader("Prediction Results")

                st.dataframe(

                    results,

                    width="stretch",

                    hide_index=True

                )

                st.subheader(
                    "Predicted Class Distribution"
                )

                st.bar_chart(

                    results["Class_Name"].value_counts()

                )

                st.download_button(

                    "Download Prediction Results",

                    data=results.to_csv(
                        index=False
                    ).encode("utf-8"),

                    file_name="batch_predictions.csv",

                    mime="text/csv"

                )

        except Exception as error:

            st.error(str(error))

# ==========================================
# PAGE 7: ABOUT PROJECT
# ==========================================

elif page == "ℹ️ About Project":

    st.title("About the Project")

    st.subheader("Project Title")

    st.write(
        "Explainable AI-Based Fault "
        "Detection in IoT Networks"
    )

    st.subheader("Project Objective")

    st.write(
        "To develop an intelligent machine "
        "learning system for detecting IoT "
        "network anomalies and explaining "
        "individual model predictions."
    )

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - SHAP
    - LIME
    - Matplotlib and Seaborn
    - Streamlit
    """)

    st.subheader("Methodology")

    st.markdown("""
    1. Dataset collection
    2. Data analysis and preprocessing
    3. Stratified dataset splitting
    4. Feature selection
    5. Class imbalance handling
    6. Machine learning model training
    7. Model evaluation
    8. SHAP and LIME explanations
    9. Interactive prediction dashboard
    """)

    st.subheader("Current Limitations")

    st.markdown("""
    - Attack category names are mapped using supporting third-party evidence. Direct confirmation from the dataset authors is pending.
    - Evaluation uses a sampled dataset.
    - LIME fidelity requires further investigation.
    - The system performs offline CSV-based analysis.
    - Prediction scores are not calibrated.
    - Physical hardware faults are not directly detected.
    """)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Explainable AI-Based Fault Detection "
    "in IoT Networks | Academic Research Prototype"
)
