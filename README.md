# Explainable AI-Based Fault Detection in IoT Networks

## 1. Project Overview

The Explainable AI-Based Fault Detection in IoT Networks project is a machine learning-based system designed to detect and classify network anomalies and cyberattacks in Internet of Things (IoT) environments.

The system integrates machine learning algorithms with Explainable Artificial Intelligence (XAI) techniques to improve the transparency and interpretability of model predictions.

An interactive Streamlit dashboard allows users to analyze datasets, evaluate model performance, classify network traffic and understand the reasons behind individual predictions.

## 2. Problem Statement

The increasing adoption of IoT devices introduces significant security and reliability challenges. Traditional detection systems may struggle to identify complex network anomalies, while conventional machine learning models often lack transparency in their decision-making processes.

This project addresses these challenges by integrating multiclass network anomaly detection with explainable AI techniques.

## 3. Project Objectives

- Detect and classify anomalies in IoT network traffic.
- Handle class imbalance using undersampling and class weighting.
- Identify relevant network traffic features.
- Train and compare multiple machine learning algorithms.
- Explain model predictions using SHAP and LIME.
- Evaluate model accuracy, reliability and computational performance.
- Develop an interactive dashboard for individual and batch predictions.

## 4. Key Features

- Multiclass network anomaly detection.
- Memory-efficient dataset processing.
- Automated feature selection.
- Machine learning model comparison.
- Minority-class imbalance handling.
- Global and local SHAP explanations.
- LIME-based local explanations.
- Individual network traffic prediction.
- CSV-based batch prediction.
- Input validation and error handling.
- Downloadable prediction results.
- Interactive visualization dashboard.

## 5. Dataset

The project uses a derived version of the CICIoT2023 dataset obtained from Mendeley Data.

**Dataset link:** https://data.mendeley.com/datasets/x36s52ybfw/1

**Dataset file:** `8class_data.csv`

| Parameter | Value |
|---|---:|
| Original dataset records | 3,317,513 |
| Original file size | 809.06 MB |
| Original input features | 46 |
| Target variable | label |
| Number of classes | 8 |
| Sampled records before deduplication | 62,634 |
| Duplicate records removed | 263 |
| Final processed records | 62,371 |
| Selected input features | 25 |
| Missing values after preprocessing | 0 |

### Class Labels and Distribution

| Class ID | Category | Original Records | Processed Records |
|---|---|---:|---:|
| 0 | Benign | 78,222 | 10,056 |
| 1 | Brute Force | 900 | 900 |
| 2 | DDoS | 2,415,365 | 9,887 |
| 3 | DoS | 574,352 | 9,779 |
| 4 | Mirai | 186,924 | 9,975 |
| 5 | Recon | 25,232 | 10,050 |
| 6 | Spoofing | 34,771 | 9,977 |
| 7 | Web | 1,747 | 1,747 |
| **Total** | | **3,317,513** | **62,371** |

The numerical class mapping is supported by third-party evidence with matching dataset class distributions. Direct confirmation from the dataset authors is pending.

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting classification |
| SHAP | Global and local model explainability |
| LIME | Local model explainability |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web dashboard |
| Joblib | Model serialization |

## 7. System Architecture

```mermaid
flowchart TD
    A[IoT Network Dataset] --> B[Data Analysis]
    B --> C[Preprocessing and Sampling]
    C --> D[Stratified Dataset Splitting]
    D --> E[Feature Selection]
    E --> F[Class Weighting]
    F --> G[Machine Learning Training]
    G --> H[Validation and Model Selection]
    H --> I[Test Evaluation]
    I --> J[Selected Random Forest Model]
    J --> K[SHAP Explainability]
    J --> L[LIME Explainability]
    J --> M[Prediction Module]
    K --> N[Streamlit Dashboard]
    L --> N
    M --> N
```

## 8. Proposed Methodology

### 8.1 Data Analysis

The original dataset is analyzed using chunk-based processing to reduce memory consumption. Dataset characteristics, missing values, class distributions and class imbalance are examined.

### 8.2 Data Preprocessing

- Memory-efficient chunk-based processing.
- Majority-class undersampling.
- Missing and infinite value handling.
- Duplicate record removal.
- Conflicting label detection.
- Dataset shuffling.

### 8.3 Dataset Splitting

The processed dataset is divided using stratified sampling.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 70% | 43,659 |
| Validation | 15% | 9,356 |
| Testing | 15% | 9,356 |
| Total | 100% | 62,371 |

### 8.4 Feature Selection

Random Forest feature importance is used to identify relevant network traffic features using training data.

- Original features: 46
- Constant features removed: 6
- Nonconstant features: 40
- Final selected features: 25
- Feature reduction: 45.65%

### 8.5 Class Imbalance Handling

The project uses majority-class undersampling and balanced class weights to reduce the influence of dominant classes and improve minority-class detection.

### 8.6 Machine Learning Training

Three machine learning algorithms are implemented:

- Decision Tree
- Random Forest
- XGBoost

The best model is selected based on validation macro F1-score.

### 8.7 Model Evaluation

The selected model is evaluated using accuracy, precision, recall, F1-score, balanced accuracy, ROC-AUC and prediction execution time.

### 8.8 Explainable Artificial Intelligence

SHAP and LIME are integrated to explain model predictions and identify influential network traffic features.

### 8.9 Dashboard Development

Streamlit is used to provide an interactive interface for dataset analysis, model evaluation, explainability and network traffic prediction.

## 9. Project Folder Structure

```text
XAI_IoT_Fault_Detection/
|
|-- dataset/
|   |-- raw/
|   |   |-- 8class_data.csv
|   |-- processed/
|
|-- models/
|   |-- best_model.pkl
|   |-- decision_tree.pkl
|   |-- random_forest.pkl
|   |-- xgboost.pkl
|   |-- model_metadata.json
|
|-- results/
|   |-- graphs/
|   |-- shap/
|   |-- lime/
|   |-- model_comparison.csv
|   |-- classification_report.csv
|   |-- test_metrics.csv
|   |-- selected_features.json
|   |-- test_predictions.csv
|
|-- src/
|   |-- data_analysis.py
|   |-- full_data_analysis.py
|   |-- visualization.py
|   |-- preprocessing.py
|   |-- split_dataset.py
|   |-- feature_selection.py
|   |-- train_model.py
|   |-- evaluate_model.py
|   |-- shap_explainer.py
|   |-- lime_explainer.py
|   |-- lime_optimization.py
|   |-- predict.py
|   |-- class_mapping.py
|
|-- .streamlit/
|   |-- config.toml
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## 10. Installation and Setup

### Prerequisites

- Python 3.13.9 (development environment)
- Visual Studio Code or another Python IDE
- Windows PowerShell or Command Prompt
- Approximately 8 GB RAM recommended for the sampled implementation

### Step 1: Open the Project Directory

Open the project folder in Visual Studio Code and launch the terminal.

### Step 2: Create a Virtual Environment

```powershell
python -m venv venv
```

### Step 3: Activate the Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 5: Verify Dependencies

```powershell
python -m pip check
```

### Step 6: Download the Dataset

Download `8class_data.csv` from:

https://data.mendeley.com/datasets/x36s52ybfw/1

Create the required dataset directories if they do not exist.

```powershell
New-Item -ItemType Directory -Force -Path dataset/raw,dataset/processed,models,results
```

Place the downloaded dataset inside:

```text
dataset/raw/8class_data.csv
```

## 11. Project Execution

Run the following scripts sequentially from the project root directory.

### Dataset Analysis

```powershell
python src/data_analysis.py
python src/full_data_analysis.py
python src/visualization.py
```

### Data Preprocessing

```powershell
python src/preprocessing.py
```

### Dataset Splitting

```powershell
python src/split_dataset.py
```

### Feature Selection

```powershell
python src/feature_selection.py
```

### Model Training

```powershell
python src/train_model.py
```

### Model Evaluation

```powershell
python src/evaluate_model.py
```

### SHAP Explainability

```powershell
python src/shap_explainer.py
```

### LIME Explainability

```powershell
python src/lime_explainer.py
```

### LIME Configuration Experiments

```powershell
python src/lime_optimization.py
```

### Prediction Module

```powershell
python src/predict.py
```

### Launch the Dashboard

```powershell
streamlit run app.py
```

Open the local URL displayed in the terminal, typically:

```text
http://localhost:8501
```

If the datasets, trained models and required result files are already available, the dashboard can be launched directly without retraining.

## 12. Machine Learning Model Comparison

The following results were obtained on the sampled validation dataset.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-score | Weighted F1-score |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 90.25% | 80.85% | 87.56% | 82.44% | 90.90% |
| Random Forest | 91.62% | 83.87% | 88.01% | 85.21% | 91.96% |
| XGBoost | 91.98% | 83.25% | 89.33% | 85.11% | 92.39% |

Random Forest is selected as the final model because it achieved the highest validation macro F1-score among the evaluated configurations.

XGBoost achieved slightly higher accuracy and recall while requiring less model storage. The small difference in macro F1-score does not establish statistically significant superiority.

## 13. Final Model Performance

**Selected Model: Random Forest**

The following results were obtained on the sampled test dataset containing 9,356 records.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 91.26% |
| Macro Precision | 83.22% |
| Macro Recall | 86.91% |
| Macro F1-score | 84.42% |
| Weighted F1-score | 91.58% |
| Balanced Accuracy | 86.91% |
| Macro ROC-AUC | 99.09% |

### Class-wise Performance

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Benign | 85.96% | 90.92% | 88.37% |
| Brute Force | 54.66% | 65.19% | 59.46% |
| DDoS | 100.00% | 99.12% | 99.56% |
| DoS | 99.73% | 99.66% | 99.69% |
| Mirai | 100.00% | 99.60% | 99.80% |
| Recon | 88.82% | 81.70% | 85.11% |
| Spoofing | 91.26% | 81.62% | 86.17% |
| Web | 45.31% | 77.48% | 57.18% |

Brute Force and Web attacks have comparatively lower F1-scores, indicating opportunities for further minority-class performance improvement.

## 14. Explainable AI

### SHAP

SHAP (SHapley Additive exPlanations) is used to explain the contribution of individual features to model predictions.

Implemented features include:

- Global feature importance.
- Class-wise feature importance.
- SHAP beeswarm visualization.
- Local waterfall explanations.
- Individual feature contribution analysis.
- Prediction reconstruction verification.

The global SHAP analysis uses 200 sampled test records.

### Top Five Global SHAP Features

| Feature | Mean Absolute SHAP Value |
|---|---:|
| IAT | 0.052808 |
| rst_count | 0.021836 |
| Header_Length | 0.019410 |
| AVG | 0.018991 |
| Variance | 0.018622 |

### LIME

LIME (Local Interpretable Model-agnostic Explanations) generates local explanations using an interpretable surrogate model.

Implemented features include:

- Individual prediction explanations.
- Feature contribution visualization.
- HTML explanation generation.
- Local surrogate fidelity evaluation.
- Configuration comparison experiments.

For the examined Benign prediction, the Random Forest prediction score was 92.57%, while the baseline LIME configuration achieved a local fidelity R² of approximately 0.3151.

The relatively low fidelity indicates that the examined LIME explanation should be interpreted cautiously.

SHAP is used as the primary explanation technique in the current prototype, while LIME provides supplementary local explanations.

## 15. Interactive Dashboard

The Streamlit dashboard contains seven modules.

| Module | Description |
|---|---|
| Overview | Project summary and performance metrics |
| Dataset Analysis | Dataset characteristics and class distributions |
| Model Performance | Model comparison and evaluation graphs |
| Fault Prediction | Individual network traffic classification |
| Explainable AI | SHAP and LIME explanations |
| Batch Prediction | CSV-based prediction and result downloads |
| About Project | Objectives, methodology and limitations |

## 16. System Testing

The prototype has been tested for the following scenarios:

- Successful model loading.
- Individual prediction.
- Batch CSV prediction.
- Missing feature detection.
- Missing value detection.
- Invalid numerical input detection.
- Dynamic SHAP explanation generation.
- Prediction result downloads.
- Dashboard navigation.
- Class label display.

Python syntax checks and dependency consistency checks were completed successfully.

## 17. Current Limitations

- Evaluation is conducted on a sampled dataset rather than an independent original-distribution holdout.
- Minority classes such as Brute Force and Web require further performance improvement.
- LIME local surrogate fidelity requires further investigation.
- Class category names are supported by third-party evidence, with direct dataset author confirmation pending.
- The system currently supports offline CSV-based network traffic analysis.
- Model prediction scores are not calibrated probabilities.
- Real-world deployment and cross-dataset generalization have not been validated.
- Physical hardware faults are not directly detected.

## 18. Future Scope

- Investigate advanced class-balancing techniques.
- Improve minority-class detection.
- Evaluate performance using an independent original-distribution dataset.
- Integrate real-time IoT network traffic monitoring.
- Explore lightweight models for resource-constrained IoT devices.
- Improve local explanation fidelity.
- Implement prediction probability calibration.
- Evaluate generalization across multiple IoT datasets.
- Explore automated alert generation.

## 19. Conclusion

The proposed system integrates machine learning and Explainable Artificial Intelligence for multiclass IoT network anomaly detection.

Random Forest achieved a test accuracy of 91.26%, macro F1-score of 84.42% and macro ROC-AUC of 99.09% on the sampled evaluation dataset.

The integration of SHAP, LIME and an interactive Streamlit dashboard provides an interpretable academic research prototype for IoT network anomaly detection.

Further independent evaluation is required to establish real-world reliability and generalization.

## 20. References

1. Derived CICIoT2023 Dataset — Mendeley Data  
   https://data.mendeley.com/datasets/x36s52ybfw/1

2. CICIoT2023 Original Research Paper  
   https://www.mdpi.com/1424-8220/23/13/5941

3. Supporting Class Mapping Reference  
   https://github.com/m-adil-tariq/ciciot2023-intrusion-detection

4. Scikit-learn Documentation  
   https://scikit-learn.org/

5. SHAP Documentation  
   https://shap.readthedocs.io/

6. LIME Repository  
   https://github.com/marcotcr/lime

7. XGBoost Documentation  
   https://xgboost.readthedocs.io/

8. Streamlit Documentation  
   https://docs.streamlit.io/

---

**Project Type:** Final Year Major Project

**Domain:** Machine Learning, Explainable Artificial Intelligence, IoT and Cybersecurity

**Project Status:** Core Implementation Completed — Research Validation Pending

**Purpose:** Academic Research and Educational Demonstration