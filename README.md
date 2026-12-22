# ⚙️ CNC Predictive Maintenance Using Machine Learning

**Industrial AI | Machine Learning | Predictive Maintenance | CNC Machine Monitoring**

---

## 1. Project Overview

CNC Predictive Maintenance is a Machine Learning-based industrial monitoring application designed to analyze CNC machine sensor parameters and estimate potential machine failure risk.

The project demonstrates how Artificial Intelligence and Machine Learning can support industrial maintenance by analyzing sensor data, identifying abnormal patterns, estimating failure probability, and providing maintenance recommendations.

An interactive Streamlit dashboard allows users to monitor machine parameters, perform AI-based predictions, analyze sensor trends, and upload CSV files for batch prediction.

**Project Type:** Industrial AI / Machine Learning Portfolio Project

**Application:** CNC Machine Predictive Maintenance

**Development Language:** Python 3.13

**Dataset:** Synthetic CNC Sensor Dataset

---

## 2. Project Objectives

The main objectives are:

- Develop a practical Industrial AI/ML application.
- Analyze CNC machine sensor data.
- Compare different Machine Learning classification algorithms.
- Identify potential machine failure risk.
- Improve model performance using hyperparameter tuning.
- Develop an interactive machine monitoring dashboard.
- Generate maintenance recommendations from sensor conditions.
- Support CSV-based batch prediction.
- Establish a foundation for future real-time CNC data integration.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.13 | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| XGBoost | Gradient boosting classification |
| Streamlit | Interactive dashboard |
| Joblib | Model serialization |
| Jupyter Notebook | Data science experimentation |
| Git | Version control |
| GitHub | Project hosting |

---

## 4. Project Features

### 4.1 Dataset Generation
- Generate synthetic CNC machine sensor data.
- Create multiple machine records.
- Generate simulated failure labels.
- Store the dataset in CSV format.

### 4.2 Exploratory Data Analysis
- Dataset shape and information.
- Data type analysis.
- Missing value analysis.
- Statistical summary.
- Failure class distribution.
- Sensor correlation analysis.
- Data visualization.

### 4.3 Feature Analysis
- Temperature analysis.
- Vibration analysis.
- Spindle load analysis.
- Spindle RPM analysis.
- Runtime analysis.
- Tool wear analysis.
- Feature correlation with failure labels.

### 4.4 Machine Learning Models

The following classification algorithms are explored:

1. Logistic Regression
2. Random Forest Classifier
3. XGBoost Classifier

### 4.5 Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Threshold comparison

### 4.6 Hyperparameter Tuning

Random Forest hyperparameters are optimized using GridSearchCV.

Parameters explored:

- Number of estimators
- Maximum tree depth
- Minimum samples split
- Minimum samples leaf

Recall is used as the cross-validation optimization metric.

### 4.7 Predictive Maintenance Dashboard

The Streamlit dashboard provides:

- Machine selection.
- Sensor parameter inputs.
- AI failure probability estimation.
- Machine-wise health monitoring.
- Sensor trend visualization.
- Maintenance recommendations.
- CSV upload and batch prediction.
- Prediction result download.

---

## 5. CNC Sensor Parameters

The project uses six sensor features.

| Sensor Parameter | Column Name | Unit |
|---|---|---|
| Temperature | temperature_c | °C |
| Vibration | vibration_mm_s | mm/s |
| Spindle Load | spindle_load_pct | % |
| Spindle RPM | spindle_rpm | RPM |
| Runtime | runtime_hours | Hours |
| Tool Wear | tool_wear_min | Minutes |

---

## 6. Machine Types

The demonstration dataset contains five machine identifiers:

| Machine ID | Machine Category |
|---|---|
| CNC-01 | CNC Machine |
| CNC-02 | CNC Machine |
| VMC-01 | Vertical Machining Centre |
| HMC-01 | Horizontal Machining Centre |
| LATHE-01 | CNC Turning Machine |

These are demonstration identifiers, not verified production machine records.

---

## 7. Machine Learning Workflow

The project follows this workflow:

1. Synthetic dataset generation.
2. Exploratory Data Analysis.
3. Feature analysis.
4. Data preparation.
5. Train-test split.
6. Model training.
7. Model comparison.
8. Threshold analysis.
9. Hyperparameter tuning.
10. Model evaluation.
11. Model saving.
12. Streamlit dashboard development.
13. CSV batch prediction.

---

## 8. Model Performance

### Initial Model Comparison

| Model | Accuracy | Failure Precision | Failure Recall | Failure F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 66.2% | 13.7% | 55.9% | 22.0% |
| Random Forest | 82.0% | 23.6% | 50.0% | 32.1% |
| XGBoost | 91.8% | 53.8% | 20.6% | 29.8% |

### Tuned Random Forest Model

Random Forest was optimized using GridSearchCV with recall as the scoring metric.

Selected parameters:

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| max_depth | 4 |
| min_samples_split | 2 |
| min_samples_leaf | 1 |
| class_weight | balanced |

### Tuned Model Test Results

| Metric | Normal Class | Failure Class |
|---|---:|---:|
| Precision | 0.97 | 0.20 |
| Recall | 0.71 | 0.76 |
| F1-score | 0.82 | 0.31 |

**Test Accuracy:** 71%

**Failure Recall:** 76%

**Cross-validation Recall:** 70.9%

These values represent the previously obtained synthetic dataset experiment. They are not real industrial performance measurements.

---

## 9. Project Folder Structure

```text
CNC_Predictive_Maintenance/
│
├── .venv/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── cnc_sensor_data.csv
│   └── test_cnc_sensor.csv
│
├── models/
│   └── cnc_failure_model.pkl
│
├── notebooks/
│
├── outputs/
│   ├── failure_distribution.png
│   ├── sensor_correlation.png
│   └── temperature_vs_failure.png
│
├── src/
│   ├── generate_dataset.py
│   ├── eda_analysis.py
│   ├── feature_analysis.py
│   ├── train_models.py
│   ├── threshold_analysis.py
│   ├── hyperparameter_tuning.py
│   └── save_best_model.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 10. Installation and Setup

### Step 1: Clone the GitHub Repository

```bash
git clone https://github.com/DHANASEKARGOBINATH/CNC_Predictive_Maintenance.git
```

### Step 2: Navigate to Project Folder

```bash
cd CNC_Predictive_Maintenance
```

### Step 3: Create Virtual Environment

```powershell
py -3.13 -m venv .venv
```

### Step 4: Activate Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

### Step 5: Install Required Packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 11. Dataset Generation and Model Training

Run the following commands from the project root folder.

### Generate Dataset

```bash
python src/generate_dataset.py
```

### Exploratory Data Analysis

```bash
python src/eda_analysis.py
```

### Feature Analysis

```bash
python src/feature_analysis.py
```

### Train Machine Learning Models

```bash
python src/train_models.py
```

### Analyze Prediction Thresholds

```bash
python src/threshold_analysis.py
```

### Hyperparameter Tuning

```bash
python src/hyperparameter_tuning.py
```

### Save Best Model

```bash
python src/save_best_model.py
```

The trained model is saved as:

```text
models/cnc_failure_model.pkl
```

**Note:** The model file must be generated before running the dashboard.

---

## 12. Run the Streamlit Application

Execute:

```bash
streamlit run app/dashboard.py
```

Open the application in your browser:

http://localhost:8501

---

## 13. Dashboard Modules

### Module 1: Machine KPI Overview
Displays machine count, model information and monitoring mode.

### Module 2: Machine Sensor Inputs
Allows users to enter:
- Temperature
- Vibration
- Spindle Load
- Spindle RPM
- Runtime
- Tool Wear

### Module 3: AI Failure Prediction
Displays the estimated failure probability and classification based on the configured threshold.

### Module 4: Sensor Trend Analysis
Displays historical demonstration sensor trends for:
- Temperature
- Vibration
- Spindle Load
- Tool Wear

### Module 5: Machine-wise Health Monitoring
Displays the latest available demonstration record and model prediction for each machine.

### Module 6: Maintenance Recommendations
Displays rule-based recommendations based on configured sensor thresholds.

### Module 7: CSV Batch Prediction
Allows users to upload a CSV file, calculate predictions for multiple records, and download the results.

---

## 14. CSV Upload Format

The uploaded CSV must contain the following columns:

```csv
temperature_c,vibration_mm_s,spindle_load_pct,spindle_rpm,runtime_hours,tool_wear_min
85,4.5,90,3000,15,450
65,2.5,60,3000,12,250
90,5.2,95,2500,20,480
55,1.8,45,4000,8,100
```

The application validates required columns and numeric values before prediction.

The output contains:

- Original sensor parameters.
- Failure probability percentage.
- AI prediction classification.

---

## 15. Important Technical Limitations

This project currently uses synthetic CNC sensor data.

Failure labels are generated using simulated rules and do not represent actual recorded machine failures.

The model has not been validated using:
- Real CNC controller data.
- Actual machine failure histories.
- Confirmed maintenance records.
- Long-term machine operating data.

A high failure recall on synthetic data does not guarantee real-world predictive performance.

The application is intended for education, experimentation and portfolio demonstration.

It must not be used as a production safety system or as the sole basis for maintenance decisions.

---

## 16. Future Improvements

### Real-time CNC Data Integration
- FANUC FOCAS connectivity.
- Siemens CNC OPC UA integration.
- Mitsubishi CNC communication.
- Delta PLC communication.
- Industrial Ethernet data acquisition.

### Advanced Predictive Maintenance
- Real-time vibration monitoring.
- Spindle temperature monitoring.
- Bearing condition analysis.
- Tool wear prediction.
- Remaining Useful Life (RUL) estimation.
- Anomaly detection.

### Industrial Dashboard Improvements
- Live machine status.
- Real-time WebSocket communication.
- Machine alarm history.
- Production monitoring.
- Maintenance history.
- Department-wise KPI monitoring.
- Database integration.
- User authentication and access control.

---

## 17. Author and Repository

**Project:** CNC Predictive Maintenance Using Machine Learning

**Domain:** Industrial AI / Data Science / Machine Learning

**GitHub Repository:**

https://github.com/DHANASEKARGOBINATH/CNC_Predictive_Maintenance

---

## 18. Conclusion

This project demonstrates a practical application of Machine Learning in industrial CNC predictive maintenance.

It covers the complete learning workflow from synthetic sensor dataset generation and exploratory analysis to model training, evaluation, hyperparameter tuning and interactive dashboard development.

The project provides a foundation for future integration with real CNC controllers, industrial PLC systems and production monitoring platforms.