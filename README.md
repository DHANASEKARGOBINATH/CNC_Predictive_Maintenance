# CNC Predictive Maintenance Using Machine Learning

## Project Overview
A machine learning-based CNC Predictive Maintenance application that analyzes machine sensor data and predicts potential failure risk.

This project demonstrates how Machine Learning can support industrial maintenance through sensor data analysis, failure prediction, and maintenance recommendations.

## Technologies Used
- Python 3.13
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

## Project Features
- Synthetic CNC sensor dataset generation
- Exploratory Data Analysis (EDA)
- Feature analysis
- Logistic Regression, Random Forest, and XGBoost comparison
- Hyperparameter tuning using GridSearchCV
- Failure probability and threshold analysis
- Model saving using Joblib
- Interactive Streamlit dashboard
- Machine-wise health monitoring
- Sensor trend charts
- Maintenance recommendations
- CSV upload and batch prediction
- Prediction results download

## Sensor Parameters
- Temperature (°C)
- Vibration (mm/s)
- Spindle Load (%)
- Spindle RPM
- Runtime (hours)
- Tool Wear (minutes)

## Machine Types
- CNC-01
- CNC-02
- VMC-01
- HMC-01
- LATHE-01

## Model Evaluation

Random Forest was tuned using GridSearchCV with recall as the optimization metric.

| Metric | Failure Class |
|---|---:|
| Precision | 0.20 |
| Recall | 0.76 |
| F1-score | 0.31 |

These results are from a synthetic demonstration dataset and are not evidence of real-machine prediction performance.

## Installation

Clone the repository:

```bash
git clone https://github.com/DHANASEKARGOBINATH/CNC_Predictive_Maintenance.git
```

Open the project folder:

```bash
cd CNC_Predictive_Maintenance
```

Create virtual environment:

```bash
py -3.13 -m venv .venv
```

Activate environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app/dashboard.py
```

Open:

```text
http://localhost:8501
```

## Project Structure

```text
CNC_Predictive_Maintenance/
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
├── outputs/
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
├── requirements.txt
├── .gitignore
└── README.md
```

## Important Note
This is an educational and portfolio project using synthetic CNC sensor data. The generated failure labels are simulated. The model has not been validated on real industrial machine data and must not be used as a production safety or maintenance decision system without proper validation.

## Author
Developed as a practical Industrial AI / Machine Learning portfolio project.