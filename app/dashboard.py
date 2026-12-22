
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "cnc_failure_model.pkl"
DATA_PATH = BASE_DIR / "data" / "cnc_sensor_data.csv"

SENSOR_COLUMNS = [
    "temperature_c",
    "vibration_mm_s",
    "spindle_load_pct",
    "spindle_rpm",
    "runtime_hours",
    "tool_wear_min"
]

MACHINE_LIST = [
    "CNC-01",
    "CNC-02",
    "VMC-01",
    "HMC-01",
    "LATHE-01"
]

# Keep the threshold consistent with model evaluation.
# Confirm this threshold against your saved model's validation results.
PREDICTION_THRESHOLD = 0.50


# =========================================================
# 2. STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CNC Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. CUSTOM DASHBOARD STYLE
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.dashboard-title {
    font-size: 30px;
    font-weight: 800;
    color: #17365d;
}

.dashboard-subtitle {
    color: #667085;
    font-size: 14px;
}

.section-title {
    font-size: 21px;
    font-weight: 700;
    color: #17365d;
    padding-top: 10px;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #e5e7eb;
    padding: 16px;
    border-radius: 12px;
    box-shadow: 0 2px 6px rgba(0,0,0,0.04);
}

div[data-testid="stMetricValue"] {
    color: #17365d;
    font-weight: 700;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD TRAINED MODEL AND SENSOR DATA
# =========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_sensor_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Sensor dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


try:
    model = load_model()
    sensor_df = load_sensor_data()

except Exception as error:
    st.error(f"Application loading error: {error}")
    st.stop()


# Validate demo dataset
required_dataset_columns = (
    SENSOR_COLUMNS + ["machine_id", "failure"]
)

missing_dataset_columns = [
    column
    for column in required_dataset_columns
    if column not in sensor_df.columns
]

if missing_dataset_columns:
    st.error(
        f"Dataset is missing columns: {missing_dataset_columns}"
    )
    st.stop()


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def predict_failure(data):

    features = data[SENSOR_COLUMNS].copy()

    probabilities = model.predict_proba(features)[:, 1]

    predictions = (
        probabilities >= PREDICTION_THRESHOLD
    ).astype(int)

    return probabilities, predictions


def get_risk_status(probability):

    if probability >= PREDICTION_THRESHOLD:
        return "⚠️ Failure Risk"

    return "✅ Normal"


def get_recommendations(row):

    recommendations = []

    if row["temperature_c"] > 78:
        recommendations.append(
            "Check spindle temperature and cooling system."
        )

    if row["vibration_mm_s"] > 3.8:
        recommendations.append(
            "Inspect spindle bearings, alignment and vibration."
        )

    if row["spindle_load_pct"] > 85:
        recommendations.append(
            "Inspect cutting load, tool condition and spindle."
        )

    if row["tool_wear_min"] > 400:
        recommendations.append(
            "Inspect tool wear and consider tool replacement."
        )

    if not recommendations:
        recommendations.append(
            "No rule-based sensor warning in this demo."
        )

    return recommendations


def validate_uploaded_csv(uploaded_df):

    if uploaded_df.empty:
        return False, "Uploaded CSV is empty."

    missing = [
        column
        for column in SENSOR_COLUMNS
        if column not in uploaded_df.columns
    ]

    if missing:
        return False, f"Missing columns: {missing}"

    numeric_df = uploaded_df[SENSOR_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if numeric_df.isnull().any().any():
        return False, (
            "CSV contains missing or non-numeric sensor values."
        )

    if not np.isfinite(numeric_df.to_numpy()).all():
        return False, "CSV contains infinite or invalid values."

    if (numeric_df < 0).any().any():
        return False, "Sensor values cannot be negative."

    return True, numeric_df


# =========================================================
# 6. DASHBOARD HEADER
# =========================================================

st.markdown(
    '<div class="dashboard-title">'
    '⚙️ CNC Predictive Maintenance Dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Industrial Machine Monitoring | AI Failure Prediction '
    '| Predictive Maintenance'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 7. MACHINE KPI OVERVIEW
# =========================================================

st.markdown(
    '<div class="section-title">🏭 Machine KPI Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Machines",
    len(MACHINE_LIST)
)

col2.metric(
    "AI Model",
    "Random Forest"
)

col3.metric(
    "Monitoring",
    "Demo Mode"
)

col4.metric(
    "Validation Recall",
    "76%"
)

st.caption(
    "76% is the previously measured synthetic test-set recall "
    "for the tuned model. It is not a real-world performance guarantee."
)

st.divider()


# =========================================================
# 8. MACHINE SELECTION
# =========================================================

st.markdown(
    '<div class="section-title">🖥️ Machine Information</div>',
    unsafe_allow_html=True
)

machine_id = st.selectbox(
    "Select CNC Machine",
    MACHINE_LIST
)


# =========================================================
# 9. SENSOR INPUT PARAMETERS
# =========================================================

st.markdown(
    '<div class="section-title">📡 Sensor Parameters</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=150.0,
        value=65.0
    )

    vibration = st.number_input(
        "Vibration (mm/s)",
        min_value=0.0,
        max_value=20.0,
        value=2.5
    )

with col2:

    spindle_load = st.number_input(
        "Spindle Load (%)",
        min_value=0.0,
        max_value=150.0,
        value=60.0
    )

    spindle_rpm = st.number_input(
        "Spindle RPM",
        min_value=0.0,
        max_value=20000.0,
        value=3000.0
    )

with col3:

    runtime = st.number_input(
        "Runtime (hours)",
        min_value=0.0,
        max_value=100000.0,
        value=12.0
    )

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0.0,
        max_value=10000.0,
        value=250.0
    )


# =========================================================
# 10. MAIN MACHINE FAILURE PREDICTION
# =========================================================

st.divider()

if st.button(
    "🔍 Predict Machine Failure",
    type="primary",
    width="stretch"
):

    input_data = pd.DataFrame([{
        "temperature_c": temperature,
        "vibration_mm_s": vibration,
        "spindle_load_pct": spindle_load,
        "spindle_rpm": spindle_rpm,
        "runtime_hours": runtime,
        "tool_wear_min": tool_wear
    }])

    probabilities, predictions = predict_failure(
        input_data
    )

    probability = float(probabilities[0])
    prediction = int(predictions[0])

    st.session_state["last_prediction"] = {
        "machine": machine_id,
        "probability": probability,
        "prediction": prediction
    }


# Display latest prediction
if "last_prediction" in st.session_state:

    result = st.session_state["last_prediction"]

    st.markdown(
        '<div class="section-title">🤖 AI Prediction Result</div>',
        unsafe_allow_html=True
    )

    if result["machine"] != machine_id:
        st.info(
            "Select the machine and click Predict Machine Failure "
            "to calculate a new result."
        )

    else:

        col1, col2 = st.columns(2)

        col1.metric(
            "Machine",
            result["machine"]
        )

        col2.metric(
            "Failure Probability",
            f"{result['probability'] * 100:.2f}%"
        )

        if result["prediction"] == 1:
            st.error("⚠️ FAILURE RISK ALERT")
            st.warning(
                "Inspect machine condition and verify sensor readings."
            )

        else:
            st.success(
                "✅ No Failure Alert at Current Threshold"
            )

st.caption(
    "Educational demo using synthetic training data. "
    "Not validated for real industrial machine diagnosis."
)


# =========================================================
# 11. SENSOR TREND ANALYSIS
# =========================================================

st.divider()

st.markdown(
    '<div class="section-title">📈 CNC Sensor Trend Analysis</div>',
    unsafe_allow_html=True
)

machine_df = sensor_df[
    sensor_df["machine_id"] == machine_id
].copy()

recent_df = machine_df.tail(50)

if recent_df.empty:

    st.warning("No sensor records found for this machine.")

else:

    col1, col2 = st.columns(2)

    with col1:
        st.write("Temperature Trend (°C)")
        st.line_chart(
            recent_df["temperature_c"],
            width="stretch"
        )

    with col2:
        st.write("Vibration Trend (mm/s)")
        st.line_chart(
            recent_df["vibration_mm_s"],
            width="stretch"
        )

    col3, col4 = st.columns(2)

    with col3:
        st.write("Spindle Load Trend (%)")
        st.line_chart(
            recent_df["spindle_load_pct"],
            width="stretch"
        )

    with col4:
        st.write("Tool Wear Trend (minutes)")
        st.line_chart(
            recent_df["tool_wear_min"],
            width="stretch"
        )


# =========================================================
# 12. MACHINE-WISE HEALTH MONITORING
# =========================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '🏭 Machine-wise Health Monitoring'
    '</div>',
    unsafe_allow_html=True
)

machine_results = []

for machine in MACHINE_LIST:

    machine_data = sensor_df[
        sensor_df["machine_id"] == machine
    ].tail(1)

    if machine_data.empty:
        continue

    latest = machine_data[SENSOR_COLUMNS]

    probabilities, predictions = predict_failure(latest)

    probability = float(probabilities[0])
    status = get_risk_status(probability)

    machine_results.append({

        "Machine": machine,

        "Temperature (°C)": round(
            float(latest["temperature_c"].iloc[0]), 2
        ),

        "Vibration (mm/s)": round(
            float(latest["vibration_mm_s"].iloc[0]), 2
        ),

        "Spindle Load (%)": round(
            float(latest["spindle_load_pct"].iloc[0]), 2
        ),

        "Tool Wear (min)": round(
            float(latest["tool_wear_min"].iloc[0]), 2
        ),

        "Failure Probability (%)": round(
            probability * 100, 2
        ),

        "AI Status": status
    })


results_df = pd.DataFrame(machine_results)

st.dataframe(
    results_df,
    width="stretch",
    hide_index=True
)


# =========================================================
# 13. AI MAINTENANCE RECOMMENDATIONS
# =========================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '🛠️ AI Maintenance Recommendations'
    '</div>',
    unsafe_allow_html=True
)

for machine in MACHINE_LIST:

    machine_data = sensor_df[
        sensor_df["machine_id"] == machine
    ].tail(1)

    if machine_data.empty:
        continue

    row = machine_data.iloc[0]

    sensor_input = row[SENSOR_COLUMNS].to_frame().T

    probabilities, predictions = predict_failure(
        sensor_input
    )

    probability = float(probabilities[0])

    recommendations = get_recommendations(row)

    with st.expander(f"Machine: {machine}"):

        st.metric(
            "Demo Model Score",
            f"{probability * 100:.2f}%"
        )

        for recommendation in recommendations:
            st.warning(recommendation)

        st.caption(
            "These are rule-based suggestions, not confirmed "
            "machine faults."
        )


# =========================================================
# 14. CSV UPLOAD AND BATCH PREDICTION
# =========================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '📂 Upload CNC Sensor Data'
    '</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload CNC Sensor CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        raw_df = pd.read_csv(uploaded_file)

        is_valid, validation_result = validate_uploaded_csv(
            raw_df
        )

        if not is_valid:

            st.error(validation_result)

        else:

            uploaded_df = validation_result

            probabilities, predictions = predict_failure(
                uploaded_df
            )

            result_df = uploaded_df.copy()

            result_df["Failure Probability (%)"] = (
                probabilities * 100
            ).round(2)

            result_df["AI Prediction"] = [
                "Failure Risk" if prediction == 1 else "Normal"
                for prediction in predictions
            ]

            st.success(
                f"CSV prediction completed! "
                f"Total records: {len(result_df)}"
            )

            st.dataframe(
                result_df,
                width="stretch",
                hide_index=True
            )

            csv_data = result_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="⬇️ Download Prediction Results",
                data=csv_data,
                file_name="cnc_prediction_results.csv",
                mime="text/csv",
                width="stretch"
            )

    except Exception as error:

        st.error(
            f"CSV processing error: {error}"
        )


# =========================================================
# 15. FOOTER
# =========================================================

st.divider()

st.caption(
    "CNC Predictive Maintenance | Industrial AI / ML Portfolio Project"
)

st.caption(
    "Demo dataset contains synthetic records. "
    "Validate with real machine sensor and failure-history data "
    "before any operational use."
)
