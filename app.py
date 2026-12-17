
import streamlit as st
import keras
import numpy as np
import pandas as pd
import joblib
import os

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Solar Power Generation Prediction",
    page_icon="☀️",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #f5f8fc;
}

.main-title {
    text-align: center;
    color: #1f4e79;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #555;
    font-size: 18px;
}

.prediction-box {
    background-color: #e8f5e9;
    padding: 25px;
    border-radius: 12px;
    text-align: center;
    border: 2px solid #4caf50;
}

.prediction-value {
    font-size: 32px;
    font-weight: bold;
    color: #1b5e20;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# FILE PATHS
# ==================================================

MODEL_PATH = "solar_optuna_ann.keras"
FEATURE_PATH = "solar_feature_names.pkl"
PREPROCESSOR_PATH = "solar_preprocessor.pkl"

# ==================================================
# LOAD FEATURE NAMES
# ==================================================

@st.cache_data
def load_feature_names():
    return joblib.load(FEATURE_PATH)

# ==================================================
# LOAD ANN MODEL
# ==================================================

@st.cache_resource
def load_ann_model():
    return keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

# ==================================================
# LOAD PREPROCESSOR
# ==================================================

@st.cache_resource
def load_preprocessor():
    return joblib.load(PREPROCESSOR_PATH)

# ==================================================
# CHECK REQUIRED FILES
# ==================================================

required_files = [
    MODEL_PATH,
    FEATURE_PATH,
    PREPROCESSOR_PATH
]

missing_files = [
    file for file in required_files
    if not os.path.exists(file)
]

if missing_files:
    st.error("Required files are missing.")

    st.stop()

# ==================================================
# LOAD FILES
# ==================================================

try:
    model = load_ann_model()
    preprocessor = load_preprocessor()
    feature_names = load_feature_names()

except Exception:
    st.stop()

# ==================================================
# TITLE
# ==================================================

st.markdown(
    '<div class="main-title">☀️ Solar Power Generation Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">ANN Model with Optuna Hyperparameter Optimization</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# ==================================================
# INPUT SECTION
# ==================================================

st.subheader("Enter Solar Panel Input Details")

st.write(
    "Enter the values for the following features "
    "to predict solar power generation."
)

input_values = []

# ==================================================
# INPUT FORM
# ==================================================

with st.form("solar_prediction_form"):

    columns = st.columns(3)

    for i, feature in enumerate(feature_names):

        with columns[i % 3]:

            value = st.number_input(
                label=str(feature),
                value=0.0,
                format="%.4f",
                key=f"feature_{i}"
            )

            input_values.append(value)

    st.write("")

    predict_button = st.form_submit_button(
        "☀️ Predict Solar Power Generation",
        use_container_width=True
    )

# ==================================================
# PREDICTION
# ==================================================

if predict_button:

    try:

        input_data = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        processed_input = preprocessor.transform(input_data)

        prediction = model.predict(
            processed_input,
            verbose=0
        )

        predicted_value = float(
            np.asarray(prediction).reshape(-1)[0]
        )

        # ==========================================
        # PREDICTION RESULT
        # ==========================================

        st.divider()

        st.subheader("Prediction Result")

        st.markdown(
            f"""
            <div class="prediction-box">
                <div>Predicted Solar Power Generation</div>
                <div class="prediction-value">
                    {predicted_value:.4f}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write("")

        st.metric(
            label="Predicted Solar Energy Output",
            value=f"{predicted_value:.4f}"
        )

        # ==========================================
        # INPUT VALUES
        # ==========================================

        st.subheader("Entered Feature Values")

        st.dataframe(
            input_data,
            use_container_width=True
        )

    except Exception:
        st.error(
            "Prediction failed. Please check your input values "
            "and preprocessing configuration."
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    "<center>Solar Power Generation Prediction | ANN + Optuna</center>",
    unsafe_allow_html=True
)
