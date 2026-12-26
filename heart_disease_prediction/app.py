import streamlit as st
import joblib
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data_preprocess import load_scaler

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "heart_model.joblib")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "models", "scaler.joblib")


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    scaler = load_scaler(SCALER_PATH)
    return model, scaler


st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")
st.title("❤️ Heart Disease Prediction")
st.write("Enter patient details to predict heart disease risk.")

FEATURES = [
    ("age", "Age", 29, 77, 50),
    ("sex", "Sex (0=Female, 1=Male)", 0, 1, 1),
    ("cp", "Chest Pain Type (0-3)", 0, 3, 1),
    ("trestbps", "Resting Blood Pressure (mmHg)", 94, 200, 130),
    ("chol", "Serum Cholesterol (mg/dl)", 126, 564, 220),
    ("fbs", "Fasting Blood Sugar > 120 (0=No, 1=Yes)", 0, 1, 0),
    ("restecg", "Resting ECG (0-2)", 0, 2, 0),
    ("thalach", "Max Heart Rate Achieved", 71, 202, 150),
    ("exang", "Exercise Induced Angina (0=No, 1=Yes)", 0, 1, 0),
    ("oldpeak", "ST Depression (0.0-6.2)", 0.0, 6.2, 1.0),
    ("slope", "ST Slope (0-2)", 0, 2, 1),
    ("ca", "Major Vessels Colored (0-4)", 0, 4, 0),
    ("thal", "Thalassemia (0-3)", 0, 3, 2),
]

if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
    st.error("Model not trained yet. Run `python train.py` first.")
else:
    model, scaler = load_assets()

    st.subheader("Patient Details")
    values = {}
    cols = st.columns(3)
    for i, (key, label, mn, mx, default) in enumerate(FEATURES):
        with cols[i % 3]:
            if key == "oldpeak":
                values[key] = st.number_input(label, min_value=float(mn), max_value=float(mx), value=float(default), step=0.1)
            else:
                values[key] = st.number_input(label, min_value=int(mn), max_value=int(mx), value=int(default))

    if st.button("Predict"):
        X = np.array([[values[k] for k, _, _, _, _ in FEATURES]], dtype=float)
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0][1]

        if pred == 1:
            st.error(f"🚨 **Heart Disease Risk Detected** ({prob:.1%} probability)")
        else:
            st.success(f"✅ **Low Risk** ({(1-prob):.1%} probability)")

st.caption("Train the model first: python train.py")
