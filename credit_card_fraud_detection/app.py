import streamlit as st
import joblib
import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from data_preprocess import load_scaler

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "fraud_model.joblib")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "models", "scaler.joblib")


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    scaler = load_scaler(SCALER_PATH)
    return model, scaler


st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")
st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details to check if it's likely FRAUD or LEGITIMATE.")

st.markdown("### Transaction Features")
amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0, step=1.0)
time_val = st.number_input("Time (seconds since first transaction)", min_value=0.0, value=5000.0, step=100.0)

st.markdown("**PCA features V1–V28** (leave as 0 for typical values)")
v_values = {}
cols = st.columns(4)
for i in range(1, 29):
    with cols[(i - 1) % 4]:
        v_values[f"V{i}"] = st.number_input(f"V{i}", value=0.0, step=0.1, format="%.2f")

if st.button("Check Transaction"):
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        st.error("Model not trained yet. Run `python train.py` first.")
    else:
        model, scaler = load_assets()

        input_dict = {"Time": time_val, "Amount": amount, **v_values}
        input_df = pd.DataFrame([input_dict])
        input_df[["Time", "Amount"]] = scaler.transform(input_df[["Time", "Amount"]])

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1]

        if pred == 1:
            st.error(f"🚨 **FRAUD** detected (risk score: {prob:.2%})")
        else:
            st.success(f"✅ **LEGITIMATE** transaction (risk score: {prob:.2%})")

st.caption("Train the model first: python train.py")
