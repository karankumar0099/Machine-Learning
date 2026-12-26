import streamlit as st
import joblib
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))
from train import (
    load_data, prepare_features, find_optimal_k, train_model,
    save_model, load_model, predict_cluster,
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "kmeans_model.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "mall_customers.csv")


st.set_page_config(page_title="Customer Segmentation", page_icon="👥")
st.title("👥 Customer Segmentation (K-Means)")
st.write("Segment mall customers by Age, Income, and Spending Score.")

if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
    st.error("Model not trained yet. Run `python train.py` first.")
else:
    model, scaler = load_model(MODEL_DIR)
    df = load_data(DATA_PATH)
    _, X_scaled, _, _ = prepare_features(df)

    cluster_labels = model.predict(X_scaled)
    df["Cluster"] = cluster_labels

    st.subheader("Cluster Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="Cluster", data=df, ax=ax, palette="viridis")
    st.pyplot(fig)

    st.subheader("Cluster Profiles (avg Age, Income, Spending)")
    profile = df.groupby("Cluster")[["Age", "AnnualIncome", "SpendingScore"]].mean().round(1)
    st.dataframe(profile)

    st.markdown("---")
    st.subheader("Predict Cluster for a New Customer")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", 18, 70, 35)
    with c2:
        income = st.number_input("Annual Income (k$)", 15, 150, 60)
    with c3:
        spending = st.number_input("Spending Score (1-100)", 1, 99, 50)

    if st.button("Predict Cluster"):
        cluster = predict_cluster(model, scaler, age, income, spending)
        st.success(f"This customer belongs to **Cluster {cluster}**")
        st.info(profile.loc[cluster].to_dict())

st.caption("Train the model first: python train.py")
