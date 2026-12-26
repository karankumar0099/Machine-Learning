import streamlit as st
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from data_preprocess import clean_text, load_vectorizer

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "fake_news_model.joblib")
VEC_PATH = os.path.join(os.path.dirname(__file__), "models", "vectorizer.joblib")


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    vectorizer = load_vectorizer(VEC_PATH)
    return model, vectorizer


st.set_page_config(page_title="Fake News Detector", page_icon="📰")
st.title("📰 Fake News Detector")
st.write("Paste a news headline or article snippet below to check if it's likely REAL or FAKE.")

user_input = st.text_area("Enter news text:", height=150, placeholder="e.g. Scientists discover new deep-sea species")

if st.button("Check"):
    if not user_input.strip():
        st.warning("Please enter some text first.")
    elif not (os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH)):
        st.error("Model not trained yet. Run `python train.py` first.")
    else:
        model, vectorizer = load_assets()
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]

        if pred == "FAKE":
            st.error(f"🚫 Prediction: **FAKE** news")
        else:
            st.success(f"✅ Prediction: **REAL** news")

st.caption("Train the model first: python train.py")
