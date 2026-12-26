import streamlit as st
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from data_preprocess import clean_text, load_vectorizer

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "spam_model.joblib")
VEC_PATH = os.path.join(os.path.dirname(__file__), "models", "vectorizer.joblib")


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    vectorizer = load_vectorizer(VEC_PATH)
    return model, vectorizer


st.set_page_config(page_title="Spam SMS Detector", page_icon="📱")
st.title("📱 Spam SMS Detector")
st.write("Paste a message below to check if it's SPAM or HAM.")

user_input = st.text_area("Enter message:", height=150, placeholder="e.g. WINNER!! Click here to claim your free prize")

if st.button("Check"):
    if not user_input.strip():
        st.warning("Please enter a message first.")
    elif not (os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH)):
        st.error("Model not trained yet. Run `python train.py` first.")
    else:
        model, vectorizer = load_assets()
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        confidence = max(prob) * 100

        if pred == "spam":
            st.error(f"🚫 **SPAM** detected ({confidence:.1f}% confidence)")
        else:
            st.success(f"✅ **HAM** (legitimate) ({confidence:.1f}% confidence)")

st.caption("Train the model first: python train.py")
