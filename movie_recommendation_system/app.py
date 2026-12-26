import streamlit as st
import joblib
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from recommender import get_recommendations

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "svd_model.joblib")
MOVIES_PATH = os.path.join(os.path.dirname(__file__), "models", "movies.csv")
RATINGS_PATH = os.path.join(os.path.dirname(__file__), "models", "ratings.csv")


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    movies = pd.read_csv(MOVIES_PATH)
    ratings = pd.read_csv(RATINGS_PATH)
    return model, movies, ratings


st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬")
st.title("🎬 Movie Recommendation System")
st.write("Get personalized movie recommendations based on your ratings.")

if not (os.path.exists(MODEL_PATH) and os.path.exists(MOVIES_PATH) and os.path.exists(RATINGS_PATH)):
    st.error("Model not trained yet. Run `python train.py` first.")
else:
    model, movies_df, ratings_df = load_assets()

    user_ids = sorted(ratings_df["userId"].unique())
    user_id = st.selectbox("Select User ID:", user_ids, index=0)

    top_n = st.slider("Number of recommendations:", 1, 20, 5)

    if st.button("Get Recommendations"):
        recs = get_recommendations(model, user_id, movies_df, ratings_df, top_n=top_n)
        if recs.empty:
            st.warning("No recommendations available for this user.")
        else:
            st.subheader(f"Top {top_n} recommendations for {user_id}:")
            for _, r in recs.iterrows():
                st.write(f"**{r['title']}** ({r['genre']}) — ⭐ {r['predicted_rating']:.1f}/5")

    st.markdown("---")
    st.subheader("Your rated movies")
    user_ratings = ratings_df[ratings_df["userId"] == user_id].merge(movies_df, on="movieId")
    if user_ratings.empty:
        st.write("No ratings yet.")
    else:
        for _, r in user_ratings.iterrows():
            st.write(f"**{r['title']}** ({r['genre']}) — rated {r['rating']}/5")

st.caption("Train the model first: python train.py")
