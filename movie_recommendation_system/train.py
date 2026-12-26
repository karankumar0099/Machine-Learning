import os
import joblib
import pandas as pd

from recommender import load_data, train_model, get_recommendations

os.makedirs("models", exist_ok=True)


def main():
    ratings_df, movies_df = load_data()
    algo = train_model(ratings_df)

    joblib.dump(algo, "models/svd_model.joblib")
    movies_df.to_csv("models/movies.csv", index=False)
    ratings_df.to_csv("models/ratings.csv", index=False)

    # Demo: recommend for user U1
    recs = get_recommendations(algo, "U1", movies_df, ratings_df, top_n=5)
    print("\nTop 5 recommendations for U1:")
    for _, r in recs.iterrows():
        print(f"  {r['title']} ({r['genre']}) — predicted {r['predicted_rating']:.1f}/5")

    print("\nSaved models/svd_model.joblib, models/movies.csv, models/ratings.csv")


if __name__ == "__main__":
    main()
