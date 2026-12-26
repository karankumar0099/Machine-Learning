import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split as surprise_split
from surprise import accuracy


def load_data(ratings_path="data/ratings.csv", movies_path="data/movies.csv"):
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    return ratings, movies


def train_model(ratings):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
    trainset, testset = surprise_split(data, test_size=0.25, random_state=42)

    algo = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
    algo.fit(trainset)

    predictions = algo.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)
    mae = accuracy.mae(predictions, verbose=False)
    print(f"RMSE: {rmse:.3f}, MAE: {mae:.3f}")

    return algo


def get_recommendations(algo, userId, movies_df, ratings_df, top_n=10):
    rated_movies = set(ratings_df[ratings_df["userId"] == userId]["movieId"])
    all_movies = set(movies_df["movieId"])
    unrated = all_movies - rated_movies

    preds = []
    for m in unrated:
        pred = algo.predict(userId, m)
        preds.append((m, pred.est))

    preds.sort(key=lambda x: x[1], reverse=True)
    top = preds[:top_n]
    result = movies_df[movies_df["movieId"].isin([m for m, _ in top])].copy()
    result["predicted_rating"] = result["movieId"].map(dict(top))
    return result.sort_values("predicted_rating", ascending=False)
