import pandas as pd
import numpy as np

np.random.seed(42)

users = [f"U{i}" for i in range(1, 101)]
movies = [
    ("M1", "The Matrix", "Sci-Fi"),
    ("M2", "Inception", "Sci-Fi"),
    ("M3", "Interstellar", "Sci-Fi"),
    ("M4", "Titanic", "Romance"),
    ("M5", "The Notebook", "Romance"),
    ("M6", "Pride & Prejudice", "Romance"),
    ("M7", "The Godfather", "Crime"),
    ("M8", "The Dark Knight", "Crime"),
    ("M9", "Pulp Fiction", "Crime"),
    ("M10", "Toy Story", "Animation"),
    ("M11", "Frozen", "Animation"),
    ("M12", "Spirited Away", "Animation"),
    ("M13", "Avengers: Endgame", "Action"),
    ("M14", "John Wick", "Action"),
    ("M15", "Mad Max: Fury Road", "Action"),
    ("M16", "Parasite", "Thriller"),
    ("M17", "Gone Girl", "Thriller"),
    ("M18", "Se7en", "Thriller"),
    ("M19", "Forrest Gump", "Drama"),
    ("M20", "The Shawshank Redemption", "Drama"),
]

movie_ids = [m[0] for m in movies]
movie_titles = {m[0]: m[1] for m in movies}
movie_genres = {m[0]: m[2] for m in movies}

rows = []
for u in users:
    n_rated = np.random.randint(3, 12)
    rated = np.random.choice(movie_ids, size=n_rated, replace=False)
    for m in rated:
        base = 3.5 if movie_genres[m] in ("Sci-Fi", "Crime", "Drama") else 3.0
        rating = np.clip(np.random.normal(base, 1.0), 1, 5)
        rows.append({"userId": u, "movieId": m, "rating": round(float(rating), 1)})

df = pd.DataFrame(rows)
import os
os.makedirs("data", exist_ok=True)
df.to_csv("data/ratings.csv", index=False)

movies_df = pd.DataFrame([{"movieId": m[0], "title": m[1], "genre": m[2]} for m in movies])
movies_df.to_csv("data/movies.csv", index=False)

print(f"Saved {len(df)} ratings for {len(users)} users x {len(movies)} movies")
