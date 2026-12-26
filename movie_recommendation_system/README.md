# Movie Recommendation System

Intermediate ML project: collaborative filtering using SVD (Surprise library) to recommend movies based on user ratings.

## Setup
```bash
cd "C:/Users/Karan/Desktop/Machine Learning/movie_recommendation_system"
pip install -r requirements.txt
```

## Steps
1. Generate sample data: `python create_sample_data.py`
2. Train model: `python train.py`
3. Run app: `streamlit run app.py`

## Files
- `create_sample_data.py` — generates synthetic user-movie ratings CSV
- `recommender.py` — SVD training + recommendation logic
- `train.py` — trains model and saves artifacts
- `app.py` — Streamlit UI for recommendations

## Notes
- Uses Surprise's SVD algorithm (matrix factorization)
- Replace `data/ratings.csv` with the MovieLens dataset for real-world use
