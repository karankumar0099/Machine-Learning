# Fake News Detection

Intermediate ML project: classify news headlines/articles as REAL or FAKE using TF-IDF + PassiveAggressiveClassifier.

## Setup
```bash
cd "C:/Users/Karan/Desktop/Machine Learning/fake_news_detection"
pip install -r requirements.txt
```

## Steps
1. Create sample data: `python create_sample_data.py`
2. Train model: `python train.py`
3. Run app: `streamlit run app.py`

## Files
- `create_sample_data.py` — generates a small labeled CSV
- `data_preprocess.py` — text cleaning + TF-IDF vectorization
- `train.py` — trains and saves the model
- `app.py` — Streamlit UI for predictions
