# Spam SMS Detection

Intermediate ML project: classify SMS messages as SPAM or HAM using Naive Bayes + TF-IDF.

## Setup
```bash
cd "C:/Users/Karan/Desktop/Machine Learning/spam_sms_detection"
pip install -r requirements.txt
```

## Steps
1. Generate sample data: `python create_sample_data.py`
2. Train model: `python train.py`
3. Run app: `streamlit run app.py`

## Files
- `create_sample_data.py` — generates synthetic spam/ham SMS CSV
- `data_preprocess.py` — text cleaning + TF-IDF vectorization
- `train.py` — trains MultinomialNB and saves model
- `app.py` — Streamlit UI for spam detection

## Notes
- Dataset is small (30 messages) for demo — replace `data/spam.csv` with the real UCI Spam SMS dataset (5574 messages) for production accuracy
