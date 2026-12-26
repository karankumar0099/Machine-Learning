# Credit Card Fraud Detection

Intermediate ML project: detect fraudulent credit card transactions using XGBoost with class-imbalance handling.

## Setup
```bash
cd "C:/Users/Karan/Desktop/Machine Learning/credit_card_fraud_detection"
pip install -r requirements.txt
```

## Steps
1. Generate sample data: `python create_sample_data.py`
2. Train model: `python train.py`
3. Run app: `streamlit run app.py`

## Files
- `create_sample_data.py` — generates synthetic credit card transaction CSV
- `data_preprocess.py` — scaling + train/test split + class weights
- `train.py` — trains XGBoost (falls back to RandomForest) and saves model
- `app.py` — Streamlit UI for fraud prediction

## Notes
- Dataset is highly imbalanced (~2% fraud) — `scale_pos_weight` handles this
- Replace `data/creditcard.csv` with the real Kaggle dataset for production use
