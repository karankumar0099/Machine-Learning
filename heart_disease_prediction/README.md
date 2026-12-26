# Heart Disease Prediction

Intermediate ML project: predict heart disease risk from patient metrics using Random Forest.

## Setup
```bash
cd "C:/Users/Karan/Desktop/Machine Learning/heart_disease_prediction"
pip install -r requirements.txt
```

## Steps
1. Generate sample data: `python create_sample_data.py`
2. Train model: `python train.py`
3. Run app: `streamlit run app.py`

## Files
- `create_sample_data.py` — generates synthetic heart disease CSV
- `data_preprocess.py` — scaling + train/test split
- `train.py` — trains RandomForest and saves model
- `app.py` — Streamlit UI for risk prediction

## Notes
- Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
- Replace `data/heart.csv` with the real UCI Heart Disease dataset (303 records) for production
