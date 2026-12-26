# Customer Segmentation (K-Means Clustering)

Intermediate ML project: unsupervised customer segmentation using K-Means on mall customer data.

## Setup
```bash
cd "C:/Users/Karan/Desktop/Machine Learning/customer_segmentation"
pip install -r requirements.txt
```

## Steps
1. Generate sample data: `python create_sample_data.py`
2. Train model: `python train.py` (auto-selects best k via silhouette score)
3. Run app: `streamlit run app.py`

## Files
- `create_sample_data.py` — generates synthetic mall customer CSV
- `train.py` — K-Means training, optimal-k selection, saves model + scaler
- `app.py` — Streamlit UI: cluster profiles + new-customer prediction

## Notes
- Features: Age, Annual Income, Spending Score
- Best k chosen via silhouette score across k=2..10
