import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def load_data(csv_path="data/mall_customers.csv"):
    df = pd.read_csv(csv_path)
    return df


def prepare_features(df):
    feature_cols = ["Age", "AnnualIncome", "SpendingScore"]
    X = df[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X, X_scaled, scaler, feature_cols


def find_optimal_k(X_scaled, max_k=10):
    inertias = []
    silhouettes = []
    k_range = range(2, max_k + 1)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    return list(k_range), inertias, silhouettes


def train_model(X_scaled, k=5):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    return kmeans, labels, score


def save_model(model, scaler, path="models/"):
    os.makedirs(path, exist_ok=True)
    joblib.dump(model, os.path.join(path, "kmeans_model.joblib"))
    joblib.dump(scaler, os.path.join(path, "scaler.joblib"))


def load_model(path="models/"):
    model = joblib.load(os.path.join(path, "kmeans_model.joblib"))
    scaler = joblib.load(os.path.join(path, "scaler.joblib"))
    return model, scaler


def predict_cluster(model, scaler, age, income, spending):
    X = np.array([[age, income, spending]])
    X_scaled = scaler.transform(X)
    cluster = model.predict(X_scaled)[0]
    return cluster


def main():
    os.makedirs("models", exist_ok=True)
    df = load_data()
    X, X_scaled, scaler, feature_cols = prepare_features(df)

    k_range, inertias, silhouettes = find_optimal_k(X_scaled, max_k=10)
    best_k = int(k_range[int(np.argmax(silhouettes))])
    print(f"Best k by silhouette: {best_k}")
    for k, sil in zip(k_range, silhouettes):
        print(f"  k={k}: silhouette={sil:.3f}")

    model, labels, score = train_model(X_scaled, k=best_k)
    print(f"Silhouette score (k={best_k}): {score:.3f}")

    save_model(model, scaler, "models/")
    print("Saved models/kmeans_model.joblib and models/scaler.joblib")


if __name__ == "__main__":
    main()
