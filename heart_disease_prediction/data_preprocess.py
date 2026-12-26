import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


def load_data(csv_path="data/heart.csv"):
    df = pd.read_csv(csv_path)
    return df


def prepare_data(df, test_size=0.2, random_state=42):
    X = df.drop("target", axis=1)
    y = df["target"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
    )

    return X_train, X_test, y_train, y_test, scaler, list(X.columns)


def save_scaler(scaler, path="models/scaler.joblib"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path="models/scaler.joblib"):
    return joblib.load(path)
