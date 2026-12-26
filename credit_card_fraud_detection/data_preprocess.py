import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import numpy as np


def load_and_preprocess(csv_path="data/creditcard.csv", test_size=0.2, random_state=42):
    df = pd.read_csv(csv_path)
    df = df.dropna()

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Scale Time and Amount
    scaler = StandardScaler()
    X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Class weights for imbalance
    classes = np.array([0, 1])
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight = dict(zip(classes, weights))

    return X_train, X_test, y_train, y_test, class_weight, scaler


def save_scaler(scaler, path="models/scaler.joblib"):
    import os, joblib
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path="models/scaler.joblib"):
    import joblib
    return joblib.load(path)
