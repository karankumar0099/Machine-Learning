import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from data_preprocess import prepare_data, save_vectorizer

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)


def main():
    X_train, X_test, y_train, y_test, vectorizer = prepare_data("data/sample_news.csv")

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.2f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(model, "models/fake_news_model.joblib")
    save_vectorizer(vectorizer, "models/vectorizer.joblib")
    print("\nSaved models/fake_news_model.joblib and models/vectorizer.joblib")


if __name__ == "__main__":
    main()
