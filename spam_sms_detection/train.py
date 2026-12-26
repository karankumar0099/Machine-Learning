import os
import joblib
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from data_preprocess import load_data, prepare_data, save_vectorizer

os.makedirs("models", exist_ok=True)


def main():
    df = load_data()
    X_train, X_test, y_train, y_test, vectorizer = prepare_data(df)

    model = MultinomialNB(alpha=0.5)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.2f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(model, "models/spam_model.joblib")
    save_vectorizer(vectorizer, "models/vectorizer.joblib")
    print("\nSaved models/spam_model.joblib and models/vectorizer.joblib")


if __name__ == "__main__":
    main()
