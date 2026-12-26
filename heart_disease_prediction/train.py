import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from data_preprocess import load_data, prepare_data, save_scaler

os.makedirs("models", exist_ok=True)


def main():
    df = load_data()
    X_train, X_test, y_train, y_test, scaler, feature_cols = prepare_data(df)

    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {acc:.2f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(model, "models/heart_model.joblib")
    save_scaler(scaler, "models/scaler.joblib")
    print("\nSaved models/heart_model.joblib and models/scaler.joblib")


if __name__ == "__main__":
    main()
