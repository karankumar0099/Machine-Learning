import os
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve

from data_preprocess import load_and_preprocess, save_scaler

os.makedirs("models", exist_ok=True)


def main():
    X_train, X_test, y_train, y_test, class_weight, scaler = load_and_preprocess()

    try:
        from xgboost import XGBClassifier
        scale_pos_weight = class_weight[1] / class_weight[0]
        model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        )
    except ImportError:
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

    joblib.dump(model, "models/fraud_model.joblib")
    save_scaler(scaler, "models/scaler.joblib")
    print("\nSaved models/fraud_model.joblib and models/scaler.joblib")


if __name__ == "__main__":
    main()
