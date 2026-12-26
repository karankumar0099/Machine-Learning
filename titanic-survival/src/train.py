import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
df = pd.read_csv("data/train.csv")

# 2. Simple preprocessing
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Age"] = df["Age"].fillna(df["Age"].median())

# 3. Features aur target
X = df[["Pclass", "Sex", "Age", "Fare"]]
y = df["Survived"]

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate
preds = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, preds), 2))
print(classification_report(y_test, preds))

# 7. Example prediction
example = [[1, 1, 22, 71.28]]  # female, 1st class, age 22, fare 71.28
print("Predicted Survived (1=yes, 0=no):", model.predict(example)[0])
