import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load data
df = pd.read_csv("data/iris.csv")

# 2. Features aur target
X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = df["species"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate
preds = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, preds), 2))
print(classification_report(y_test, preds))

# 6. Example prediction
example = [[5.1, 3.5, 1.4, 0.2]]
print("Predicted species:", model.predict(example)[0])
