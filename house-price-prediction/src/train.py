import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load data
df = pd.read_csv("data/housing.csv")

# 2. Features aur target
X = df[["size", "bedrooms", "location_score"]]
y = df["price"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict aur evaluate
preds = model.predict(X_test)
print("Mean Squared Error:", round(mean_squared_error(y_test, preds), 2))
print("R2 Score:", round(r2_score(y_test, preds), 2))

# 6. Example prediction
example = [[1600, 3, 8]]
print("Predicted price for 1600 sqft, 3 bedrooms, location 8:", round(model.predict(example)[0], 2))
