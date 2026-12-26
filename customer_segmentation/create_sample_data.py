import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 1000

# Generate synthetic mall customer data
age = np.random.randint(18, 70, size=n_samples)
income = np.random.normal(60, 25, size=n_samples).clip(15, 150)  # annual income in k$
spending = np.random.normal(50, 25, size=n_samples).clip(1, 99)  # spending score 1-100

# Add some structure: high income + low spending = conservative, etc.
for i in range(n_samples):
    if income[i] > 80 and spending[i] < 40:
        spending[i] = float(np.clip(np.random.normal(30, 10), 1, 50))
    elif income[i] < 40 and spending[i] > 60:
        spending[i] = float(np.clip(np.random.normal(75, 10), 50, 99))

df = pd.DataFrame({
    "CustomerID": range(1, n_samples + 1),
    "Age": age,
    "AnnualIncome": income.round(1),
    "SpendingScore": spending.round(1),
    "Gender": np.random.choice(["Male", "Female"], size=n_samples),
})

import os
os.makedirs("data", exist_ok=True)
df.to_csv("data/mall_customers.csv", index=False)
print(f"Saved {len(df)} customers to data/mall_customers.csv")
