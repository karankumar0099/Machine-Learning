import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 10000
fraud_ratio = 0.02
n_fraud = int(n_samples * fraud_ratio)
n_legit = n_samples - n_fraud

# Legitimate transactions
legit = pd.DataFrame({
    "Time": np.random.exponential(scale=5000, size=n_legit),
    "Amount": np.random.lognormal(mean=3, sigma=1, size=n_legit).clip(1, 5000),
    "Class": 0,
})
for i in range(1, 29):
    legit[f"V{i}"] = np.random.normal(0, 1, size=n_legit)

# Fraud transactions - different distribution
fraud = pd.DataFrame({
    "Time": np.random.exponential(scale=8000, size=n_fraud),
    "Amount": np.random.lognormal(mean=4, sigma=1.5, size=n_fraud).clip(10, 20000),
    "Class": 1,
})
for i in range(1, 29):
    fraud[f"V{i}"] = np.random.normal(0, 1.5, size=n_fraud)

# Shift some V features for fraud to make it learnable
fraud["V1"] = fraud["V1"] + 1.5
fraud["V2"] = fraud["V2"] - 1.0
fraud["V3"] = fraud["V3"] + 2.0
fraud["V10"] = fraud["V10"] - 1.5
fraud["V14"] = fraud["V14"] + 1.2

df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42)

import os
os.makedirs("data", exist_ok=True)
df.to_csv("data/creditcard.csv", index=False)
print(f"Saved {len(df)} rows to data/creditcard.csv ({n_fraud} fraud, {n_legit} legit)")
