import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 1000

age = np.random.randint(29, 77, size=n_samples)
sex = np.random.choice([0, 1], size=n_samples)
cp = np.random.choice([0, 1, 2, 3], size=n_samples)  # chest pain type
trestbps = np.random.randint(94, 200, size=n_samples)
chol = np.random.randint(126, 564, size=n_samples)
fbs = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
restecg = np.random.choice([0, 1, 2], size=n_samples)
thalach = np.random.randint(71, 202, size=n_samples)
exang = np.random.choice([0, 1], size=n_samples)
oldpeak = np.round(np.random.uniform(0, 6.2, size=n_samples), 1)
slope = np.random.choice([0, 1, 2], size=n_samples)
ca = np.random.choice([0, 1, 2, 3, 4], size=n_samples)
thal = np.random.choice([0, 1, 2, 3], size=n_samples)

# Target: heart disease (1 = yes, 0 = no) with some correlation to features
risk = (
    (age > 55).astype(int) * 0.3
    + (sex == 1).astype(int) * 0.2
    + (cp >= 2).astype(int) * 0.3
    + (trestbps > 140).astype(int) * 0.2
    + (chol > 240).astype(int) * 0.2
    + (thalach < 120).astype(int) * 0.3
    + (exang == 1).astype(int) * 0.2
    + (oldpeak > 2).astype(int) * 0.3
)
noise = np.random.normal(0, 0.25, size=n_samples)
target = ((risk + noise) > 0.5).astype(int)

df = pd.DataFrame({
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal,
    "target": target,
})

import os
os.makedirs("data", exist_ok=True)
df.to_csv("data/heart.csv", index=False)
print(f"Saved {len(df)} records to data/heart.csv (disease={target.sum()}, healthy={n_samples-target.sum()})")
