"""Reproduces the linear regression result of the original analysis (80/20 split, seed 42): RMSE train 1.0860, test 1.0810.
Usage: python original_run_check.py <csv>"""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
d = pd.read_csv(sys.argv[1]); y = d.pop("Crop_Yield_ton_per_hectare")
Xa, Xb, ya, yb = train_test_split(pd.get_dummies(d, dtype=float), y, test_size=0.2, random_state=42)
m = LinearRegression().fit(Xa, ya)
rmse = lambda X, t: float(np.sqrt(np.mean((m.predict(X) - t) ** 2)))
print(f"RMSE train {rmse(Xa, ya):.4f}, test {rmse(Xb, yb):.4f}; R2 test {m.score(Xb, yb):.4f}")
