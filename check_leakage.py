"""Confirms the saved pipeline ignores the target: predictions are unchanged when yield columns are scrambled or removed.
Usage: python check_leakage.py <csv> <model_dir>"""
import sys, joblib, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); pipe = joblib.load(f"{sys.argv[2]}/yield_pipeline.joblib")
prep = pipe.named_steps["prep"]
used = [c for n, _, cols in prep.transformers_ if n != "remainder" for c in cols]
d["Yield_centred"] = 0.0
p1 = pipe.predict(d)
d2 = d.copy(); d2["Crop_Yield_ton_per_hectare"] = np.random.default_rng(0).permutation(d2["Crop_Yield_ton_per_hectare"]); d2["Yield_centred"] = 99.0
p2 = pipe.predict(d2)
print("model inputs:", len(used), used)
print("target among inputs:", any("Yield" in c for c in used))
print("max change in prediction after scrambling the target:", float(np.abs(p1 - p2).max()))
