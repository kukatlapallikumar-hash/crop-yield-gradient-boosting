"""Minimal prediction service: reads JSON records (one per line) on stdin, writes predictions on stdout.

Each output carries the predicted yield, a crop-wise 90% interval and the three largest SHAP contributions,
so a downstream decision layer can act only when the prediction is confident and explainable.
Usage: python yield_service.py <model_dir> < records.jsonl
"""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, xgboost as xgb

MOD = Path(sys.argv[1])
pipe = joblib.load(MOD / "yield_pipeline.joblib")
q90 = json.loads((MOD / "interval90.json").read_text())
prep, booster = pipe.named_steps["prep"], pipe.named_steps["model"].get_booster()
names = list(prep.get_feature_names_out())
CAT = ["Soil_Type", "Region", "Season", "Crop_Type", "Irrigation_Type"]
REQUIRED = [c for n, _, cols in prep.transformers_ if n != "remainder" for c in cols]   # the 19 model inputs
parent = lambda c: next((k for k in CAT if c.startswith(k + "_")), c)

for line in sys.stdin:
    if not line.strip():
        continue
    rec = json.loads(line)
    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        print(json.dumps({"id": rec.get("id"), "error": f"missing fields: {missing}"})); continue
    X = prep.transform(pd.DataFrame([rec])[REQUIRED])
    yhat = float(pipe.named_steps["model"].predict(X)[0])
    contrib = booster.predict(xgb.DMatrix(X, feature_names=[f"f{i}" for i in range(X.shape[1])]), pred_contribs=True)[0][:-1]
    by_var = pd.Series(contrib, index=[parent(n) for n in names]).groupby(level=0).sum()
    top = by_var.drop("Crop_Type", errors="ignore").abs().sort_values(ascending=False).index[:3]
    h = q90.get(rec["Crop_Type"])
    print(json.dumps({"id": rec.get("id"), "crop": rec["Crop_Type"], "predicted_yield_t_ha": round(yhat, 2),
                      "interval90_t_ha": [round(yhat - h, 2), round(yhat + h, 2)] if h else None,
                      "top_contributions_t_ha": {k: round(float(by_var[k]), 2) for k in top},
                      "model": "xgb_yield v1"}))
