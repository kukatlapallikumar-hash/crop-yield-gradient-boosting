"""Reproducible crop-yield analysis for the revised chapter.

Usage: python analysis.py <path/to/smart_crop_recommendation_dataset.csv> <output_dir>
Writes results/*.csv, results/summary.json and results/artifacts.pkl (used by figures.py).
"""
import json, sys, time, platform, hashlib
from pathlib import Path
import numpy as np, pandas as pd, sklearn, xgboost, shap, joblib
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

SEED = 42
CSV, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RES = OUT / "results"; RES.mkdir(parents=True, exist_ok=True)
Y = "Crop_Yield_ton_per_hectare"
CAT = ["Soil_Type", "Region", "Season", "Crop_Type", "Irrigation_Type"]
# Crop-specific base temperatures (deg C) for the thermal-time index
TBASE = {"Rice": 10.0, "Wheat": 0.0, "Maize": 10.0, "Potato": 7.0, "Sugarcane": 12.0, "Cotton": 15.6}
ENG = ["Temp_Rain_Index", "Thermal_Time_Rate", "Soil_NPK_Total", "Fert_to_SoilN_Ratio"]

df = pd.read_csv(CSV)
NUM = [c for c in df.columns if c not in CAT + [Y]]
RAW = NUM + CAT
S = {"dataset": {"file": CSV.name, "sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
                 "rows": len(df), "columns": df.shape[1], "missing_cells": int(df.isna().sum().sum()),
                 "duplicate_rows": int(df.duplicated().sum())},
     "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                  "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "shap": shap.__version__},
     "seed": SEED}


class Engineer(BaseEstimator, TransformerMixin):
    """Adds four target-independent features. Scaling constants come from the training fold only."""
    def fit(self, X, y=None):
        self.t_mu_, self.t_sd_ = X["Temperature"].mean(), X["Temperature"].std()
        self.r_mu_, self.r_sd_ = X["Rainfall"].mean(), X["Rainfall"].std()
        return self
    def transform(self, X):
        X = X.copy()
        X["Temp_Rain_Index"] = ((X["Temperature"] - self.t_mu_) / self.t_sd_) * ((X["Rainfall"] - self.r_mu_) / self.r_sd_)
        X["Thermal_Time_Rate"] = (X["Temperature"] - X["Crop_Type"].map(TBASE).fillna(10.0)).clip(lower=0)
        X["Soil_NPK_Total"] = X["N"] + X["P"] + X["K"]
        X["Fert_to_SoilN_Ratio"] = X["Fertilizer_Used"] / X["N"]
        return X


def prep(num, cat, scale):
    return ColumnTransformer([("num", StandardScaler() if scale else "passthrough", num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)],
                             verbose_feature_names_out=False)

def pipe(model, eng=False, scale=False, num=None, cat=None):
    num = (NUM if num is None else num) + (ENG if eng else [])
    steps = ([("eng", Engineer())] if eng else []) + [("prep", prep(num, CAT if cat is None else cat, scale)), ("model", model)]
    return Pipeline(steps)

def metrics(y, p):
    e = np.asarray(p) - np.asarray(y)
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))), "R2": float(r2_score(y, p))}

def split(seed):
    tr, tmp = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["Crop_Type"])
    va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=tmp["Crop_Type"])
    return tr, va, te

class CropMean:
    """Simple crop-wise baseline: predict the training-set mean yield of the crop."""
    def fit(self, X, y): self.m_ = y.groupby(X["Crop_Type"]).mean(); self.g_ = y.mean(); return self
    def predict(self, X): return X["Crop_Type"].map(self.m_).fillna(self.g_).to_numpy()

def fit_xgb(params, tr, va, eng=False, num=None, cat=None):
    """XGBoost with early stopping on the validation set; preprocessing fitted on training rows only."""
    front = Pipeline(pipe(None, eng=eng, num=num, cat=cat).steps[:-1]).fit(tr)
    m = XGBRegressor(**params, n_estimators=3000, early_stopping_rounds=50, tree_method="hist",
                     objective="reg:squarederror", eval_metric="rmse", random_state=SEED, n_jobs=4)
    m.fit(front.transform(tr), tr[Y], eval_set=[(front.transform(va), va[Y])], verbose=False)
    return Pipeline(front.steps + [("model", m)])


# ---------------- 1. Data audit ----------------
desc = df[NUM + [Y]].describe().T
q1, q3 = df[NUM + [Y]].quantile(.25), df[NUM + [Y]].quantile(.75)
iqr = q3 - q1
desc["iqr_outliers_pooled"] = ((df[NUM + [Y]] < q1 - 1.5 * iqr) | (df[NUM + [Y]] > q3 + 1.5 * iqr)).sum()
desc.round(3).to_csv(RES / "descriptive_statistics.csv")
g = df.groupby("Crop_Type")[Y]
crop_tab = g.agg(n="count", mean="mean", sd="std", min="min", median="median", max="max")
gq1, gq3 = g.transform(lambda s: s.quantile(.25)), g.transform(lambda s: s.quantile(.75))
crop_tab["iqr_outliers_within_crop"] = ((df[Y] < gq1 - 1.5 * (gq3 - gq1)) | (df[Y] > gq3 + 1.5 * (gq3 - gq1))).groupby(df["Crop_Type"]).sum()
crop_tab.round(3).to_csv(RES / "yield_by_crop.csv")
pd.concat({c: df[c].value_counts() for c in CAT}).rename("n").to_csv(RES / "category_counts.csv")
df["Yield_centred"] = df[Y] - g.transform("mean")
corr = df[NUM + [Y, "Yield_centred"]].corr()
corr.round(3).to_csv(RES / "correlation_matrix.csv")
S["between_crop_variance_share"] = float(1 - df["Yield_centred"].var() / df[Y].var())
S["max_abs_predictor_intercorrelation"] = float(corr.loc[NUM, NUM].where(~np.eye(len(NUM), dtype=bool)).abs().max().max())

# ---------------- 2. Split ----------------
tr, va, te = split(SEED)
S["split"] = {"train": len(tr), "validation": len(va), "test": len(te),
              "test_by_crop": te["Crop_Type"].value_counts().sort_index().to_dict()}

# ---------------- 3. Tuning (training set only, 5-fold CV) ----------------
cv = KFold(5, shuffle=True, random_state=SEED)
xgb_grid = {"model__max_depth": [2, 3, 4, 6], "model__learning_rate": [0.03, 0.1], "model__subsample": [0.7, 1.0],
            "model__colsample_bytree": [0.7, 1.0], "model__min_child_weight": [1, 5]}
gs = GridSearchCV(pipe(XGBRegressor(n_estimators=300, tree_method="hist", random_state=SEED, n_jobs=1)), xgb_grid,
                  scoring="neg_root_mean_squared_error", cv=cv, n_jobs=4).fit(tr, tr[Y])
XP = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
rf_grid = {"model__max_features": [0.33, 0.5, 1.0], "model__min_samples_leaf": [1, 5, 10]}
gr = GridSearchCV(pipe(RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)), rf_grid,
                  scoring="neg_root_mean_squared_error", cv=cv, n_jobs=4).fit(tr, tr[Y])
RP = {k.replace("model__", ""): v for k, v in gr.best_params_.items()}
S["tuning"] = {"xgb_grid": {k.replace("model__", ""): v for k, v in xgb_grid.items()}, "xgb_best": XP,
               "xgb_cv_rmse": float(-gs.best_score_), "xgb_grid_size": len(gs.cv_results_["params"]),
               "rf_grid": {k.replace("model__", ""): v for k, v in rf_grid.items()}, "rf_best": RP, "rf_cv_rmse": float(-gr.best_score_)}
pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]].sort_values("rank_test_score").to_csv(RES / "xgb_grid_search.csv", index=False)

# ---------------- 4. Feature-set choice on the validation set, final models ----------------
def make_models(tr, va, eng):
    return {"Crop-mean baseline": CropMean().fit(tr, tr[Y]),
            "Multiple linear regression": pipe(LinearRegression(), eng=eng, scale=True).fit(tr, tr[Y]),
            "Random forest": pipe(RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=4, **RP), eng=eng).fit(tr, tr[Y]),
            "XGBoost": fit_xgb(XP, tr, va, eng=eng)}

# Engineered features are kept only if they lower 5-fold CV RMSE on the training set by more than one standard error
from sklearn.model_selection import cross_val_score
cvx = lambda eng: -cross_val_score(pipe(XGBRegressor(**XP, n_estimators=300, tree_method="hist", random_state=SEED, n_jobs=1), eng=eng),
                                   tr, tr[Y], cv=cv, scoring="neg_root_mean_squared_error", n_jobs=5)
r0, r1 = cvx(False), cvx(True)
diff = r0 - r1
USE_ENG = bool(diff.mean() > diff.std(ddof=1) / np.sqrt(len(diff)))
S["feature_set_choice"] = {"cv_rmse_raw": float(r0.mean()), "cv_rmse_engineered": float(r1.mean()),
                           "mean_gain": float(diff.mean()), "se_gain": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                           "engineered_used_in_final_model": USE_ENG}

t = {}
models = {}
for name, builder in {"Crop-mean baseline": lambda: CropMean().fit(tr, tr[Y]),
                      "Multiple linear regression": lambda: pipe(LinearRegression(), eng=USE_ENG, scale=True).fit(tr, tr[Y]),
                      "Random forest": lambda: pipe(RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=4, **RP), eng=USE_ENG).fit(tr, tr[Y]),
                      "XGBoost": lambda: fit_xgb(XP, tr, va, eng=USE_ENG)}.items():
    t0 = time.perf_counter(); models[name] = builder(); t[name] = time.perf_counter() - t0
xgbm = models["XGBoost"].named_steps["model"]
NTREES = int(xgbm.best_iteration + 1)
S["tuning"]["xgb_trees_after_early_stopping"] = NTREES
S["fit_seconds"] = t

# ---------------- 5. Test-set performance: overall, crop-wise, bootstrap ----------------
pred = pd.DataFrame({n: m.predict(te) for n, m in models.items()}, index=te.index)
yte, crop_te = te[Y], te["Crop_Type"]
base = pred["Crop-mean baseline"]
def within_r2(y, p, b): return float(1 - np.sum((y - p) ** 2) / np.sum((y - b) ** 2))
rows, rng = [], np.random.default_rng(SEED)
boot = rng.integers(0, len(te), size=(2000, len(te)))
yv, bv = yte.to_numpy(), base.to_numpy()
for n in pred:
    pv = pred[n].to_numpy()
    r = {"Model": n, **metrics(yv, pv), "Within_crop_R2": within_r2(yv, pv, bv)}
    b = np.array([[np.sqrt(np.mean((pv[i] - yv[i]) ** 2)), np.mean(np.abs(pv[i] - yv[i])), r2_score(yv[i], pv[i]), within_r2(yv[i], pv[i], bv[i])] for i in boot])
    for j, k in enumerate(["RMSE", "MAE", "R2", "Within_crop_R2"]):
        r[k + "_lo"], r[k + "_hi"] = np.percentile(b[:, j], [2.5, 97.5])
    rows.append(r)
overall = pd.DataFrame(rows).set_index("Model"); overall.to_csv(RES / "test_overall.csv")
d = np.array([np.sqrt(np.mean((pred["Multiple linear regression"].to_numpy()[i] - yv[i]) ** 2)) - np.sqrt(np.mean((pred["XGBoost"].to_numpy()[i] - yv[i]) ** 2)) for i in boot])
S["paired_bootstrap_rmse_gain_xgb_vs_mlr"] = {"mean": float(d.mean()), "ci95": [float(x) for x in np.percentile(d, [2.5, 97.5])]}
cw = []
for n in pred:
    for c, idx in te.groupby("Crop_Type").groups.items():
        m = metrics(yte[idx], pred.loc[idx, n])
        cw.append({"Model": n, "Crop": c, "n_test": len(idx), **m, "nRMSE_pct": 100 * m["RMSE"] / yte[idx].mean(),
                   "Mean_error": float((pred.loc[idx, n] - yte[idx]).mean()), "Max_abs_error": float((pred.loc[idx, n] - yte[idx]).abs().max())})
cropwise = pd.DataFrame(cw); cropwise.to_csv(RES / "test_cropwise.csv", index=False)

# ---------------- 6. Repeated splits (10 seeds, fixed tuned hyperparameters) ----------------
rep = []
for s in range(10):
    a, b_, c = split(s)
    for n, m in make_models(a, b_, USE_ENG).items():
        p = m.predict(c); bb = CropMean().fit(a, a[Y]).predict(c)
        rep.append({"seed": s, "Model": n, **metrics(c[Y], p), "Within_crop_R2": within_r2(c[Y].to_numpy(), p, bb)})
rep = pd.DataFrame(rep); rep.to_csv(RES / "repeated_splits.csv", index=False)
rep.groupby("Model")[["RMSE", "MAE", "R2", "Within_crop_R2"]].agg(["mean", "std"]).to_csv(RES / "repeated_splits_summary.csv")

# ---------------- 7. Grouped validation: leave one region / season / crop out ----------------
dev = pd.concat([tr, va, te])
fixed_xgb = lambda: pipe(XGBRegressor(**XP, n_estimators=NTREES, tree_method="hist", random_state=SEED, n_jobs=4), eng=USE_ENG)
grp = []
for col in ["Region", "Season", "Crop_Type"]:
    for lvl in sorted(dev[col].unique()):
        a, c = dev[dev[col] != lvl], dev[dev[col] == lvl]
        bb = CropMean().fit(a, a[Y]).predict(c)
        for n, m in {"Multiple linear regression": pipe(LinearRegression(), eng=USE_ENG, scale=True), "XGBoost": fixed_xgb()}.items():
            p = m.fit(a, a[Y]).predict(c)
            grp.append({"Held_out": col, "Level": lvl, "n": len(c), "Model": n, **metrics(c[Y], p),
                        "Within_crop_R2": within_r2(c[Y].to_numpy(), p, bb) if col != "Crop_Type" else np.nan})
grouped = pd.DataFrame(grp); grouped.to_csv(RES / "grouped_validation.csv", index=False)

# ---------------- 8. Ablation (XGBoost, same split, early stopping on validation) ----------------
abl = []
def add(label, model): abl.append({"Feature set": label, **metrics(yte, model.predict(te)), "Within_crop_R2": within_r2(yv, model.predict(te), bv)})
add("All 19 original predictors", fit_xgb(XP, tr, va))
add("Original + 4 engineered", fit_xgb(XP, tr, va, eng=True))
add("Original without Crop_Type", fit_xgb(XP, tr, va, cat=[c for c in CAT if c != "Crop_Type"]))
add("Crop_Type only", fit_xgb(XP, tr, va, num=[], cat=["Crop_Type"]))
groups = {"soil (N, P, K, pH, moisture, organic carbon, soil type)": (["N", "P", "K", "Soil_pH", "Soil_Moisture", "Organic_Carbon"], ["Soil_Type"]),
          "climate (temperature, humidity, rainfall, sunlight, wind, altitude)": (["Temperature", "Humidity", "Rainfall", "Sunlight_Hours", "Wind_Speed", "Altitude"], []),
          "management (fertiliser, pesticide, irrigation)": (["Fertilizer_Used", "Pesticide_Used"], ["Irrigation_Type"])}
for gname, (gn, gc) in groups.items():
    add("Original without " + gname, fit_xgb(XP, tr, va, num=[c for c in NUM if c not in gn], cat=[c for c in CAT if c not in gc]))
add("MLR, all 19 original predictors", pipe(LinearRegression(), scale=True).fit(tr, tr[Y]))
add("MLR, original + 4 engineered", pipe(LinearRegression(), eng=True, scale=True).fit(tr, tr[Y]))
class PH2(BaseEstimator, TransformerMixin):   # post hoc: quadratic soil-pH term suggested by the SHAP dependence plot
    def fit(self, X, y=None): self.c_ = X["Soil_pH"].mean(); return self
    def transform(self, X): X = X.copy(); X["Soil_pH_sq"] = (X["Soil_pH"] - self.c_) ** 2; return X
add("MLR + quadratic soil-pH term (post hoc)", Pipeline([("ph2", PH2()), ("prep", prep(NUM + ["Soil_pH_sq"], CAT, True)), ("model", LinearRegression())]).fit(tr, tr[Y]))
sep = np.zeros(len(te))
for c in TBASE:  # crop-specific XGBoost models
    m = fit_xgb(XP, tr[tr.Crop_Type == c], va[va.Crop_Type == c], cat=[x for x in CAT if x != "Crop_Type"])
    sep[(crop_te == c).to_numpy()] = m.predict(te[crop_te == c])
abl.append({"Feature set": "Six crop-specific XGBoost models", **metrics(yte, sep), "Within_crop_R2": within_r2(yv, sep, bv)})
pd.DataFrame(abl).to_csv(RES / "ablation.csv", index=False)

# ---------------- 9. Importance: gain, permutation, SHAP ----------------
final = models["XGBoost"]
front = Pipeline(final.steps[:-1])
cols = list(front.named_steps["prep"].get_feature_names_out())
def parent(c):
    for k in CAT:
        if c.startswith(k + "_"): return k
    return c
gain = pd.Series(xgbm.get_booster().get_score(importance_type="total_gain")).reindex([f"f{i}" for i in range(len(cols))]).fillna(0)
gain.index = cols
gain = gain.groupby(parent).sum(); gain = gain / gain.sum()
perm = permutation_importance(final, te[RAW], yte, scoring="neg_root_mean_squared_error", n_repeats=30, random_state=SEED, n_jobs=4)
perm_s = pd.Series(perm.importances_mean, RAW); perm_sd = pd.Series(perm.importances_std, RAW)
Xte = pd.DataFrame(front.transform(te), columns=cols, index=te.index)
bg = pd.DataFrame(front.transform(tr.sample(500, random_state=SEED)), columns=cols)
ex = shap.TreeExplainer(xgbm, data=shap.maskers.Independent(bg, max_samples=500), feature_perturbation="interventional")
sv = pd.DataFrame(ex.shap_values(Xte, check_additivity=True), columns=cols, index=te.index)
sv = sv.T.groupby(parent).sum().T          # one-hot columns summed back to the source variable
shap_mean = sv.abs().mean()
imp = pd.DataFrame({"gain_share": gain, "perm_rmse_increase": perm_s, "perm_sd": perm_sd, "mean_abs_shap": shap_mean}).sort_values("mean_abs_shap", ascending=False)
imp.to_csv(RES / "feature_importance.csv")
S["shap"] = {"explainer": "TreeExplainer, interventional", "background_rows": 500, "explained_rows": len(te),
             "expected_value": float(np.ravel(ex.expected_value)[0])}

# Dataset-specific response patterns read from SHAP (associations, not prescriptions)
cer = crop_te.isin(["Rice", "Wheat", "Maize"])
hiN = cer & (te["N"] > 80)
f = te["Fertilizer_Used"]; lo, hi = f <= 250, f > 250
slope = lambda m: float(np.polyfit(f[m], sv.loc[m, "Fertilizer_Used"], 1)[0])
ph_bin = sv["Soil_pH"].groupby(pd.cut(te["Soil_pH"], np.arange(4.8, 8.21, 0.2))).mean()
S["shap_checks"] = {"cereal_N_gt80_share_positive_shap": float((sv.loc[hiN, "N"] > 0).mean()),
                    "cereal_N_gt80_n": int(hiN.sum()),
                    "fert_shap_slope_per_kg_le250": slope(lo), "fert_shap_slope_per_kg_gt250": slope(hi),
                    "fert_shap_slope_per_kg_all": slope(f > 0),
                    "rain_shap_slope_per_100mm": float(np.polyfit(te["Rainfall"], sv["Rainfall"], 1)[0] * 100),
                    "moisture_shap_slope_per_pct": float(np.polyfit(te["Soil_Moisture"], sv["Soil_Moisture"], 1)[0]),
                    "wind_shap_slope_per_kmh": float(np.polyfit(te["Wind_Speed"], sv["Wind_Speed"], 1)[0]),
                    "N_shap_slope_per_kg": float(np.polyfit(te["N"], sv["N"], 1)[0]),
                    "ph_shap_peak_bin": str(ph_bin.idxmax()), "ph_shap_range": [float(ph_bin.min()), float(ph_bin.max())]}
ph_bin.rename("mean_shap").to_csv(RES / "shap_ph_bins.csv")
sv.abs().groupby(crop_te).mean().T.to_csv(RES / "shap_mean_abs_by_crop.csv")

# ---------------- 10. Deployable artefact: exported model, crop-wise 90% intervals, latency ----------------
MOD = OUT / "model"; MOD.mkdir(exist_ok=True)
xgbm.save_model(MOD / "xgb_yield.json")
joblib.dump(final, MOD / "yield_pipeline.joblib")
res_va = (va[Y] - final.predict(va)).abs()
q90 = res_va.groupby(va["Crop_Type"]).quantile(0.9)          # split-conformal half-widths per crop (validation residuals)
lo_, hi_ = pred["XGBoost"] - crop_te.map(q90), pred["XGBoost"] + crop_te.map(q90)
cover = ((yte >= lo_) & (yte <= hi_))
S["interval90"] = {"half_width_by_crop": q90.round(3).to_dict(), "test_coverage": float(cover.mean()),
                   "test_coverage_by_crop": cover.groupby(crop_te).mean().round(3).to_dict()}
(MOD / "interval90.json").write_text(json.dumps(q90.to_dict(), indent=2))
one = te[RAW].iloc[[0]]
for _ in range(20): final.predict(one)
t0 = time.perf_counter(); [final.predict(one) for _ in range(500)]; single = (time.perf_counter() - t0) / 500
t0 = time.perf_counter(); final.predict(te[RAW]); batch = (time.perf_counter() - t0) / len(te)
S["deployment"] = {"model_json_kb": (MOD / "xgb_yield.json").stat().st_size / 1024, "pipeline_kb": (MOD / "yield_pipeline.joblib").stat().st_size / 1024,
                   "single_record_ms": single * 1000, "batch_per_record_ms": batch * 1000, "cpu": platform.processor() or platform.machine()}

(RES / "summary.json").write_text(json.dumps(S, indent=2, default=str))
joblib.dump({"df": df, "te": te, "pred": pred, "sv": sv, "imp": imp, "corr": corr, "NUM": NUM, "Y": Y}, RES / "artifacts.pkl")
print(json.dumps(S, indent=2, default=str)); print(overall.round(3)); print(imp.round(4))
