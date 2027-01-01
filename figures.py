"""Draw the chapter figures from results/artifacts.pkl.  Usage: python figures.py <output_dir>"""
import sys, json
from pathlib import Path
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(sys.argv[1]); FIG = OUT / "figures"; FIG.mkdir(exist_ok=True)
A = joblib.load(OUT / "results" / "artifacts.pkl")
df, te, pred, sv, imp, Y = A["df"], A["te"], A["pred"], A["sv"], A["imp"], A["Y"]
S = json.loads((OUT / "results" / "summary.json").read_text())
CROPS = ["Cotton", "Wheat", "Rice", "Maize", "Potato", "Sugarcane"]          # ordered by mean yield
COL = dict(zip(CROPS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
BLUE, INK, MUTED, GRID, AXIS = "#2a78d6", "#1f1f1e", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5, "axes.titleweight": "normal",
                     "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white"})
df["dev"] = df[Y] - df.groupby("Crop_Type")[Y].transform("mean")
LBL = {"Fertilizer_Used": "Fertiliser applied (kg/ha)", "Rainfall": "Rainfall (mm)", "Soil_Moisture": "Soil moisture (%)",
       "Soil_pH": "Soil pH", "Wind_Speed": "Wind speed (km/h)", "Temperature": "Mean temperature (°C)", "N": "Soil N (kg/ha)"}
save = lambda f, n: (f.savefig(FIG / f"{n}.png"), plt.close(f))

# Fig 1: yield distribution and crop-wise boxes
f, ax = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax[0].hist(df[Y], bins=np.arange(0, 84, 1.5), color=BLUE, edgecolor="white", linewidth=.4)
ax[0].set(xlabel="Crop yield (t/ha)", ylabel="Records", title="(a) Pooled distribution, n = 10,000")
for txt, x, y, ha in [("Cotton, wheat,\nrice, maize", 14, 1500, "left"), ("Potato", 25, 700, "center"), ("Sugarcane", 75, 650, "center")]:
    ax[0].text(x, y, txt, ha=ha, va="bottom", fontsize=7, color=MUTED)
bx = ax[1].boxplot([df.loc[df.Crop_Type == c, Y] for c in CROPS], vert=False, widths=.55, patch_artist=True,
                   medianprops=dict(color=INK), flierprops=dict(marker=".", markersize=2, markeredgecolor=MUTED))
for p in bx["boxes"]: p.set(facecolor="#cde2fb", edgecolor=BLUE)
ax[1].set_yticks(range(1, 7), [f"{c} (n={(df.Crop_Type == c).sum():,})" for c in CROPS])
ax[1].set_xscale("log"); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[1].set_xticks([2, 5, 10, 20, 50, 80], ["2", "5", "10", "20", "50", "80"])
ax[1].set(xlabel="Crop yield (t/ha, log scale)", title="(b) Yield by crop")
f.tight_layout(); save(f, "fig1_yield_distribution")

# Fig 2: within-crop deviation against six numeric predictors (binned means with 95% CI)
f, axs = plt.subplots(2, 3, figsize=(6.6, 4.2), sharey=True)
for a, c in zip(axs.flat, ["Fertilizer_Used", "Rainfall", "Soil_Moisture", "Soil_pH", "Wind_Speed", "Temperature"]):
    a.scatter(df[c], df["dev"], s=1, color="#b9b8b0", alpha=.25, linewidths=0, rasterized=True)
    b = df.groupby(pd.qcut(df[c], 12), observed=True).agg(x=(c, "mean"), m=("dev", "mean"), s=("dev", "std"), n=("dev", "size"))
    ci = 1.96 * b.s / np.sqrt(b.n)
    a.fill_between(b.x, b.m - ci, b.m + ci, color=BLUE, alpha=.2, linewidth=0)
    a.plot(b.x, b.m, color=BLUE, lw=2, marker="o", ms=3)
    a.axhline(0, color=AXIS, lw=.8); a.set(xlabel=LBL[c], ylim=(-4.5, 4.5))
for a in axs[:, 0]: a.set_ylabel("Yield minus crop mean (t/ha)")
f.tight_layout(); save(f, "fig2_within_crop_relationships")

# Fig 3: within-crop deviation by categorical factors
f, axs = plt.subplots(1, 4, figsize=(6.6, 2.5), sharey=True)
for a, c, t in zip(axs, ["Irrigation_Type", "Season", "Region", "Soil_Type"], ["Irrigation", "Season", "Region", "Soil type"]):
    lv = sorted(df[c].unique())
    bp = a.boxplot([df.loc[df[c] == l, "dev"] for l in lv], widths=.6, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
    for p in bp["boxes"]: p.set(facecolor="#cde2fb", edgecolor=BLUE)
    a.plot(range(1, len(lv) + 1), [df.loc[df[c] == l, "dev"].mean() for l in lv], "D", color=INK, ms=3)
    a.set_xticks(range(1, len(lv) + 1), lv, rotation=40, ha="right"); a.set_title(t); a.axhline(0, color=AXIS, lw=.8)
axs[0].set_ylabel("Yield minus crop mean (t/ha)")
f.tight_layout(); save(f, "fig3_categorical_factors")

# Fig 4: correlation heatmap
cols = A["NUM"] + [Y, "Yield_centred"]
C = A["corr"].loc[cols, cols]
names = [c.replace("_", " ").replace("Crop Yield ton per hectare", "Yield").replace("Yield centred", "Yield minus crop mean") for c in cols]
cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#2a78d6", "#f0efec", "#e34948", "#a8211f"])
f, a = plt.subplots(figsize=(6.4, 5.6)); a.grid(False)
im = a.imshow(C, cmap=cmap, vmin=-1, vmax=1)
for i in range(len(cols)):
    for j in range(len(cols)):
        v = C.iat[i, j]; a.text(j, i, ("1.00" if v > .995 else f"{v:+.2f}".replace("+", "").replace("-0.00", ".00").replace("0.", ".").replace("-", "−")), ha="center", va="center", fontsize=5.5, color="white" if abs(v) > .6 else INK)
a.set_xticks(range(len(cols)), names, rotation=60, ha="right"); a.set_yticks(range(len(cols)), names)
a.spines[:].set_visible(False); f.colorbar(im, ax=a, shrink=.7, label="Pearson r")
f.tight_layout(); save(f, "fig4_correlation_heatmap")

# Fig 5: architecture (implemented vs proposed)
f, a = plt.subplots(figsize=(6.6, 6.0)); a.set_axis_off(); a.set_xlim(0, 100); a.set_ylim(0, 100)
def box(x, y, w, h, title, body, done):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", linewidth=1.2,
                               facecolor="#cde2fb" if done else "white", edgecolor=BLUE if done else MUTED, linestyle="-" if done else (0, (4, 2.5))))
    a.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=7.0, color=INK, weight="bold")
    a.text(x + w / 2, y + h - (8.6 if "\n" in title else 5.6), body, ha="center", va="top", fontsize=6.6, color=MUTED, linespacing=1.35)
def arrow(x1, y1, x2, y2, ls="-"):
    a.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1, linestyle=ls))
W = 19.5
for i, (t, b) in enumerate([("Soil probes", "moisture, pH, NPK"), ("Weather station", "rain, temperature,\nwind, humidity"),
                            ("Field robot / UAV", "scouting images,\ncrop condition"), ("Machine logs", "as-applied inputs,\nyield monitor")]):
    box(2 + i * 24.5, 84, W, 13, t, b, False)
    arrow(2 + i * 24.5 + W / 2, 83.6, 50, 77.4)
box(14, 66, 72, 11, "Data acquisition and middleware", "MQTT broker or ROS 2 topics, time-stamped store, unit and range checks", False)
arrow(50, 65.6, 50, 60.4)
box(14, 49, 72, 11, "Feature assembly", "19-variable schema (Table 1.2); preprocessing fitted on training data only", True)
arrow(50, 48.6, 50, 43.4)
box(14, 31, 72, 12, "Yield model service (open-source Python)", "XGBoost pipeline: predicted yield, crop-wise 90% interval,\nSHAP contributions, model version", True)
arrow(50, 30.6, 50, 25.4)
box(14, 15, 72, 10, "Decision logic", "agronomist-set limits, confidence gating, human approval", False)
for i, (t, b) in enumerate([("Irrigation\ncontroller", "valves, pumps"), ("Variable-rate\nspreader", "prescription map"),
                            ("Robot task\nplanner", "scouting priority"), ("Harvest\nlogistics", "transport, storage")]):
    box(2 + i * 24.5, -6.0, W, 13, t, b, False)
    arrow(50, 14.6, 2 + i * 24.5 + W / 2, 7.4)
a.annotate("", xy=(99.2, 90), xytext=(99.2, 0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, linestyle=(0, (4, 2.5)), connectionstyle="arc3,rad=0"))
a.text(97.6, 48, "feedback: outcomes, new data, retraining", rotation=90, ha="center", va="center", fontsize=6.6, color=MUTED)
a.add_patch(FancyBboxPatch((1, -12.5), 3, 2.5, boxstyle="round,pad=0.2", facecolor="#cde2fb", edgecolor=BLUE))
a.text(5.5, -11.2, "Implemented in this chapter (offline, benchmark data)", va="center", fontsize=6.8, color=INK)
a.add_patch(FancyBboxPatch((60, -12.5), 3, 2.5, boxstyle="round,pad=0.2", facecolor="white", edgecolor=MUTED, linestyle=(0, (4, 2.5))))
a.text(64.5, -11.2, "Proposed integration (not implemented)", va="center", fontsize=6.8, color=INK)
a.set_ylim(-14, 100); save(f, "fig5_architecture")

# Fig 6: actual vs predicted by crop (XGBoost)
p = pred["XGBoost"]; crop = te["Crop_Type"]
f, axs = plt.subplots(2, 3, figsize=(6.6, 4.5))
for a, c in zip(axs.flat, CROPS):
    m = crop == c; y, q = te.loc[m, Y], p[m]
    lo, hi = min(y.min(), q.min()) - .5, max(y.max(), q.max()) + .5
    a.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    a.scatter(y, q, s=7, color=COL[c], alpha=.7, linewidths=0)
    r2 = 1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum(); rmse = np.sqrt(((y - q) ** 2).mean())
    a.set(xlim=(lo, hi), ylim=(lo, hi), title=f"{c} (n={m.sum()})"); a.set_aspect("equal")
    a.text(.04, .96, f"RMSE {rmse:.2f} t/ha\nR² {r2:.2f}", transform=a.transAxes, va="top", fontsize=7, color=INK)
for a in axs[1]: a.set_xlabel("Observed yield (t/ha)")
for a in axs[:, 0]: a.set_ylabel("Predicted yield (t/ha)")
f.tight_layout(); save(f, "fig6_actual_vs_predicted_by_crop")

# Fig 7: residuals by crop, all four models
models = ["Crop-mean baseline", "Multiple linear regression", "Random forest", "XGBoost"]
f, a = plt.subplots(figsize=(6.6, 3.0))
pos = []
for i, c in enumerate(CROPS):
    for k, mname in enumerate(models):
        r = (pred.loc[crop == c, mname] - te.loc[crop == c, Y]); x = i * 5 + k
        b = a.boxplot([r], positions=[x], widths=.75, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
        b["boxes"][0].set(facecolor=["#e1e0d9", "#b7d3f6", "#86b6ef", BLUE][k], edgecolor=MUTED)
        for part in ("whiskers", "caps"): [l.set(color=MUTED) for l in b[part]]
    pos.append(i * 5 + 1.5)
a.axhline(0, color=AXIS, lw=.8); a.set_xticks(pos, CROPS); a.set_ylabel("Predicted minus observed (t/ha)")
a.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec=MUTED) for c in ["#e1e0d9", "#b7d3f6", "#86b6ef", BLUE]], models, ncol=4, fontsize=6.8,
         loc="upper center", bbox_to_anchor=(.5, 1.13), frameon=False)
f.tight_layout(); save(f, "fig7_residuals_by_crop")

# Fig 8: permutation importance and mean |SHAP| (Crop_Type shown separately)
I = imp.drop("Crop_Type").sort_values("mean_abs_shap").tail(12)
lab = [i.replace("_", " ").replace("Fertilizer Used", "Fertiliser").replace("Pesticide Used", "Pesticide") for i in I.index]
f, ax = plt.subplots(1, 2, figsize=(6.6, 3.3), sharey=True)
ax[0].barh(lab, I.perm_rmse_increase, xerr=I.perm_sd, color=BLUE, height=.6, error_kw=dict(ecolor=MUTED, lw=.8))
ax[0].set(xlabel="Increase in test RMSE when permuted (t/ha)", title="(a) Permutation importance")
ax[1].barh(lab, I.mean_abs_shap, color=BLUE, height=.6)
ax[1].set(xlabel="Mean |SHAP value| (t/ha)", title="(b) SHAP importance")
for a in ax: a.axvline(0, color=AXIS, lw=.8); a.grid(axis="y", visible=False)
f.tight_layout(); save(f, "fig8_feature_importance")

# Fig 9: SHAP dependence
f, axs = plt.subplots(2, 3, figsize=(6.6, 4.2), sharey=True)
for a, c in zip(axs.flat, ["Fertilizer_Used", "Rainfall", "Soil_Moisture", "Soil_pH", "N", "Wind_Speed"]):
    a.scatter(te[c], sv[c], s=3, color=BLUE, alpha=.45, linewidths=0)
    a.axhline(0, color=AXIS, lw=.8); a.set_xlabel(LBL[c])
for a in axs[:, 0]: a.set_ylabel("SHAP value (t/ha)")
f.tight_layout(); save(f, "fig9_shap_dependence")
print(sorted(p.name for p in FIG.glob("*.png")))
