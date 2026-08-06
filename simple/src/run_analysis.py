"""
Coffee taste prediction: the complete analysis, start to finish.

One script, one train/test split, one set of results. Runs in about two minutes.

    python simple/src/run_analysis.py

Writes every number and figure used in the paper to simple/results/ and
simple/figures/.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (confusion_matrix, mean_absolute_error, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RNG = 42
R, F = "simple/results", "simple/figures"
os.makedirs(R, exist_ok=True)
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"figure.dpi": 200, "font.size": 9, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False})

TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
LABEL = {"Brew Temperature": "Brew temp", "Pour Temp": "Pour temp",
         "90Sec Temp": "90s temp", "pH": "pH", "TA": "Titratable acidity",
         "TDS__1": "TDS", "Percent Extraction": "Extraction", "Dose": "Dose",
         "Grind": "Grind", "Brew Mass": "Brew mass"}
FAMILY = {"Brew temp": "Temperature", "Pour temp": "Temperature",
          "90s temp": "Temperature", "pH": "Acidity",
          "Titratable acidity": "Acidity", "TDS": "Strength/Extraction",
          "Extraction": "Strength/Extraction", "Dose": "Recipe",
          "Grind": "Recipe", "Brew mass": "Recipe"}
COL = {"Strength/Extraction": "#8c1d1d", "Recipe": "#c47f4a",
       "Acidity": "#3b6ea5", "Temperature": "#7aa6c2"}

# ---------------------------------------------------------------- 1. load
df = pd.read_csv("simple/data/cotter_dataset.csv")
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]      # mL NaOH to reach pH 8.2
df["Batch"] = df["Brew"] + "_S" + df["Session Number"].astype(str)
X, groups = df[FEATURES].values, df["Brew"].values

print(f"{len(df)} tastings | {df['Judge'].nunique()} consumers | "
      f"{df['Brew'].nunique()} brew conditions | {df['Batch'].nunique()} batches")
miss = df.isna().sum()
print("missing values:", dict(miss[miss > 0]) or "none")

# ---------------------------------------------------------------- 2. EDA
prev = (df[TARGETS].mean() * 100).round(1)
prev.to_csv(f"{R}/prevalence.csv")
print("\nprevalence (%):", dict(prev))

batch = df.groupby("Batch").agg({**{f: "first" for f in FEATURES},
                                 **{t: "mean" for t in TARGETS}})
batch.to_csv(f"{R}/batch_level.csv")
df[FEATURES].describe().T.round(3).to_csv(f"{R}/feature_stats.csv")

fig, ax = plt.subplots(figsize=(4.6, 3.9))
c = batch[FEATURES].rename(columns=LABEL).corr()
sns.heatmap(c, mask=np.triu(np.ones_like(c, dtype=bool), 1), cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 5.5}, square=True, linewidths=.4,
            linecolor="white", cbar_kws={"shrink": .7}, ax=ax)
ax.set_title("Correlation between measurements")
ax.tick_params(labelsize=6.5)
fig.tight_layout(); fig.savefig(f"{F}/fig1_correlation.png", bbox_inches="tight")
plt.close(fig)

pairs = [("TDS__1", "Sour"), ("TA", "Sour"), ("Brew Temperature", "Sour")]
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.1))
for ax, (x, t) in zip(axes, pairs):
    ax.scatter(batch[x], batch[t] * 100, s=15, color="#1f4e79", alpha=.7,
               edgecolor="white", linewidth=.4)
    z = np.polyfit(batch[x], batch[t] * 100, 1)
    xs = np.linspace(batch[x].min(), batch[x].max(), 40)
    ax.plot(xs, np.polyval(z, xs), color="#8c1d1d", lw=1.4)
    ax.set_xlabel(LABEL[x]); ax.set_ylabel(f"{t} rate (%)")
    ax.set_title(f"r = {np.corrcoef(batch[x], batch[t])[0,1]:+.2f}", fontsize=8)
fig.tight_layout(); fig.savefig(f"{F}/fig2_signal.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. split
# StratifiedGroupKFold(5) = an 80/20 split that keeps every brew whole and
# keeps the positive-class ratio steady. A plain random split would leak,
# because 118 people tasted each cup.
y0 = df[TARGETS[0]].values
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=RNG)
              .split(X, y0, groups))
split = {"train_rows": len(tr), "test_rows": len(te),
         "train_conditions": len(set(groups[tr])),
         "test_conditions": len(set(groups[te])),
         "overlap": len(set(groups[tr]) & set(groups[te]))}
pd.Series(split).to_csv(f"{R}/split.csv")
print(f"\nsplit: {split['train_rows']} train rows from "
      f"{split['train_conditions']} conditions | {split['test_rows']} test rows "
      f"from {split['test_conditions']} conditions | overlap {split['overlap']}")


def build():
    return {
        "Logistic Regression": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, C=0.3,
                                       class_weight="balanced", random_state=RNG))]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=20, n_jobs=-1,
            class_weight="balanced_subsample", random_state=RNG),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=.05, early_stopping=False,
            class_weight="balanced", random_state=RNG),
    }


# ---------------------------------------------------------------- 4. models
rows, roc_store, fitted = [], {}, {}
for t in TARGETS:
    y = df[t].values
    base = max(y[te].mean(), 1 - y[te].mean())
    tn, fp, fn, tp = confusion_matrix(y[te], np.zeros(len(te), int),
                                      labels=[0, 1]).ravel()
    rows.append({"target": t, "model": "Baseline (always no)", "TN": tn, "FP": fp,
                 "FN": fn, "TP": tp, "accuracy": base, "balanced_accuracy": .5,
                 "precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": .5})
    for name, est in build().items():
        est.fit(X[tr], y[tr])
        p = est.predict_proba(X[te])[:, 1]
        pred = (p >= .5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred).ravel()
        prec = tp / (tp + fp) if tp + fp else 0.
        rec = tp / (tp + fn) if tp + fn else 0.
        spec = tn / (tn + fp) if tn + fp else 0.
        rows.append({"target": t, "model": name, "TN": tn, "FP": fp, "FN": fn,
                     "TP": tp, "accuracy": (tp + tn) / len(te),
                     "balanced_accuracy": (rec + spec) / 2, "precision": prec,
                     "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.,
                     "roc_auc": roc_auc_score(y[te], p)})
        if name == "Random Forest":
            fitted[t] = est
        if name == "Logistic Regression":
            roc_store[t] = roc_curve(y[te], p)

res = pd.DataFrame(rows)
res["baseline_accuracy"] = res.target.map(
    {t: max(df[t].values[te].mean(), 1 - df[t].values[te].mean()) for t in TARGETS})
res.to_csv(f"{R}/results.csv", index=False)
print("\n" + res[["target", "model", "TN", "FP", "FN", "TP", "accuracy",
                  "baseline_accuracy", "balanced_accuracy", "precision",
                  "recall", "f1", "roc_auc"]].round(3).to_string(index=False))

# confusion matrix figure
fig, axes = plt.subplots(1, 5, figsize=(12, 2.6))
for ax, t in zip(axes, TARGETS):
    r = res[(res.target == t) & (res.model == "Logistic Regression")].iloc[0]
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]], float)
    ax.imshow(cm / cm.sum(), cmap="Blues", vmin=0, vmax=.6)
    for a in range(2):
        for b in range(2):
            ax.text(b, a, f"{int(cm[a,b]):,}", ha="center", va="center",
                    fontsize=9, color="white" if cm[a, b]/cm.sum() > .3 else "#222")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred 0", "pred 1"], fontsize=7)
    ax.set_yticklabels(["true 0", "true 1"], fontsize=7)
    ax.grid(False); ax.set_title(t, fontsize=10)
fig.suptitle("Confusion matrices on the held-out 20% (logistic regression)", y=1.04)
fig.tight_layout(); fig.savefig(f"{F}/fig3_confusion.png", bbox_inches="tight")
plt.close(fig)

# ROC curves
fig, ax = plt.subplots(figsize=(3.5, 3.2))
for t in TARGETS:
    fpr, tpr, _ = roc_store[t]
    a = res[(res.target == t) & (res.model == "Logistic Regression")].roc_auc.iloc[0]
    ax.plot(fpr, tpr, lw=1.4, label=f"{t} ({a:.3f})")
ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves, held-out 20%"); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f"{F}/fig4_roc.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 5. SHAP
import shap
srows = {}
for t in TARGETS:
    sv = shap.TreeExplainer(fitted[t]).shap_values(X[te])
    sv = sv[:, :, 1] if getattr(sv, "ndim", 2) == 3 else sv
    srows[t] = np.abs(sv).mean(axis=0)
sh = pd.DataFrame(srows, index=[LABEL[f] for f in FEATURES])
sh.to_csv(f"{R}/shap_importance.csv")
print("\nSHAP importance (mean |SHAP|):\n" + sh.round(4).to_string())

fam = sh.copy()
fam["family"] = [FAMILY[i] for i in fam.index]
famsum = fam.groupby("family")[TARGETS].sum().T[
    ["Strength/Extraction", "Recipe", "Acidity", "Temperature"]]
famsum.to_csv(f"{R}/shap_by_family.csv")
print("\nSHAP summed by family:\n" + famsum.round(4).to_string())

fig, axes = plt.subplots(1, 5, figsize=(13, 3.0))
for ax, t in zip(axes, TARGETS):
    d = sh[t].sort_values()
    ax.barh(d.index, d.values, color=[COL[FAMILY[i]] for i in d.index],
            edgecolor="white")
    ax.set_title(t, fontsize=10); ax.tick_params(labelsize=7)
    ax.set_xlabel("mean |SHAP|", fontsize=8)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()]
fig.legend(h, COL.keys(), loc="lower center", ncol=4, fontsize=8, frameon=False,
           bbox_to_anchor=(.5, -.07))
fig.suptitle("SHAP: which measurements drive each flavour", y=1.03)
fig.tight_layout(); fig.savefig(f"{F}/fig5_shap.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 6. rate model
bl = (df.groupby(["Batch", "Brew"], as_index=False)
        .agg({**{f: "first" for f in FEATURES}, **{t: "mean" for t in TARGETS}}))
Xb, gb = bl[FEATURES].values, bl["Brew"].values
rrows = {}
for t in TARGETS:
    y = bl[t].values
    pr = np.zeros(len(y))
    for a, b in LeaveOneGroupOut().split(Xb, y, gb):
        pr[b] = Pipeline([("sc", StandardScaler()),
                          ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))]
                         ).fit(Xb[a], y[a]).predict(Xb[b])
    rrows[t] = {"r2": 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                "mae_pp": 100 * mean_absolute_error(y, pr)}
    bl[f"pred_{t}"] = pr
rate = pd.DataFrame(rrows).T.round(3)
rate.to_csv(f"{R}/rate_model.csv")
bl.to_csv(f"{R}/batch_predictions.csv", index=False)
print("\nBatch-level rate model (leave-one-condition-out):\n" + rate.to_string())

fig, axes = plt.subplots(1, 5, figsize=(13, 2.4))
for ax, t in zip(axes, TARGETS):
    yv, pv = bl[t] * 100, bl[f"pred_{t}"] * 100
    ax.scatter(yv, pv, s=13, color="#1f4e79", alpha=.7, edgecolor="white",
               linewidth=.4)
    lo, hi = min(yv.min(), pv.min()) - 3, max(yv.max(), pv.max()) + 3
    ax.plot([lo, hi], [lo, hi], "--", color="#8c1d1d", lw=1.1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(f"{t}   R2 = {rate.loc[t,'r2']:+.2f}", fontsize=9)
    ax.set_xlabel("observed %", fontsize=8); ax.tick_params(labelsize=7)
axes[0].set_ylabel("predicted %", fontsize=8)
fig.suptitle("Predicting the percentage of consumers who report each flavour", y=1.05)
fig.tight_layout(); fig.savefig(f"{F}/fig6_rate.png", bbox_inches="tight")
plt.close(fig)

print(f"\ndone. results in {R}/, figures in {F}/")
