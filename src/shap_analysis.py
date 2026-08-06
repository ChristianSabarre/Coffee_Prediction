"""
SHAP explainability, as requested in review.

Shapley values come from cooperative game theory: if the features are players
cooperating to produce a prediction, how much credit does each one deserve?
SHAP computes them for a fitted model. TreeSHAP is exact and fast for forests.

This runs SHAP on the random forest for all five descriptors, using the same
grouped 80/20 split as src/holdout_8020.py so the explanation describes a model
evaluated on brews it has never seen.

It also cross-checks SHAP against the permutation importance already in the
paper. If two methods built on different principles agree, the conclusion about
which measurements matter is robust to the choice of method.

Writes results/shap_importance.csv and two figures.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

RNG = 42
df = pd.read_csv("data/cotter_dataset.csv")
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
NICE = ["Brew temp", "Pour temp", "90s temp", "pH", "Titratable acidity",
        "TDS", "Extraction", "Dose", "Grind", "Brew mass"]
FAMILY = {"Brew temp": "Temperature", "Pour temp": "Temperature",
          "90s temp": "Temperature", "pH": "Acidity",
          "Titratable acidity": "Acidity", "TDS": "Strength/Extraction",
          "Extraction": "Strength/Extraction", "Dose": "Recipe",
          "Grind": "Recipe", "Brew mass": "Recipe"}
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
X, groups = df[FEATURES].values, df["Brew"].values

rows, store = [], {}
for t in TARGETS:
    y = df[t].values
    tr, te = next(StratifiedGroupKFold(5, shuffle=True,
                                       random_state=RNG).split(X, y, groups))
    rf = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                class_weight="balanced_subsample", n_jobs=-1,
                                random_state=RNG).fit(X[tr], y[tr])

    sv = shap.TreeExplainer(rf).shap_values(X[te])
    sv = sv[:, :, 1] if getattr(sv, "ndim", 2) == 3 else sv   # positive class
    mean_abs = np.abs(sv).mean(axis=0)
    store[t] = (sv, X[te])
    for f, v in zip(NICE, mean_abs):
        rows.append({"target": t, "feature": f, "family": FAMILY[f],
                     "mean_abs_shap": float(v)})
    top = NICE[int(np.argmax(mean_abs))]
    print(f"{t:8s} top feature: {top:20s}  "
          f"temperature family total: "
          f"{sum(v for f, v in zip(NICE, mean_abs) if FAMILY[f]=='Temperature'):.4f}",
          flush=True)

imp = pd.DataFrame(rows)
imp.to_csv("results/shap_importance.csv", index=False)

# ---------------------------------------------------------------- by family
fam = (imp.groupby(["target", "family"]).mean_abs_shap.sum()
       .unstack()[["Strength/Extraction", "Recipe", "Acidity", "Temperature"]])
print("\n=== SHAP importance summed by family ===")
print(fam.loc[TARGETS].round(4).to_string())

print("\n=== does SHAP agree with permutation importance? ===")
perm = pd.DataFrame(json.load(open("results/results.json"))["importance_family"]).T
perm = perm.rename(columns={"Strength/Extraction": "Strength/Extraction",
                            "Recipe/Dose": "Recipe"})
print(f"{'':8s} {'SHAP ranking (high to low)':46s} {'agrees?':>8s}")
for t in TARGETS:
    s_order = list(fam.loc[t].sort_values(ascending=False).index)
    p_order = list(perm.loc[t].sort_values(ascending=False).index)
    p_order = ["Recipe" if x == "Recipe/Dose" else x for x in p_order]
    same_last = s_order[-1] == p_order[-1]
    print(f"{t:8s} {' > '.join(s_order):46s} "
          f"{'yes' if same_last else 'no':>8s}")
print("\n(agreement column = do both methods rank the SAME family last)")

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
colors = {"Strength/Extraction": "#8c1d1d", "Recipe": "#c47f4a",
          "Acidity": "#3b6ea5", "Temperature": "#7aa6c2"}
for ax, t in zip(axes, TARGETS):
    d = imp[imp.target == t].sort_values("mean_abs_shap")
    ax.barh(d.feature, d.mean_abs_shap,
            color=[colors[f] for f in d.family], edgecolor="white")
    ax.set_title(t, fontsize=10)
    ax.tick_params(labelsize=7)
    ax.set_xlabel("mean |SHAP|", fontsize=8)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
fig.legend(h, colors.keys(), loc="lower center", ncol=4, fontsize=8,
           frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("SHAP feature importance, random forest, held-out brews", y=1.02)
fig.tight_layout()
fig.savefig("figures/fig12_shap.png", dpi=200, bbox_inches="tight")

sv, Xte = store["Sour"]
plt.figure()
shap.summary_plot(sv, Xte, feature_names=NICE, show=False, max_display=10)
plt.title("SHAP summary, Sour", fontsize=11)
plt.tight_layout()
plt.savefig("figures/fig13_shap_beeswarm_sour.png", dpi=200, bbox_inches="tight")
print("\nwrote results/shap_importance.csv, figures/fig12_shap.png, "
      "figures/fig13_shap_beeswarm_sour.png")
