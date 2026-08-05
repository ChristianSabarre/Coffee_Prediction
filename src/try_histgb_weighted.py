"""
Re-run gradient boosting WITH class weighting, to fix the one inconsistency in the
model comparison.

Logistic regression and random forest both use balanced class weights; histogram
gradient boosting did not, which makes the three-way comparison slightly unfair to
it. This reruns only HistGB, reusing pipeline.py's splitter, tuning loop, threshold
rule and scoring, so the new numbers are directly comparable to the stored ones.
Everything is deterministic, so the other models' results are unchanged and do not
need recomputing.
"""
import importlib.util
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

spec = importlib.util.spec_from_file_location("pipe", "src/pipeline.py")
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)          # __main__ guard means nothing runs on import

df = pipe.load()
X, groups = df[pipe.FEATURES].values, df["Brew"].values
GRID = {"max_depth": [2, 3], "learning_rate": [0.05, 0.1], "min_samples_leaf": [30]}

old = pd.read_csv("results/classification.csv")
rows = []

for t in pipe.TARGETS:
    y = df[t].values
    est = HistGradientBoostingClassifier(random_state=pipe.RNG, max_iter=150,
                                         early_stopping=False,
                                         class_weight="balanced")
    reps = []
    for r in range(pipe.REPEATS):
        oof, thr = pipe.pooled_oof(X, y, groups, est, GRID, seed=pipe.RNG + r)
        reps.append(pipe.score(y, oof, thr))
    m = pd.DataFrame(reps)
    rec = {"target": t, "model": "HistGB_weighted", "prevalence": float(y.mean())}
    for c in m.columns:
        rec[f"{c}_mean"] = float(m[c].mean())
        rec[f"{c}_std"] = float(m[c].std())
    rows.append(rec)

    o = old[(old.target == t) & (old.model == "HistGB")].iloc[0]
    print(f"{t:8s} AUC {o.roc_auc_mean:.3f} -> {rec['roc_auc_mean']:.3f}   "
          f"F1 {o.f1_mean:.3f} -> {rec['f1_mean']:.3f}   "
          f"recall {o.recall_mean:.3f} -> {rec['recall_mean']:.3f}   "
          f"Brier {o.brier_mean:.3f} -> {rec['brier_mean']:.3f}", flush=True)

new = pd.DataFrame(rows)
new.to_csv("results/histgb_weighted.csv", index=False)

print("\n=== does the ranking change? ===")
best_changes = []
for t in pipe.TARGETS:
    cur = old[(old.target == t) & (old.model != "NoSkill")][["model", "roc_auc_mean"]]
    w = float(new[new.target == t].roc_auc_mean.iloc[0])
    cur = pd.concat([cur[cur.model != "HistGB"],
                     pd.DataFrame([{"model": "HistGB_weighted", "roc_auc_mean": w}])])
    win = cur.loc[cur.roc_auc_mean.idxmax()]
    was = old[(old.target == t) & (old.model != "NoSkill")]
    was = was.loc[was.roc_auc_mean.idxmax(), "model"]
    changed = win.model != was
    best_changes.append(changed)
    print(f"  {t:8s} winner was {was:13s} now {win.model:16s} "
          f"({win.roc_auc_mean:.3f}) {'<-- CHANGED' if changed else ''}")

print("\nranking changed for any descriptor:", any(best_changes))
