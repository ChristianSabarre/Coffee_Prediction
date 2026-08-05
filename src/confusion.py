"""
Confusion matrices and the full metric set, as requested.

Reproduces one repeat of the paper's cross-validation exactly (same splitter, same
seed, same nested tuning, same threshold rule: F1-optimal on the TRAINING fold only,
never the test fold). So the confusion matrices are leakage-free and consistent with
the precision/recall/F1 already reported.

Accuracy is reported next to the majority-class baseline, because with prevalences of
16-34% accuracy alone is misleading: always predicting "no" scores 84% on Fruit.

Writes results/confusion.csv and figures/fig11_confusion.png.
"""
import importlib.util
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location("pipe", "src/pipeline.py")
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)

NJOBS = 2                      # low, so this can share the machine
df = pipe.load()
X, groups = df[pipe.FEATURES].values, df["Brew"].values

MODELS = {
    "LogReg": (Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=5000,
                                                    class_weight="balanced",
                                                    random_state=pipe.RNG))]),
               {"clf__C": [0.03, 0.3, 3.0]}),
    "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=pipe.RNG,
                                            n_jobs=1,
                                            class_weight="balanced_subsample"),
                     {"max_depth": [3, 6], "min_samples_leaf": [20, 60]}),
}

def metrics(y, pred, tag, t, name, thr):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec_ = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    base = max(y.mean(), 1 - y.mean())              # majority-class accuracy
    print(f"{t:8s} {name:13s} {tag:8s} thr={thr:.2f}  TN={tn:4d} FP={fp:4d} "
          f"FN={fn:4d} TP={tp:4d}  acc={acc:.3f} (base {base:.3f})  "
          f"P={prec:.3f} R={rec:.3f} F1={f1:.3f}", flush=True)
    return ({"target": t, "model": name, "operating_point": tag,
             "threshold": round(float(thr), 3),
             "TN": tn, "FP": fp, "FN": fn, "TP": tp,
             "accuracy": acc, "baseline_accuracy": base, "accuracy_gain": acc - base,
             "balanced_accuracy": (rec + spec_) / 2,
             "precision": prec, "recall": rec, "specificity": spec_, "f1": f1},
            np.array([[tn, fp], [fn, tp]]))


rows, mats = [], {}
for t in pipe.TARGETS:
    y = df[t].values
    for name, (est, grid) in MODELS.items():
        oof, thr = pipe.pooled_oof(X, y, groups, est, grid, seed=pipe.RNG)
        np.save(f"results/oof_{t}_{name}.npy", oof)
        # (a) the paper's operating point: F1-optimal, chosen on training folds
        r, m = metrics(y, (oof >= thr).astype(int), "F1-opt", t, name, thr)
        rows.append(r); mats[(t, name)] = m
        # (b) the natural operating point for a class-weighted model
        r2, _ = metrics(y, (oof >= 0.5).astype(int), "0.50", t, name, 0.5)
        rows.append(r2)

out = pd.DataFrame(rows)
out.to_csv("results/confusion.csv", index=False)

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 5, figsize=(13, 5.2))
for j, t in enumerate(pipe.TARGETS):
    for i, name in enumerate(MODELS):
        ax = axes[i, j]
        cm = mats[(t, name)]
        ax.imshow(cm / cm.sum(), cmap="Blues", vmin=0, vmax=0.6)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, f"{cm[a, b]:,}", ha="center", va="center", fontsize=9,
                        color="white" if cm[a, b] / cm.sum() > 0.3 else "#222")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred 0", "pred 1"], fontsize=7.5)
        ax.set_yticklabels(["true 0", "true 1"], fontsize=7.5)
        ax.grid(False)
        if i == 0:
            ax.set_title(t, fontsize=10)
        if j == 0:
            ax.set_ylabel(name, fontsize=9)
fig.suptitle("Confusion matrices, pooled out-of-fold predictions "
             "(threshold tuned on training folds only)", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig11_confusion.png", dpi=200, bbox_inches="tight")
print("\nwrote results/confusion.csv and figures/fig11_confusion.png")

print("\n=== accuracy vs the no-information baseline (LogReg) ===")
piv = out[out.model == "LogReg"][["target", "operating_point", "accuracy",
                                  "baseline_accuracy", "accuracy_gain",
                                  "balanced_accuracy", "recall", "f1"]]
print(piv.round(3).to_string(index=False))
