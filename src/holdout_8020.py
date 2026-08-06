"""
A clean 80/20 train/test split with confusion matrices, as requested in review.

Uses StratifiedGroupKFold(n_splits=5), which gives an 80/20 split that
    - keeps every brew condition whole (a brew is never in both sides), and
    - balances the positive-class ratio between train and test.

A plain random 80/20 on the 3,186 rows would leak: 118 people tasted each cup,
so the same brew would land on both sides and the model could memorise its
average response instead of learning chemistry. Grouping prevents that.

The nested cross-validation in pipeline.py remains the primary evaluation; this
is the simple, legible confirmation of it.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RNG = 42
df = pd.read_csv("data/cotter_dataset.csv")
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
X, groups = df[FEATURES].values, df["Brew"].values


def models():
    return {
        "LogReg": Pipeline([("sc", StandardScaler()),
                            ("clf", LogisticRegression(max_iter=5000, C=0.3,
                                                       class_weight="balanced",
                                                       random_state=RNG))]),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=6,
                                               min_samples_leaf=20, n_jobs=-1,
                                               class_weight="balanced_subsample",
                                               random_state=RNG),
        "HistGB": HistGradientBoostingClassifier(random_state=RNG, max_iter=150,
                                                 max_depth=3, learning_rate=0.05,
                                                 early_stopping=False,
                                                 class_weight="balanced"),
    }


rows = []
for t in TARGETS:
    y = df[t].values
    # one 80/20 split: groups kept whole, classes balanced
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RNG)
    tr, te = next(sgkf.split(X, y, groups))

    if t == TARGETS[0]:
        print(f"SPLIT (identical structure for every descriptor)")
        print(f"  train : {len(tr):5d} tastings from {len(set(groups[tr])):2d} brew conditions")
        print(f"  test  : {len(te):5d} tastings from {len(set(groups[te])):2d} brew conditions")
        print(f"  overlap in conditions: {len(set(groups[tr]) & set(groups[te]))}  "
              f"(must be 0)\n")

    for name, est in models().items():
        est.fit(X[tr], y[tr])
        p = est.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred).ravel()
        acc = (tp + tn) / len(te)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"target": t, "model": name,
                     "train_prev": round(float(y[tr].mean()), 3),
                     "test_prev": round(float(y[te].mean()), 3),
                     "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "accuracy": acc, "baseline_acc": max(y[te].mean(), 1 - y[te].mean()),
                     "balanced_acc": (rec + spec) / 2, "precision": prec,
                     "recall": rec, "specificity": spec, "f1": f1,
                     "roc_auc": roc_auc_score(y[te], p)})

out = pd.DataFrame(rows)
out.to_csv("results/holdout_8020.csv", index=False)

pd.set_option("display.width", 200)
print(out[["target", "model", "TN", "FP", "FN", "TP", "accuracy", "baseline_acc",
           "balanced_acc", "precision", "recall", "f1", "roc_auc"]]
      .round(3).to_string(index=False))

print("\n\nSanity: stratification kept the class ratio close between train and test")
print(out[out.model == "LogReg"][["target", "train_prev", "test_prev"]]
      .to_string(index=False))

print("\n\nHold-out AUC vs the cross-validated AUC (should be in the same region):")
cv = pd.read_csv("results/classification.csv")
for t in TARGETS:
    h = out[(out.target == t) & (out.model == "LogReg")].roc_auc.iloc[0]
    c = cv[(cv.target == t) & (cv.model == "LogReg")].roc_auc_mean.iloc[0]
    print(f"  {t:8s} hold-out {h:.3f}   cross-validated {c:.3f}")
