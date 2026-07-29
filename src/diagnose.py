"""Why is individual-level AUC ~0.50 when batch-level r ~ 0.57? Find out."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/cotter_dataset.csv")
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]
df["Batch"] = df["Brew"] + "_S" + df["Session Number"].astype(str)

t = "Sour"
y = df[t].values
print("prevalence:", y.mean().round(4), " n =", len(y))

# ---- 1. what is the true ceiling? oracle = true batch rate, scored in-sample
rate_all = df.groupby("Batch")[t].transform("mean").values
print("\nORACLE (in-sample batch rate) AUC:", round(roc_auc_score(y, rate_all), 4))
r = df.groupby("Batch")[t].mean()
print("  batch rate: min=%.3f max=%.3f mean=%.3f std=%.3f" % (r.min(), r.max(), r.mean(), r.std()))

cond = df.groupby("Brew")[t].transform("mean").values
print("ORACLE (condition rate) AUC:", round(roc_auc_score(y, cond), 4))
rc = df.groupby("Brew")[t].mean()
print("  condition rate: min=%.3f max=%.3f std=%.3f" % (rc.min(), rc.max(), rc.std()))

# ---- 2. simple model, grouped by condition, only the two strong features
for feats in (["TDS__1"], ["TDS__1", "TA"],
              ["TDS__1", "TA", "Percent Extraction", "pH", "Brew Temperature"]):
    X = df[feats].values
    g = df["Brew"].values
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=9).split(X, y, g):
        m = Pipeline([("s", StandardScaler()),
                      ("c", LogisticRegression(max_iter=2000))]).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    print(f"\nLogReg {feats} -> pooled OOF AUC = {roc_auc_score(y, oof):.4f}")
    per_fold = []
    for tr, te in GroupKFold(n_splits=9).split(X, y, g):
        per_fold.append(roc_auc_score(y[te], oof[te]))
    print("   per-fold mean = %.4f  (folds: %s)" %
          (np.mean(per_fold), np.round(per_fold, 3).tolist()))

# ---- 3. the suspicion: does holding out whole conditions destroy the signal?
X = df[["TDS__1", "TA"]].values
g = df["Brew"].values
oof = np.zeros(len(y))
for tr, te in GroupKFold(n_splits=9).split(X, y, g):
    m = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=2000))]).fit(X[tr], y[tr])
    oof[te] = m.predict_proba(X[te])[:, 1]
d = pd.DataFrame({"batch": df["Batch"], "cond": df["Brew"], "y": y, "p": oof})
bb = d.groupby("batch").agg(obs=("y", "mean"), pred=("p", "mean"))
print("\ncorrelation between OOF predicted prob and observed batch rate: %.4f"
      % bb["obs"].corr(bb["pred"]))
print("predicted prob spread across batches: %.4f  (observed spread %.4f)"
      % (bb["pred"].std(), bb["obs"].std()))

# ---- 4. per-fold AUC computed on the fold ONLY (what the pipeline reports)
print("\nper-fold AUC where each fold has only 3 conditions:")
for i, (tr, te) in enumerate(GroupKFold(n_splits=9).split(X, y, g)):
    conds = sorted(set(g[te]))
    sub = d.iloc[te]
    bo = sub.groupby("batch").agg(obs=("y", "mean"), pred=("p", "mean"))
    print(f"  fold {i}: {conds}  AUC={roc_auc_score(y[te], oof[te]):.3f} "
          f"obs-rate-range={bo['obs'].min():.2f}-{bo['obs'].max():.2f} "
          f"pred-range={bo['pred'].min():.2f}-{bo['pred'].max():.2f}")
