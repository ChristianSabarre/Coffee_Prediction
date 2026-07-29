"""
Modelling pipeline for the coffee taste-descriptor prediction study.

Evaluation design notes (these matter, see Sec. "validation" in the paper):

  * Groups are the 27 target brew conditions. A condition never appears in both
    a training and a test fold.
  * Fold membership is assigned by RANDOM permutation of the conditions, not by
    scikit-learn's default GroupKFold. Default GroupKFold walks the sorted group
    labels, which for this factorial design packs the three temperature variants
    of one (TDS, PE) cell into the same fold. Strength and extraction are then
    constant inside every test fold and only temperature varies, so per-fold AUC
    collapses to ~0.5 regardless of how good the model is.
  * Metrics are computed on POOLED out-of-fold predictions, not averaged per
    fold. Every prediction is still out-of-fold; pooling just avoids scoring
    inside slices of the design space that contain no predictive contrast.
  * Uncertainty comes from repeating the whole procedure with different random
    condition-to-fold assignments.

Run:  python src/pipeline.py
"""
import json
import os
import warnings

# Cap BLAS/OpenMP threads BEFORE importing numpy/sklearn. Without this, an outer
# GridSearchCV(n_jobs=-1) whose estimator also sets n_jobs=-1 oversubscribes badly:
# every worker process spawns a full thread pool, and the run dies with MemoryError.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RNG = 42
REPEATS = 5
N_SPLITS = 9
NJOBS = 6          # parallelism for the OUTER search only; estimators stay single-threaded
OUT = "results"
os.makedirs(OUT, exist_ok=True)

TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp",
            "pH", "TA",
            "TDS__1", "Percent Extraction",
            "Dose", "Grind", "Brew Mass"]
FAMILY = {
    "Temperature": ["Brew Temperature", "Pour Temp", "90Sec Temp"],
    "Acidity": ["pH", "TA"],
    "Strength/Extraction": ["TDS__1", "Percent Extraction"],
    "Recipe/Dose": ["Dose", "Grind", "Brew Mass"],
}


def load():
    df = pd.read_csv("data/cotter_dataset.csv")
    df["TA"] = df["Final NaOH"] - df["Initial NaOH"]      # mL 0.1 M NaOH to pH 8.2
    df["Batch"] = df["Brew"] + "_S" + df["Session Number"].astype(str)
    return df


# ---------------------------------------------------------------- splitter
class ShuffledGroupKFold:
    """GroupKFold with the group->fold assignment randomly permuted.

    sklearn's GroupKFold is deterministic and assigns groups in sorted order,
    which is actively harmful for a balanced factorial design (see module note).
    """

    def __init__(self, n_splits=9, seed=0):
        self.n_splits = n_splits
        self.seed = seed

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def _folds(self, groups):
        uniq = np.unique(groups)
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(uniq))
        assign = {g: order[i] % self.n_splits for i, g in enumerate(uniq)}
        return np.array([assign[g] for g in groups])

    def split(self, X, y=None, groups=None):
        f = self._folds(groups)
        for k in range(self.n_splits):
            te = np.where(f == k)[0]
            tr = np.where(f != k)[0]
            if len(te) and len(tr):
                yield tr, te


# ---------------------------------------------------------------- models
def model_space():
    # NOTE: the no-skill baseline is handled separately, not through
    # DummyClassifier. Under pooled scoring a Dummy emits a slightly different
    # constant in each fold (each fold's own training prevalence), and pooling
    # those constants manufactures a ranking -> a "no-skill" AUC that is not 0.5.
    return {
        "LogReg": (
            Pipeline([("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=5000, class_weight="balanced",
                                                 random_state=RNG))]),
            {"clf__C": [0.03, 0.3, 3.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(n_estimators=300, random_state=RNG, n_jobs=1,
                                   class_weight="balanced_subsample"),
            {"max_depth": [3, 6], "min_samples_leaf": [20, 60]},
        ),
        "HistGB": (
            HistGradientBoostingClassifier(random_state=RNG, max_iter=150,
                                           early_stopping=False),
            {"max_depth": [2, 3], "learning_rate": [0.05, 0.1], "min_samples_leaf": [30]},
        ),
    }


def best_f1_threshold(y, p):
    grid = np.unique(np.round(np.quantile(p, np.linspace(0.01, 0.99, 99)), 5))
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def pooled_oof(X, y, groups, est, grid, seed):
    """One repeat: nested tuning inside each fold, pooled OOF predictions."""
    oof = np.full(len(y), np.nan)
    thr = []
    for tr, te in ShuffledGroupKFold(N_SPLITS, seed).split(X, y, groups):
        if grid:
            gs = GridSearchCV(clone(est), grid, scoring="roc_auc",
                              cv=ShuffledGroupKFold(4, seed + 1000), n_jobs=NJOBS)
            gs.fit(X[tr], y[tr], groups=groups[tr])
            m = gs.best_estimator_
        else:
            m = clone(est).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        thr.append(best_f1_threshold(y[tr], m.predict_proba(X[tr])[:, 1]))
    return oof, float(np.mean(thr))


def score(y, p, t):
    pred = (p >= t).astype(int)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
    }


def classification_experiment(df):
    X, groups = df[FEATURES].values, df["Brew"].values
    rows, store = [], {}
    for target in TARGETS:
        y = df[target].values

        # no-skill reference: one global constant for every tasting.
        # AUC is exactly 0.5, PR-AUC is the prevalence, and the F1 shown is the
        # F1 of labelling every tasting positive.
        const = np.full(len(y), 0.5)
        base = score(y, const, 0.5)
        rows.append({"target": target, "model": "NoSkill", "prevalence": float(y.mean()),
                     **{f"{k}_mean": float(v) for k, v in base.items()},
                     **{f"{k}_std": 0.0 for k in base}})
        store[f"{target}|NoSkill"] = const
        print(f"  {target:7s} {'NoSkill':13s} AUC={base['roc_auc']:.3f}"
              f"       PR={base['pr_auc']:.3f}  F1={base['f1']:.3f}")

        for name, (est, grid) in model_space().items():
            per_repeat = []
            for r in range(REPEATS):
                oof, t = pooled_oof(X, y, groups, est, grid, seed=RNG + r)
                per_repeat.append(score(y, oof, t))
                if r == 0:
                    store[f"{target}|{name}"] = oof
            m = pd.DataFrame(per_repeat)
            rec = {"target": target, "model": name, "prevalence": float(y.mean())}
            for c in m.columns:
                rec[f"{c}_mean"] = float(m[c].mean())
                rec[f"{c}_std"] = float(m[c].std())
            rows.append(rec)
            print(f"  {target:7s} {name:13s} AUC={rec['roc_auc_mean']:.3f}"
                  f"±{rec['roc_auc_std']:.3f}  PR={rec['pr_auc_mean']:.3f}"
                  f"  F1={rec['f1_mean']:.3f}")
    return pd.DataFrame(rows), store


# ---------------------------------------------------------------- ceilings
def _oracle_auc_from_beta(mu, var_p, n_mc=400_000, seed=RNG):
    """AUC of an oracle that knows each batch's TRUE probability p.

    With p ~ f, and two independent tastings, one positive and one negative,
        AUC = E[p1 (1-p0) 1(p1>p0)] / (mu (1-mu)).
    f is approximated by the Beta with the given mean and variance (method of
    moments). Evaluated by sorting rather than pairwise, so it is O(N log N).
    """
    if var_p <= 1e-9:
        return 0.5
    k = mu * (1 - mu) / var_p - 1.0
    if k <= 0:
        return 0.5
    rng = np.random.default_rng(seed)
    p = np.sort(rng.beta(mu * k, (1 - mu) * k, size=n_mc))
    # prefix sum of (1-p_j) over j strictly below i
    pref = np.concatenate([[0.0], np.cumsum(1.0 - p)[:-1]])
    num = float(np.sum(p * pref)) / (n_mc ** 2)
    return num / (mu * (1 - mu))


def _variance_components(df, t, key):
    """Between-group variance of the TRUE probability, with binomial noise removed.

    An observed group rate r has Var(r) = Var(p) + E[p(1-p)/n]; and r(1-r)/(n-1)
    is unbiased for p(1-p)/n. Subtracting recovers Var(p).
    """
    g = df.groupby(key)[t]
    r, n = g.mean().values, g.size().values
    var_obs = float(r.var(ddof=1))
    binom = float(np.mean(r * (1 - r) / (n - 1)))
    return var_obs, binom, max(var_obs - binom, 0.0), r, n


def ceilings(df, n_perm=2000):
    """Upper bound on AUC for any model that sees only brew-level features.

    The bound is anchored at the CONDITION level (118 tastings per condition),
    not the batch level. With only ~20 tastings per batch the binomial noise in
    a batch rate is as large as the entire between-batch spread, so the
    batch-level variance correction is too unstable to quote - for Sweet it
    subtracts the whole signal and returns a ceiling of 0.5, which the fitted
    models then visibly exceed. Condition rates are ~6x better resolved and give
    a stable estimate. Batch-level figures are still reported for reference.

    A label permutation test accompanies each estimate: it asks whether the
    observed between-condition spread is larger than what random assignment of
    the same responses would produce.
    """
    out = {}
    rng = np.random.default_rng(RNG)
    for t in TARGETS:
        y = df[t].values
        mu = float(y.mean())

        cv_obs, cv_bin, cv_true, rc, nc = _variance_components(df, t, "Brew")
        bv_obs, bv_bin, bv_true, rb, nb = _variance_components(df, t, "Batch")

        corrected = _oracle_auc_from_beta(mu, cv_true)
        in_sample = roc_auc_score(y, df.groupby("Batch")[t].transform("mean").values)

        codes = pd.factorize(df["Brew"])[0]
        obs_sd = float(np.sqrt(cv_obs))
        null = np.array([pd.Series(y[rng.permutation(len(y))]).groupby(codes)
                         .mean().std(ddof=1) for _ in range(n_perm)])
        pval = float((null >= obs_sd).mean())

        out[t] = {
            "corrected_oracle_auc": float(corrected),
            "in_sample_batch_oracle_auc": float(in_sample),
            "condition_sd_observed": obs_sd,
            "condition_sd_binomial": float(np.sqrt(cv_bin)),
            "condition_sd_true": float(np.sqrt(cv_true)),
            "batch_sd_observed": float(np.sqrt(bv_obs)),
            "batch_sd_binomial": float(np.sqrt(bv_bin)),
            "batch_sd_true": float(np.sqrt(bv_true)),
            "permutation_p": pval,
            "condition_rate_min": float(rc.min()), "condition_rate_max": float(rc.max()),
        }
        print(f"  {t:7s} ceiling={corrected:.3f}  SD_true(cond)={np.sqrt(cv_true):.4f}"
              f"  perm p={pval:.4f}"
              f"{'   <- no reliable signal' if pval > 0.05 else ''}")
    return out


# ---------------------------------------------------------------- CV design demo
def validation_demo(df):
    """Quantify (a) leakage from ignoring groups, (b) the confounded-fold artifact."""
    X, groups = df[FEATURES].values, df["Brew"].values
    est = Pipeline([("sc", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))])
    out = {}
    for t in TARGETS:
        y = df[t].values
        # (a) naive row-wise KFold -> same brew on both sides
        from sklearn.model_selection import KFold
        oof = np.zeros(len(y))
        for tr, te in KFold(9, shuffle=True, random_state=RNG).split(X):
            oof[te] = clone(est).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        naive = roc_auc_score(y, oof)

        # (b) sklearn's default sorted GroupKFold, scored per fold vs pooled
        oof = np.zeros(len(y))
        per_fold = []
        for tr, te in GroupKFold(N_SPLITS).split(X, y, groups):
            oof[te] = clone(est).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            per_fold.append(roc_auc_score(y[te], oof[te]))
        sorted_perfold, sorted_pooled = float(np.mean(per_fold)), roc_auc_score(y, oof)

        # (c) shuffled grouped folds, per fold vs pooled
        oof = np.zeros(len(y))
        per_fold = []
        for tr, te in ShuffledGroupKFold(N_SPLITS, RNG).split(X, y, groups):
            oof[te] = clone(est).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            per_fold.append(roc_auc_score(y[te], oof[te]))
        out[t] = {
            "naive_kfold_pooled_auc": float(naive),
            "sorted_groupkfold_perfold_auc": sorted_perfold,
            "sorted_groupkfold_pooled_auc": float(sorted_pooled),
            "shuffled_groupkfold_perfold_auc": float(np.mean(per_fold)),
            "shuffled_groupkfold_pooled_auc": float(roc_auc_score(y, oof)),
        }
        print(f"  {t:7s} naive={naive:.3f} | sortedGKF per-fold={sorted_perfold:.3f} "
              f"pooled={sorted_pooled:.3f} | shuffled per-fold="
              f"{np.mean(per_fold):.3f} pooled={out[t]['shuffled_groupkfold_pooled_auc']:.3f}")
    return out


# ---------------------------------------------------------------- rate regression
def rate_regression(df):
    batch = (df.groupby(["Batch", "Brew"], as_index=False)
               .agg({**{f: "first" for f in FEATURES},
                     **{t: "mean" for t in TARGETS}, "Judge": "size"})
               .rename(columns={"Judge": "n_tastings"}))
    X, groups = batch[FEATURES].values, batch["Brew"].values
    res, preds = {}, {}
    for t in TARGETS:
        y = batch[t].values
        for name, mk in [
            ("Ridge", lambda: Pipeline([("sc", StandardScaler()),
                                        ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))])),
            ("RandomForest", lambda: RandomForestRegressor(
                n_estimators=500, min_samples_leaf=3, random_state=RNG, n_jobs=NJOBS)),
        ]:
            p = np.zeros(len(y))
            for tr, te in LeaveOneGroupOut().split(X, y, groups):
                p[te] = mk().fit(X[tr], y[tr]).predict(X[te])
            ss_res = float(((y - p) ** 2).sum())
            ss_tot = float(((y - y.mean()) ** 2).sum())
            res[f"{t}|{name}"] = {"r2": 1 - ss_res / ss_tot,
                                  "mae": float(mean_absolute_error(y, p)),
                                  "pearson": float(np.corrcoef(y, p)[0, 1])}
            preds[f"{t}|{name}"] = p
            print(f"  {t:7s} {name:13s} R2={res[f'{t}|{name}']['r2']:+.3f} "
                  f"MAE={res[f'{t}|{name}']['mae']:.4f} r={res[f'{t}|{name}']['pearson']:+.3f}")
    for k, v in preds.items():
        batch["pred_" + k.replace("|", "_")] = v
    return batch, res


# ---------------------------------------------------------------- importance
def importances(df, n_perm=12):
    """Permutation importance measured on the POOLED out-of-fold AUC."""
    X, groups = df[FEATURES].values, df["Brew"].values
    per_feat, per_fam = {}, {}
    rng = np.random.default_rng(RNG)
    for t in TARGETS:
        y = df[t].values
        feat_drop = {f: [] for f in FEATURES}
        fam_drop = {k: [] for k in FAMILY}
        for r in range(REPEATS):
            sp = list(ShuffledGroupKFold(N_SPLITS, RNG + r).split(X, y, groups))
            models = []
            base = np.zeros(len(y))
            for tr, te in sp:
                m = RandomForestClassifier(n_estimators=300, max_depth=6,
                                           min_samples_leaf=20, n_jobs=NJOBS,
                                           class_weight="balanced_subsample",
                                           random_state=RNG).fit(X[tr], y[tr])
                models.append(m)
                base[te] = m.predict_proba(X[te])[:, 1]
            base_auc = roc_auc_score(y, base)

            def drop(cols):
                idx = [FEATURES.index(c) for c in cols]
                vals = []
                for _ in range(n_perm):
                    p = np.zeros(len(y))
                    for m, (tr, te) in zip(models, sp):
                        Xt = X[te].copy()
                        Xt[:, idx] = Xt[rng.permutation(len(Xt))][:, idx]
                        p[te] = m.predict_proba(Xt)[:, 1]
                    vals.append(base_auc - roc_auc_score(y, p))
                return float(np.mean(vals))

            for f in FEATURES:
                feat_drop[f].append(drop([f]))
            for k, cols in FAMILY.items():
                fam_drop[k].append(drop(cols))
        per_feat[t] = {f: float(np.mean(v)) for f, v in feat_drop.items()}
        per_fam[t] = {k: float(np.mean(v)) for k, v in fam_drop.items()}
        print(f"  {t:7s} " + "  ".join(f"{k}={v:+.4f}" for k, v in per_fam[t].items()))
    return per_feat, per_fam


if __name__ == "__main__":
    df = load()
    print(f"{len(df)} tastings | {df['Brew'].nunique()} conditions | "
          f"{df['Batch'].nunique()} batches | {df['Judge'].nunique()} judges\n")

    print("== validation design ==", flush=True)
    demo = validation_demo(df)
    print("\n== ceilings ==", flush=True)
    ceil = ceilings(df)
    print("\n== classification ==", flush=True)
    clf, oof = classification_experiment(df)
    clf.to_csv(f"{OUT}/classification.csv", index=False)
    print("\n== rate regression ==", flush=True)
    batch, rate = rate_regression(df)
    batch.to_csv(f"{OUT}/batch_level.csv", index=False)
    print("\n== importance ==", flush=True)
    pf, pfam = importances(df)

    # skill = fraction of the attainable signal that the best model captures
    skill = {}
    print("\n== skill relative to the attainable ceiling ==")
    for t in TARGETS:
        sub = clf[(clf.target == t) & (clf.model != "NoSkill")]
        best = float(sub.roc_auc_mean.max())
        bm = sub.loc[sub.roc_auc_mean.idxmax(), "model"]
        c = ceil[t]["corrected_oracle_auc"]
        frac = (best - 0.5) / (c - 0.5) if c > 0.5 + 1e-6 else float("nan")
        skill[t] = {"best_model": bm, "best_auc": best, "ceiling": c,
                    "skill_fraction": float(frac)}
        print(f"  {t:7s} best={best:.3f} ({bm}) ceiling={c:.3f} "
              f"skill={frac*100:.0f}%")

    json.dump({"validation_demo": demo, "ceiling": ceil, "rate_regression": rate,
               "importance_feature": pf, "importance_family": pfam, "skill": skill},
              open(f"{OUT}/results.json", "w"), indent=2)
    np.savez(f"{OUT}/oof.npz", **oof)
    print("\nwrote results/")
