"""
Uncertainty quantification for the three claims that previously had none.

1. The ceiling is a point estimate built from 27 conditions. Bootstrap it.
2. "96% of the attainable signal" divides one estimate by another. Bootstrap the
   ratio, resampling CONDITIONS (the independent unit) so numerator and
   denominator move together.
3. "Logistic regression beats random forest" rests on 0.630 vs 0.626 with no test.
   Paired bootstrap of the difference.

Also computes the batch-level ceiling with the same correction, so the choice to
anchor at condition level is justified with numbers instead of assertion.

Writes results/uncertainty.json.
"""
import importlib.util
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location("pipe", "src/pipeline.py")
pipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipe)

N_BOOT = 2000
N_MC = 30_000            # inside the bootstrap; enough for an interval
rng = np.random.default_rng(pipe.RNG)

df = pipe.load()
conds = df["Brew"].values
uniq = np.unique(conds)
idx_by_cond = {c: np.where(conds == c)[0] for c in uniq}


def ceiling_from(y_sub, key_sub):
    """Variance-corrected oracle AUC from a set of tastings grouped by key."""
    s = pd.DataFrame({"y": y_sub, "k": key_sub})
    g = s.groupby("k")["y"]
    r, n = g.mean().values, g.size().values
    ok = n > 1
    r, n = r[ok], n[ok]
    if len(r) < 3:
        return np.nan
    var_obs = r.var(ddof=1)
    binom = np.mean(r * (1 - r) / (n - 1))
    return pipe._oracle_auc_from_beta(float(y_sub.mean()),
                                      max(var_obs - binom, 0.0), n_mc=N_MC,
                                      seed=int(rng.integers(1 << 30)))


STORED = json.load(open("results/results.json"))["ceiling"]

out = {}
for t in pipe.TARGETS:
    y = df[t].values
    batch = df["Batch"].values

    # point estimate as quoted in the paper (computed there with n_mc=400k)
    point_cond = STORED[t]["corrected_oracle_auc"]
    point_batch = ceiling_from(y, batch)

    # model OOF predictions (repeat 0), saved by src/confusion.py
    oof = {m: np.load(f"results/oof_{t}_{m}.npy") for m in ("LogReg", "RandomForest")}
    auc_point = {m: roc_auc_score(y, p) for m, p in oof.items()}

    boot_ceil, boot_skill, boot_diff = [], [], []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_cond[c] for c in pick])
        yb = y[rows]
        if len(np.unique(yb)) < 2:
            continue
        # give each DRAWN condition its own id, so a condition sampled twice counts
        # as two groups rather than one double-sized group
        cb = np.repeat(np.arange(len(pick)), [len(idx_by_cond[c]) for c in pick])
        c_ceil = ceiling_from(yb, cb)
        if np.isnan(c_ceil):
            continue
        boot_ceil.append(c_ceil)
        a_lr = roc_auc_score(yb, oof["LogReg"][rows])
        a_rf = roc_auc_score(yb, oof["RandomForest"][rows])
        boot_diff.append(a_lr - a_rf)
        if c_ceil > 0.5005:
            boot_skill.append((a_lr - 0.5) / (c_ceil - 0.5))

    bc = np.array(boot_ceil)
    bs = np.array(boot_skill)
    bd = np.array(boot_diff)
    out[t] = {
        "ceiling_condition": float(point_cond),
        "ceiling_batch": float(point_batch),
        "ceiling_ci": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
        "auc_logreg": float(auc_point["LogReg"]),
        "auc_rf": float(auc_point["RandomForest"]),
        "skill_pct": float(100 * (auc_point["LogReg"] - 0.5) / (point_cond - 0.5))
                     if point_cond > 0.5005 else None,
        "skill_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                    if len(bs) > 50 else None,
        "logreg_minus_rf": float(auc_point["LogReg"] - auc_point["RandomForest"]),
        "diff_ci": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
        "diff_p_two_sided": float(2 * min((bd <= 0).mean(), (bd >= 0).mean())),
    }
    o = out[t]
    sk = f"{100*o['skill_ci'][0]:.0f}-{100*o['skill_ci'][1]:.0f}%" if o["skill_ci"] else "n/a"
    print(f"{t:8s} ceiling {o['ceiling_condition']:.3f} "
          f"[{o['ceiling_ci'][0]:.3f}, {o['ceiling_ci'][1]:.3f}]  "
          f"batch-level {o['ceiling_batch']:.3f}  |  skill {sk}  |  "
          f"LR-RF {o['logreg_minus_rf']:+.4f} "
          f"[{o['diff_ci'][0]:+.3f}, {o['diff_ci'][1]:+.3f}] p={o['diff_p_two_sided']:.2f}",
          flush=True)

json.dump(out, open("results/uncertainty.json", "w"), indent=2)
print("\nwrote results/uncertainty.json")
