"""Variance decomposition: is there real between-brew signal for each descriptor?"""
import numpy as np
import pandas as pd

df = pd.read_csv("data/cotter_dataset.csv")
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]
df["Batch"] = df["Brew"] + "_S" + df["Session Number"].astype(str)

TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
print(f"{'target':8s} {'mu':>6s} | {'level':10s} {'n/grp':>6s} {'SD_obs':>7s} "
      f"{'SD_binom':>8s} {'SD_true':>8s} {'signal?':>8s}")
print("-" * 78)
for t in TARGETS:
    mu = df[t].mean()
    for level, key in [("batch", "Batch"), ("condition", "Brew")]:
        g = df.groupby(key)[t]
        r, n = g.mean().values, g.size().values
        var_obs = r.var(ddof=1)
        binom = np.mean(r * (1 - r) / (n - 1))
        var_true = var_obs - binom
        sd = np.sqrt(max(var_true, 0))
        flag = "yes" if var_true > 0.25 * binom else ("weak" if var_true > 0 else "no")
        print(f"{t:8s} {mu:6.3f} | {level:10s} {n.mean():6.1f} {np.sqrt(var_obs):7.4f} "
              f"{np.sqrt(binom):8.4f} {sd:8.4f} {flag:>8s}")
    print()

# permutation test: shuffle tastings across batches, how big does SD_obs get?
print("permutation test on between-CONDITION spread (1000 shuffles)")
rng = np.random.default_rng(0)
for t in TARGETS:
    y = df[t].values
    obs = df.groupby("Brew")[t].mean().std(ddof=1)
    null = []
    idx = np.arange(len(y))
    codes = pd.factorize(df["Brew"])[0]
    for _ in range(1000):
        yp = y[rng.permutation(idx)]
        null.append(pd.Series(yp).groupby(codes).mean().std(ddof=1))
    null = np.array(null)
    p = (null >= obs).mean()
    print(f"  {t:8s} observed SD={obs:.4f}  null mean={null.mean():.4f} "
          f"null 95th={np.quantile(null,0.95):.4f}  p={p:.4f}")
