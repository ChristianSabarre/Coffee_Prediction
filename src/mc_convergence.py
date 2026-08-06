"""
How many Monte Carlo draws does the ceiling integral actually need?

400,000 is not derived from the data. It is the sample size for the numerical
integration of E[p1(1-p0)1(p1>p0)]. The justification is convergence: the
estimate must be stable to far finer precision than we report, and its Monte
Carlo error must be negligible next to the statistical uncertainty from having
only 27 conditions.
"""
import numpy as np
import pandas as pd

df = pd.read_csv("data/cotter_dataset.csv")
y = df["Sour"].values
g = df.groupby("Brew")["Sour"]
r, n = g.mean().values, g.size().values
mu = float(y.mean())
var_true = r.var(ddof=1) - np.mean(r * (1 - r) / (n - 1))
k = mu * (1 - mu) / var_true - 1.0
a, b = mu * k, (1 - mu) * k


def oracle(n_mc, seed):
    p = np.sort(np.random.default_rng(seed).beta(a, b, n_mc))
    pref = np.concatenate([[0.0], np.cumsum(1.0 - p)[:-1]])
    return float(np.sum(p * pref)) / n_mc**2 / (mu * (1 - mu))


print(f"Beta({a:.2f}, {b:.2f}), mu = {mu:.4f}\n")
print(f"{'draws':>10s} {'mean AUC':>10s} {'SD across 12 seeds':>20s} {'spread':>10s}")
print("-" * 56)
for n_mc in (1_000, 10_000, 50_000, 100_000, 400_000, 2_000_000):
    vals = np.array([oracle(n_mc, s) for s in range(12)])
    print(f"{n_mc:>10,d} {vals.mean():>10.5f} {vals.std(ddof=1):>20.6f} "
          f"{vals.max()-vals.min():>10.6f}")

print("\nfor comparison, the uncertainty that actually matters:")
print("  bootstrap 95% CI over the 27 conditions : [0.601, 0.661]  width 0.060")
v = np.array([oracle(400_000, s) for s in range(12)])
print(f"  Monte Carlo SD at 400,000 draws         : {v.std(ddof=1):.6f}")
print(f"  ratio                                   : "
      f"{0.060 / (2*1.96*v.std(ddof=1)):.0f}x smaller")
