"""
Why the AUC ceiling is usable as a benchmark and an accuracy ceiling is not.

A ceiling is only useful if there is room between the no-information baseline and
it. That gap is the scale you measure your model against. This computes both gaps.

  AUC       baseline = 0.5 always,  ceiling = oracle AUC
  Accuracy  baseline = max(mu, 1-mu),  ceiling = E[max(p, 1-p)] under the same
            fitted Beta, i.e. an oracle that knows every p and thresholds optimally
"""
import numpy as np
import pandas as pd

df = pd.read_csv("data/cotter_dataset.csv")
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
BEST = {"Sour": 0.630, "Bitter": 0.601, "Sweet": 0.577, "Fruit": 0.502, "Citrus": 0.579}
rng = np.random.default_rng(42)


def oracle_auc(mu, var_p, n_mc=400_000):
    k = mu * (1 - mu) / var_p - 1.0
    p = np.sort(rng.beta(mu * k, (1 - mu) * k, n_mc))
    pref = np.concatenate([[0.0], np.cumsum(1.0 - p)[:-1]])
    return float(np.sum(p * pref)) / n_mc**2 / (mu * (1 - mu))


print(f"{'':8s} | {'--------- ROC-AUC ---------':^30s} | {'-------- ACCURACY --------':^28s}")
print(f"{'':8s} | {'base':>6s} {'ceiling':>8s} {'room':>7s} {'ours':>6s} | "
      f"{'base':>6s} {'ceiling':>8s} {'room':>7s}")
print("-" * 78)
for t in TARGETS:
    y = df[t].values
    g = df.groupby("Brew")[t]
    r, n = g.mean().values, g.size().values
    mu = float(y.mean())
    var_true = max(r.var(ddof=1) - np.mean(r * (1 - r) / (n - 1)), 1e-12)
    k = mu * (1 - mu) / var_true - 1.0
    p = rng.beta(mu * k, (1 - mu) * k, 400_000)

    auc_ceil = oracle_auc(mu, var_true)
    acc_base = max(mu, 1 - mu)
    acc_ceil = float(np.mean(np.maximum(p, 1 - p)))   # oracle, optimal threshold

    print(f"{t:8s} | {0.5:6.3f} {auc_ceil:8.3f} {auc_ceil-0.5:7.3f} {BEST[t]:6.3f} | "
          f"{acc_base:6.3f} {acc_ceil:8.3f} {acc_ceil-acc_base:7.3f}")

print("\nThe 'room' column is what matters: it is the scale you measure against.")
print("For Sour, ROC-AUC gives you 0.135 of room. Accuracy gives you almost none,")
print("so a model cannot be scored as a fraction of it.")
