"""What the Beta step actually produces: the fitted parameters and the shape."""
import numpy as np
import pandas as pd

df = pd.read_csv("data/cotter_dataset.csv")
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
rng = np.random.default_rng(42)

print(f"{'':8s} {'mu':>6s} {'SD_true':>8s} | {'alpha':>7s} {'beta':>7s} | "
      f"{'Beta 5th':>9s} {'median':>7s} {'95th':>7s} | {'observed range':>16s}")
print("-" * 92)
for t in TARGETS:
    y = df[t].values
    g = df.groupby("Brew")[t]
    r, n = g.mean().values, g.size().values
    mu = float(y.mean())
    var_true = max(r.var(ddof=1) - np.mean(r * (1 - r) / (n - 1)), 0.0)
    if var_true <= 1e-9:
        print(f"{t:8s} {mu:6.3f} {0:8.4f} |   degenerate, no spread left")
        continue
    k = mu * (1 - mu) / var_true - 1
    a, b = mu * k, (1 - mu) * k
    draws = rng.beta(a, b, 400_000)
    print(f"{t:8s} {mu:6.3f} {np.sqrt(var_true):8.4f} | {a:7.2f} {b:7.2f} | "
          f"{np.percentile(draws,5):9.3f} {np.percentile(draws,50):7.3f} "
          f"{np.percentile(draws,95):7.3f} | {r.min():6.3f} to {r.max():6.3f}")

print("\nSanity check on the fitted Beta for Sour:")
y = df["Sour"].values
g = df.groupby("Brew")["Sour"]
r, n = g.mean().values, g.size().values
mu = float(y.mean())
var_true = r.var(ddof=1) - np.mean(r * (1 - r) / (n - 1))
k = mu * (1 - mu) / var_true - 1
a, b = mu * k, (1 - mu) * k
print(f"  fitted Beta({a:.3f}, {b:.3f})")
print(f"  its mean     = a/(a+b)        = {a/(a+b):.4f}   (target {mu:.4f})")
print(f"  its variance = ab/((a+b)^2(a+b+1)) = {a*b/((a+b)**2*(a+b+1)):.6f} "
      f"  (target {var_true:.6f})")
print(f"\n  observed SD of the 27 rates : {r.std(ddof=1):.4f}")
print(f"  Beta's SD (noise removed)   : {np.sqrt(var_true):.4f}  <- narrower on purpose")
