"""The weights the logistic regression actually learned, for explaining the model."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/cotter_dataset.csv")
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
NICE = {"TDS__1": "TDS (strength)", "Percent Extraction": "Percent extraction",
        "TA": "Titratable acidity", "Brew Temperature": "Brew temperature",
        "Pour Temp": "Pour temperature", "90Sec Temp": "90-second temperature",
        "Brew Mass": "Brew mass", "Dose": "Dose", "Grind": "Grind", "pH": "pH"}

X, y = df[FEATURES].values, df["Sour"].values
m = Pipeline([("sc", StandardScaler()),
              ("clf", LogisticRegression(max_iter=5000, C=0.3,
                                         class_weight="balanced",
                                         random_state=42))]).fit(X, y)
w = m.named_steps["clf"].coef_[0]

print("What the model learned for SOUR (standardised weights)\n")
order = np.argsort(-np.abs(w))
for i in order:
    bar = "#" * int(abs(w[i]) * 40)
    sign = "more sour" if w[i] > 0 else "less sour"
    print(f"  {NICE[FEATURES[i]]:22s} {w[i]:+6.3f}  {bar:<22s} {sign}")

print("\n\nWhat people actually said, grouped by strength:\n")
b = df.groupby("Batch" if "Batch" in df else "Brew")
tmp = df.copy()
tmp["Batch"] = tmp["Brew"] + "_S" + tmp["Session Number"].astype(str)
g = tmp.groupby("Batch").agg(TDS=("TDS__1", "first"), sour=("Sour", "mean"))
bins = pd.cut(g.TDS, [0.9, 1.1, 1.3, 1.5, 2.4])
for rng_, sub in g.groupby(bins, observed=True):
    print(f"  TDS {rng_}  ->  {100*sub.sour.mean():5.1f}% said sour   "
          f"({len(sub)} batches)")
