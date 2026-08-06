"""The five logistic-regression equations, one per descriptor, side by side."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/cotter_dataset.csv")
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
SHORT = {"Brew Temperature": "brew temp", "Pour Temp": "pour temp",
         "90Sec Temp": "90s temp", "pH": "pH", "TA": "titr. acidity",
         "TDS__1": "TDS", "Percent Extraction": "extraction",
         "Dose": "dose", "Grind": "grind", "Brew Mass": "brew mass"}
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]

X = df[FEATURES].values
rows, inters = {}, {}
for t in TARGETS:
    m = Pipeline([("sc", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=5000, C=0.3,
                                             class_weight="balanced",
                                             random_state=42))]).fit(X, df[t].values)
    rows[t] = m.named_steps["clf"].coef_[0]
    inters[t] = float(m.named_steps["clf"].intercept_[0])

w = pd.DataFrame(rows, index=[SHORT[f] for f in FEATURES])
print("Weights per descriptor (standardised features)\n")
print(w.round(3).to_string())
print("\nintercept:", {k: round(v, 3) for k, v in inters.items()})

print("\n\nBiggest driver of each descriptor:")
for t in TARGETS:
    i = int(np.argmax(np.abs(w[t].values)))
    print(f"  {t:8s} {w.index[i]:14s} {w[t].values[i]:+.3f}")

print("\nTemperature family, all five (this is the research question):")
for t in TARGETS:
    vals = [w.loc[SHORT[f], t] for f in
            ["Brew Temperature", "Pour Temp", "90Sec Temp"]]
    print(f"  {t:8s} brew {vals[0]:+.3f}   pour {vals[1]:+.3f}   90s {vals[2]:+.3f}")
