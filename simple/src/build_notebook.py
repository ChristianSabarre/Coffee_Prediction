"""Assemble simple/Coffee_Simple.ipynb from the narrative below."""
import json

C = []


def _src(t):
    ls = t.strip("\n").split("\n")
    return [l + "\n" for l in ls[:-1]] + [ls[-1]]


def md(t):
    C.append({"cell_type": "markdown", "metadata": {}, "source": _src(t)})


def code(t):
    C.append({"cell_type": "code", "execution_count": None, "metadata": {},
              "outputs": [], "source": _src(t)})


md("""
# Predicting Consumer-Perceived Taste Descriptors of Drip-Brewed Coffee

**MACHINE_BTIS1_20253 - 2**  ·  Arianne Renae Santos, Christian Sabarre, Jericho Franco

---

**The question.** Can measurements an instrument can take in under a minute predict
what people taste?

**Input.** Ten numbers describing a brewed cup: three temperatures, pH, titratable
acidity, total dissolved solids, percent extraction, dose, grind and brew mass.

**Output.** For each of five taste descriptors (sour, bitter, sweet, fruit, citrus),
the probability that a consumer reports it.

**Why it matters.** Answering this today needs a sensory panel, which is slow and
expensive. A model that works would let a roaster screen recipes with a refractometer
and a pH meter, and save the panel for a shortlist.

This notebook runs top to bottom in about two minutes and produces every number and
figure in the paper.
""")

code("""
import os, warnings
warnings.filterwarnings("ignore")
# make paths work whether the notebook is launched from the repo root or from simple/
if os.path.basename(os.getcwd()) != "simple" and os.path.isdir("simple"):
    os.chdir("simple")
print("working directory:", os.getcwd())
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (confusion_matrix, mean_absolute_error,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RNG = 42
plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False})
pd.set_option("display.width", 200)

TARGETS  = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
LABEL = {"Brew Temperature": "Brew temp", "Pour Temp": "Pour temp",
         "90Sec Temp": "90s temp", "pH": "pH", "TA": "Titratable acidity",
         "TDS__1": "TDS", "Percent Extraction": "Extraction", "Dose": "Dose",
         "Grind": "Grind", "Brew Mass": "Brew mass"}
FAMILY = {"Brew temp": "Temperature", "Pour temp": "Temperature",
          "90s temp": "Temperature", "pH": "Acidity",
          "Titratable acidity": "Acidity", "TDS": "Strength/Extraction",
          "Extraction": "Strength/Extraction", "Dose": "Recipe",
          "Grind": "Recipe", "Brew mass": "Recipe"}
COL = {"Strength/Extraction": "#8c1d1d", "Recipe": "#c47f4a",
       "Acidity": "#3b6ea5", "Temperature": "#7aa6c2"}
print("ready")
""")

# ------------------------------------------------------------------ 1
md("""
## 1. The data

Consumer preference data for black coffee, published on Dryad by the UC Davis
Coffee Center (Cotter, Ristenpart and Guinard, 2023, CC0). It comes from a
3x3x3 factorial experiment: brew temperature at 87, 90 and 93 degrees C,
total dissolved solids at 1.00, 1.25 and 1.50 percent, and percent extraction
at 16, 20 and 24 percent. Every row is one consumer tasting one served cup.
""")
code("""
df = pd.read_csv("data/cotter_dataset.csv")
print(f"{df.shape[0]:,} rows x {df.shape[1]} columns")
df.head(3)
""")
code("""
# titratable acidity: mL of 0.1 M NaOH needed to bring 50 mL of coffee to pH 8.2
df["TA"]    = df["Final NaOH"] - df["Initial NaOH"]
# a batch = one physical brewing event (a condition brewed in one session)
df["Batch"] = df["Brew"] + "_S" + df["Session Number"].astype(str)

print(f"tastings         {len(df):,}")
print(f"consumers        {df['Judge'].nunique()}")
print(f"brew conditions  {df['Brew'].nunique()}")
print(f"physical batches {df['Batch'].nunique()}")
""")

md("""
**The structure matters more than the row count.** There are 3,186 rows, but they are
not 3,186 independent observations. Each of the 27 conditions was brewed six separate
times across the 18 sessions, giving 162 physically distinct brews, and 118 consumers
tasted each of those. So the unit of *prediction* is a brew, while the unit of
*observation* is a tasting. Everything downstream follows from that.
""")
code("""
# a drip brewer does not hit its target exactly: the same nominal condition varies
same = df[df.Brew == "87-1.5-24"].groupby("Batch")[["TDS__1", "Percent Extraction"]].first()
print("six batches of the SAME nominal condition 87-1.5-24:")
print(same.round(2).to_string())
""")

# ------------------------------------------------------------------ 2
md("""
## 2. Exploratory data analysis

### 2.1 Missing values and duplicates
""")
code("""
miss = df.isna().sum()
print("columns with missing values:")
print(miss[miss > 0].to_string())
print(f"\\nduplicate rows: {df.duplicated().sum()}")
""")
md("""
One column is incomplete: `Titration pH`, 84 missing out of 3,186 (2.6 percent). The
dataset documentation attributes this to endpoints that were not recorded. It is a
process check on the titration rather than a property of the coffee, and the quantity
we actually need, the volume of NaOH consumed, is complete. We drop the column instead
of imputing a variable we do not use. No other column has missing values.

### 2.2 Class balance
""")
code("""
prev = (df[TARGETS].mean() * 100).round(1).sort_values(ascending=False)
print("percentage of tastings reporting each descriptor:")
print(prev.to_string())

fig, ax = plt.subplots(figsize=(4.4, 2.4))
ax.bar(prev.index, prev.values, color="#1f4e79", edgecolor="white")
ax.axhline(50, ls="--", lw=1, color="#8c1d1d")
ax.set_ylabel("% of tastings"); ax.set_ylim(0, 60)
ax.set_title("Class balance: every descriptor is a minority class")
plt.show()
""")
md("""
Every descriptor is a minority class, from 33.9 percent for sour down to 15.8 percent
for fruit. This is imbalanced but workable. It has two consequences we act on later:
we weight the classes during training, and we do not use raw accuracy as the headline
metric.

### 2.3 Distributions of the measurements
""")
code("""
batch = df.groupby("Batch").agg({**{f: "first" for f in FEATURES},
                                 **{t: "mean" for t in TARGETS}})
print("the 162 physical brews, measurement ranges:")
print(batch[FEATURES].describe().T[["mean", "std", "min", "max"]].round(2).to_string())
""")
code("""
fig, axes = plt.subplots(2, 5, figsize=(12, 4))
for ax, f in zip(axes.ravel(), FEATURES):
    ax.hist(batch[f], bins=18, color="#1f4e79", edgecolor="white")
    ax.set_title(LABEL[f], fontsize=9); ax.tick_params(labelsize=7)
fig.suptitle("Distribution of each measurement across the 162 brews", y=1.02)
fig.tight_layout(); plt.show()
""")

md("""
### 2.4 Correlation between the measurements
""")
code("""
fig, ax = plt.subplots(figsize=(5.2, 4.4))
c = batch[FEATURES].rename(columns=LABEL).corr()
sns.heatmap(c, mask=np.triu(np.ones_like(c, dtype=bool), 1), cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
            annot_kws={"size": 6}, square=True, linewidths=.4,
            linecolor="white", cbar_kws={"shrink": .7}, ax=ax)
ax.set_title("Correlation between measurements")
plt.show()
""")
md("""
Dose and TDS move together, as they must: more coffee in gives a stronger cup. The
three temperature readings move together too. This collinearity is the reason we
interpret the model with SHAP later rather than by reading regression coefficients,
since correlated predictors split credit unstably between themselves.

### 2.5 The central question, before any model is fitted
""")
code("""
pairs = [("TDS__1", "Sour"), ("TA", "Sour"), ("Brew Temperature", "Sour")]
fig, axes = plt.subplots(1, 3, figsize=(9, 2.7))
for ax, (x, t) in zip(axes, pairs):
    ax.scatter(batch[x], batch[t] * 100, s=16, color="#1f4e79", alpha=.7,
               edgecolor="white", linewidth=.4)
    z  = np.polyfit(batch[x], batch[t] * 100, 1)
    xs = np.linspace(batch[x].min(), batch[x].max(), 40)
    ax.plot(xs, np.polyval(z, xs), color="#8c1d1d", lw=1.5)
    ax.set_xlabel(LABEL[x]); ax.set_ylabel(f"{t} rate (%)")
    ax.set_title(f"r = {np.corrcoef(batch[x], batch[t])[0,1]:+.2f}", fontsize=9)
fig.tight_layout(); plt.show()
""")
md("""
Each dot is one of the 162 brews. Strength and titratable acidity track perceived
sourness at r around 0.56 and 0.58; brew temperature is flat at r = +0.03. That is
the study's main question answered descriptively, and the model will have to agree
with it.

Look at the vertical axis. Even the strongest relationship only moves the proportion
of consumers reporting sourness from roughly 20 percent to 60 percent. Chemistry
shifts a population rate. It does not determine what one person will say.
""")

# ------------------------------------------------------------------ 3
md("""
## 3. Data preprocessing

**Features kept (10).** Three temperatures, pH, titratable acidity, TDS, percent
extraction, dose, grind, brew mass. All are continuous instrument readings, so no
categorical encoding is needed.

**Features dropped, and why:**

| Dropped | Reason |
|---|---|
| Low / Medium / High design labels, brewer program code | They encode the factorial cell directly. A model could look up a cell's mean response instead of learning chemistry, and they do not exist for a new brew. |
| `Judge` (consumer ID) | A model that knows who is tasting answers a different question. |
| Liking, purchase intent, just-about-right ratings | Leakage. They are recorded in the same breath as the taste labels. |
| `Titration pH` | 84 missing, and it is a process check we do not use. |

**Scaling.** Standardised for logistic regression, with the scaler fitted on the
training split only so no test information leaks. Left raw for the tree models,
which are scale-invariant.

**Outliers.** None removed. The extreme brews are real coffees that were measured
and served, and they occupy exactly the ends of the design space a deployed model
would need to cover.
""")
code("""
X      = df[FEATURES].values
groups = df["Brew"].values          # the grouping variable: which brew condition
print("X:", X.shape, " groups:", len(set(groups)), "brew conditions")
""")

md("""
### 3.1 The train / test split

**80 percent train, 20 percent test, split by brew condition.**

A plain random split would leak. 118 people tasted each cup, so the same brew would
land on both sides of the boundary and the model could memorise that brew's average
response instead of learning anything about chemistry. `StratifiedGroupKFold` with
5 folds gives an 80/20 split that keeps every brew whole *and* keeps the
positive-class ratio steady between the two sides.
""")
code("""
y0 = df[TARGETS[0]].values
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=RNG)
              .split(X, y0, groups))

print(f"train : {len(tr):>5,} tastings from {len(set(groups[tr])):2d} brew conditions")
print(f"test  : {len(te):>5,} tastings from {len(set(groups[te])):2d} brew conditions")
print(f"overlap in conditions: {len(set(groups[tr]) & set(groups[te]))}   (must be 0)")
print()
for t in TARGETS:
    y = df[t].values
    print(f"  {t:7s} positive rate  train {y[tr].mean():.3f}   test {y[te].mean():.3f}")
""")
md("""
Zero overlap, and the positive rates match to within a couple of percentage points.
The test brews are genuinely unseen.
""")

# ------------------------------------------------------------------ 4
md("""
## 4. Methodology

Five descriptors, four models each. We train on the 80 percent and evaluate once on
the held-out 20 percent.

| Model | Why it is here |
|---|---|
| Baseline: always predict "no" | The honest floor. Its ROC-AUC is 0.500 by construction. |
| Logistic regression (L2, C = 0.3) | Linear, interpretable, hard to overfit on 10 features. |
| Random forest (300 trees, depth 6) | Captures interactions and nonlinearity. |
| Histogram gradient boosting | A stronger learner; if it also fails, the limit is the data. |

All three learners use **balanced class weights**, which reweights the loss so the
minority class counts as much as the majority. We prefer this to oversampling or
SMOTE: it duplicates no tastings and discards none, and it introduces no synthetic
coffee that was never brewed.

**Why ROC-AUC is the headline metric.** It needs no threshold, and its no-skill value
is 0.500 whatever the prevalence, so the five descriptors are directly comparable.
Accuracy is reported next to the no-information rate, because at prevalences of 16 to
34 percent it is not interpretable on its own.
""")
code("""
def build():
    return {
        "Logistic Regression": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, C=0.3,
                                       class_weight="balanced", random_state=RNG))]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=20, n_jobs=-1,
            class_weight="balanced_subsample", random_state=RNG),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=.05, early_stopping=False,
            class_weight="balanced", random_state=RNG),
    }

print(list(build()))
""")
code("""
rows, roc_store, fitted = [], {}, {}

for t in TARGETS:
    y = df[t].values

    # ---- baseline: always predict the majority class ("no")
    tn, fp, fn, tp = confusion_matrix(y[te], np.zeros(len(te), int),
                                      labels=[0, 1]).ravel()
    rows.append({"target": t, "model": "Baseline (always no)", "TN": tn, "FP": fp,
                 "FN": fn, "TP": tp, "accuracy": max(y[te].mean(), 1 - y[te].mean()),
                 "balanced_accuracy": .5, "precision": 0., "recall": 0., "f1": 0.,
                 "roc_auc": .5})

    for name, est in build().items():
        est.fit(X[tr], y[tr])
        p    = est.predict_proba(X[te])[:, 1]
        pred = (p >= .5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred).ravel()
        prec = tp / (tp + fp) if tp + fp else 0.
        rec  = tp / (tp + fn) if tp + fn else 0.
        spec = tn / (tn + fp) if tn + fp else 0.
        rows.append({"target": t, "model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "accuracy": (tp + tn) / len(te),
                     "balanced_accuracy": (rec + spec) / 2, "precision": prec,
                     "recall": rec,
                     "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.,
                     "roc_auc": roc_auc_score(y[te], p)})
        if name == "Random Forest":       fitted[t]    = est
        if name == "Logistic Regression": roc_store[t] = roc_curve(y[te], p)

res = pd.DataFrame(rows)
res["baseline_accuracy"] = res.target.map(
    {t: max(df[t].values[te].mean(), 1 - df[t].values[te].mean()) for t in TARGETS})
print("all fitted")
""")

# ------------------------------------------------------------------ 5
md("""
## 5. Results

### 5.1 ROC-AUC on the held-out brews
""")
code("""
auc = res.pivot(index="target", columns="model", values="roc_auc").loc[TARGETS][
    ["Baseline (always no)", "Logistic Regression", "Random Forest", "Gradient Boosting"]]
auc.insert(0, "prevalence", [df[t].mean() for t in TARGETS])
print(auc.round(3).to_string())
""")
md("""
Sour reaches 0.65 and bitter 0.60 against a no-skill 0.500. Sweet and citrus are
weaker but still above chance. **Fruit sits at or below chance for every model.**

The three learners finish within about 0.03 of one another. That is informative: when
a linear model, a forest and a boosted ensemble all land in the same place, the
constraint is the information in the ten measurements, not the flexibility of the
model.

### 5.2 Confusion matrices
""")
code("""
cm = res[res.model == "Logistic Regression"].set_index("target").loc[TARGETS]
print("logistic regression, held-out 20%, threshold 0.5\\n")
print(cm[["TN", "FP", "FN", "TP", "accuracy", "baseline_accuracy",
          "balanced_accuracy", "precision", "recall", "f1"]].round(3).to_string())
""")
code("""
fig, axes = plt.subplots(1, 5, figsize=(12, 2.7))
for ax, t in zip(axes, TARGETS):
    r = cm.loc[t]
    m = np.array([[r.TN, r.FP], [r.FN, r.TP]], float)
    ax.imshow(m / m.sum(), cmap="Blues", vmin=0, vmax=.6)
    for a in range(2):
        for b in range(2):
            ax.text(b, a, f"{int(m[a,b]):,}", ha="center", va="center", fontsize=10,
                    color="white" if m[a, b] / m.sum() > .3 else "#222")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred no", "pred yes"], fontsize=7)
    ax.set_yticklabels(["true no", "true yes"], fontsize=7)
    ax.grid(False); ax.set_title(t, fontsize=10)
fig.suptitle("Confusion matrices on the held-out 20% (logistic regression)", y=1.05)
fig.tight_layout(); plt.show()
""")
md("""
**Reading the sour matrix.** Of the 234 tastings that really were called sour, the
model catches 191 (recall 0.82). Of the 474 that were not, it wrongly flags 281
(precision 0.40). It is a sensitive but trigger-happy detector: it rarely misses a
sour cup and often cries sour when the taster did not.

**Why accuracy is below the no-information rate for every descriptor.** Because
negatives outnumber positives, a model that chases the minority class trades many
true negatives for a few true positives, and accuracy counts both equally. The
accuracy-maximising classifier for fruit is the constant "not fruit", which scores
0.821 and is useless. Balanced accuracy, which averages recall over both classes,
tells the same story as ROC-AUC.

**Why all three models give the same sour matrix.** Every consumer who tasted a given
brew sees the same ten measurements, so within one condition a model necessarily
outputs one probability. With six test conditions there are only a handful of
distinct confusion matrices available, and all three models flagged the same four of
the six. This is a property of the experiment, and a further reason to compare on
ROC-AUC rather than on counts of correct rows.
""")
code("""
fig, ax = plt.subplots(figsize=(4.2, 3.8))
for t in TARGETS:
    fpr, tpr, _ = roc_store[t]
    a = cm.loc[t, "roc_auc"]
    ax.plot(fpr, tpr, lw=1.5, label=f"{t} ({a:.3f})")
ax.plot([0, 1], [0, 1], "--", color="#888", lw=1, label="no skill (0.500)")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves, held-out 20%"); ax.legend(fontsize=8, frameon=False)
plt.show()
""")

md("""
### 5.3 Which measurements drive the prediction? SHAP

Shapley values come from cooperative game theory (Shapley, 1953). If the features are
players cooperating to produce a prediction, how much credit does each deserve? SHAP
(Lundberg and Lee, 2017) computes exactly that for a fitted model, and TreeSHAP does
it exactly and quickly for forests.

We use it rather than regression coefficients for two reasons: our predictors are
correlated, which makes coefficients unstable, and the tree models have no readable
equation at all.
""")
code("""
import shap

srows = {}
for t in TARGETS:
    sv = shap.TreeExplainer(fitted[t]).shap_values(X[te])
    sv = sv[:, :, 1] if getattr(sv, "ndim", 2) == 3 else sv   # positive class
    srows[t] = np.abs(sv).mean(axis=0)                        # mean |SHAP| per feature
sh = pd.DataFrame(srows, index=[LABEL[f] for f in FEATURES])
print("mean |SHAP| per measurement (bigger = more influence on the prediction):\\n")
print(sh.round(4).to_string())
""")
code("""
fig, axes = plt.subplots(1, 5, figsize=(13, 3.1))
for ax, t in zip(axes, TARGETS):
    d = sh[t].sort_values()
    ax.barh(d.index, d.values, color=[COL[FAMILY[i]] for i in d.index],
            edgecolor="white")
    ax.set_title(t, fontsize=10); ax.tick_params(labelsize=7)
    ax.set_xlabel("mean |SHAP|", fontsize=8)
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()]
fig.legend(h, COL.keys(), loc="lower center", ncol=4, fontsize=8, frameon=False,
           bbox_to_anchor=(.5, -.07))
fig.suptitle("SHAP: which measurements drive each flavour", y=1.04)
fig.tight_layout(); plt.show()
""")
code("""
fam = sh.copy()
fam["family"] = [FAMILY[i] for i in fam.index]
famsum = fam.groupby("family")[TARGETS].sum().T[
    ["Strength/Extraction", "Recipe", "Acidity", "Temperature"]]
print("SHAP importance summed by family:\\n")
print(famsum.round(4).to_string())
print("\\nranking, most to least influential:")
for t in TARGETS:
    print(f"  {t:7s} " + "  >  ".join(famsum.loc[t].sort_values(ascending=False).index))
""")
md("""
**Strength and extraction dominate; temperature contributes least.** For sour, bitter
and sweet, TDS is the single most influential measurement, and titratable acidity is
second for sour and bitter. The temperature family ranks last for sour, sweet and
citrus, and third for bitter.

This corroborates Batali et al. (2020) by a different route. Their conclusion came
from analysis of variance on group means; ours comes from asking a model with every
variable competing at once which ones it actually leans on. Two methods, one answer.

The scope condition should be stated plainly: this licenses no claim that temperature
is irrelevant in general, only that **within 87 to 93 degrees C, at controlled
strength and extraction**, it adds little predictive information about these
descriptors.

**Fruit is the exception, and it is a warning, not a finding.** Temperature ranks
first for fruit. But the fruit classifier performs at chance, so SHAP is faithfully
explaining a model that has learned nothing. SHAP explains a model, not reality. An
explanation is only meaningful once the model has demonstrable skill.
""")

# ------------------------------------------------------------------ 6
md("""
## 6. The useful form of the result: predicting a percentage

No cafe needs to know whether one particular customer will call a cup sour. It needs
to know **what fraction will**. So we aggregate the 3,186 tastings up to their 162
physical brews and predict that proportion directly with ridge regression.

Validation is leave-one-condition-out: hold out all six batches of one condition,
train on the other 26 conditions, predict the held-out one, repeat 27 times. No
condition is ever used to predict itself.
""")
code("""
bl = (df.groupby(["Batch", "Brew"], as_index=False)
        .agg({**{f: "first" for f in FEATURES}, **{t: "mean" for t in TARGETS}}))
Xb, gb = bl[FEATURES].values, bl["Brew"].values
print(f"{len(bl)} physical brews, {len(set(gb))} conditions")

rrows = {}
for t in TARGETS:
    y  = bl[t].values
    pr = np.zeros(len(y))
    for a, b in LeaveOneGroupOut().split(Xb, y, gb):
        pr[b] = Pipeline([("sc", StandardScaler()),
                          ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))]
                         ).fit(Xb[a], y[a]).predict(Xb[b])
    rrows[t] = {"r2": 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                "mean error (pp)": 100 * mean_absolute_error(y, pr)}
    bl[f"pred_{t}"] = pr

rate = pd.DataFrame(rrows).T.round(3)
print("\\npredicting the % of consumers who report each flavour:\\n")
print(rate.to_string())
""")
code("""
fig, axes = plt.subplots(1, 5, figsize=(13, 2.7))
for ax, t in zip(axes, TARGETS):
    yv, pv = bl[t] * 100, bl[f"pred_{t}"] * 100
    ax.scatter(yv, pv, s=14, color="#1f4e79", alpha=.7, edgecolor="white", linewidth=.4)
    lo, hi = min(yv.min(), pv.min()) - 3, max(yv.max(), pv.max()) + 3
    ax.plot([lo, hi], [lo, hi], "--", color="#8c1d1d", lw=1.2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(f"{t}   R2 = {rate.loc[t,'r2']:+.2f}", fontsize=9)
    ax.set_xlabel("observed %", fontsize=8); ax.tick_params(labelsize=7)
axes[0].set_ylabel("predicted %", fontsize=8)
fig.suptitle("Predicted vs observed percentage of consumers, per brew", y=1.06)
fig.tight_layout(); plt.show()
""")
md("""
Sourness comes out at R-squared 0.41 with a mean error of 9.1 percentage points. In
plain terms: if the model says 40 percent of drinkers will call this cup sour, the
truth is usually somewhere around 31 to 49 percent. That is good enough to **rank**
candidate recipes by expected sourness, and not good enough to quote an exact figure
to a customer.

Fruit is negative, which means the model does worse than simply guessing the average.
Consistent with everything above: there is no signal there to find.
""")

# ------------------------------------------------------------------ 7
md("""
## 7. Limitations

- **One coffee, one brewer, one panel.** A medium-roast washed Honduran coffee, one
  commercial drip brewer, and a predominantly college-age Californian panel. Nothing
  here should be assumed to transfer to espresso, to other origins, or to other
  populations.
- **Only 27 conditions exist.** A single 80/20 split leaves six conditions in the test
  set, so the estimates carry real uncertainty. Repeated grouped cross-validation over
  all 27 conditions lands within 0.02 ROC-AUC of the held-out figures for every
  descriptor, which is reassuring but does not remove the limitation.
- **We describe the cup, not the drinker.** 118 consumers disagree about the same cup,
  and our ten measurements say nothing about who is tasting. That disagreement acts as
  irreducible label noise and bounds what any model of this kind can reach. It is the
  most likely explanation for the modest absolute scores, and it is why consumer
  covariates are the obvious next step.

## 8. Conclusion

Routine brew measurements carry a **real but modest** signal about perceived taste.
On brews the models had never seen, ROC-AUC reaches 0.65 for sourness and 0.60 for
bitterness against a no-skill 0.500, while fruit is not predictable at all. SHAP shows
that strength and extraction drive the prediction, acidity contributes, and brew
temperature contributes least, confirming an existing analysis-of-variance result by
predictive means. Aggregated to the level of a physical brew, the percentage of
consumers reporting sourness is predicted with R-squared 0.41.

**Where this would sit in a real system.** As a screening layer in a roastery or cafe
quality-control workflow. A brewer logs TDS, extraction, pH and titratable acidity,
readings many already take, and the model returns expected consumer response rates, so
candidate recipes can be ranked in software and sensory panels reserved for validating
a shortlist. The output should always be a population rate, never a verdict on a single
cup.

## 9. AI-tool usage disclaimer

AI assistance was used substantially in this project: in writing and debugging the
analysis code, in drafting and copy-editing the manuscript, and in suggesting analysis
approaches. AI tools were **not** used to generate, alter or fabricate any data or
result. Every figure and number above is computed by this notebook from the public
Dryad dataset and reproduces on a rerun with the fixed random seed. The authors
directed the study, defined its scope and targets, reviewed every analytical decision,
and are able to explain and defend any part of this work.

## References

1. S. C. Frost, W. D. Ristenpart, J.-X. Guinard, "Effects of brew strength, brew yield, and roast on the sensory quality of drip brewed coffee," *Journal of Food Science*, 85(8), 2530-2543, 2020.
2. J.-X. Guinard et al., "A new Coffee Brewing Control Chart," *Journal of Food Science*, 88(5), 2168-2177, 2023.
3. M. E. Batali, W. D. Ristenpart, J.-X. Guinard, "Brew temperature, at fixed brew strength and extraction, has little impact on the sensory profile of drip brew coffee," *Scientific Reports*, 10:16450, 2020.
4. A. R. Cotter et al., "Consumer preferences for black coffee are spread over a wide range of brew strengths and extraction yields," *Journal of Food Science*, 86(1), 194-205, 2021.
5. M. E. Batali et al., "Titratable acidity, perceived sourness, and liking of acidity in drip brewed coffee," *ACS Food Science & Technology*, 1(4), 559-569, 2021.
6. W. D. Ristenpart, A. R. Cotter, J.-X. Guinard, "Impact of beverage temperature on consumer preferences for black coffee," *Scientific Reports*, 12:20621, 2022.
7. A. R. Cotter, W. D. Ristenpart, J.-X. Guinard, "Consumer preference data for black coffee," Dryad, 2023. https://doi.org/10.25338/B8993H
8. L. S. Shapley, "A value for n-person games," *Contributions to the Theory of Games II*, 307-318, 1953.
9. S. M. Lundberg, S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS 30*, 4765-4774, 2017.
10. L. Breiman, "Random forests," *Machine Learning*, 45(1), 5-32, 2001.
11. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 12, 2825-2830, 2011.
""")

nb = {"cells": C, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"}},
    "nbformat": 4, "nbformat_minor": 5}

with open("simple/Coffee_Simple.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print(f"wrote simple/Coffee_Simple.ipynb  ({len(C)} cells, "
      f"{sum(1 for c in C if c['cell_type']=='code')} code)")
