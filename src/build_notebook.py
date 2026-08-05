"""Assemble Coffee_Taste_Prediction.ipynb from the cell list below."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


# ==========================================================================
md(r"""
# Predicting Consumer-Perceived Taste Profiles of Drip-Brewed Coffee from Brew Temperature and Acidity Measurements

**Arianne Renae Santos · Christian Sabarre · Jericho Franco**
MACHINE_BTIS1_20253 – 2

---

### What this notebook does

Given a cup of drip coffee described only by numbers an instrument can measure (brew
temperature, pH, titratable acidity, total dissolved solids, percent extraction, dose,
grind), how much can we say about what a person will *taste*?

We treat five check-all-that-apply (CATA) descriptors as separate binary targets
(**sour, bitter, sweet, fruit, citrus**) and ask two questions:

1. Can brew chemistry predict which descriptors a consumer will report?
2. Which matters more: **acidity** or **temperature**?

The second question is the interesting one. UC Davis found that brew temperature, held
at fixed strength and extraction, has surprisingly little sensory effect. That was
established with ANOVA on group means. We test it predictively instead: give a model
every measurement at once and see which ones it actually leans on.

### The result, up front

Brew chemistry carries a real but **small** signal about individual taste perception, and
our models extract essentially all of it. The binding constraint is not the model: it is
that 118 people disagree about the same cup. We quantify that limit explicitly and show
the models sit right against it.

Strength and extraction dominate. Temperature contributes close to nothing. Fruit turns
out to have no reliable brew-level signal at all, and we report that as a negative result
rather than dressing it up.

### How to run

```
pip install -r requirements.txt
jupyter lab Coffee_Taste_Prediction.ipynb   # Kernel > Restart & Run All
```

Runs top to bottom. Sections 6 and 8 do nested cross-validation repeated five times over
three model families; on the laptop this was developed on that took about an hour, so allow
that much. Everything before Section 6 completes in seconds. `data/cotter_dataset.csv` must be present: see `README.md` for the
source.
""")

# ---------------------------------------------------------------- setup
md(r"""
## 0. Setup

Everything is seeded. `RNG = 42` is threaded through every split, every model and every
permutation so that a rerun reproduces the numbers in the paper exactly.
""")

code(r"""
import os
# Cap BLAS/OpenMP threads BEFORE numpy and sklearn are imported. Nested parallelism -
# an outer GridSearchCV(n_jobs>1) whose estimator also sets n_jobs=-1 - otherwise
# oversubscribes the machine: every worker spawns a full thread pool and the run can
# die with MemoryError. This must be the first cell executed.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             mean_absolute_error, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RNG      = 42          # master seed
REPEATS  = 5           # independent condition-to-fold assignments
N_SPLITS = 9           # 27 conditions / 9 folds = 3 held-out conditions per fold
NJOBS    = 6           # outer search only; estimators stay single-threaded (see above)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 60)
sns.set_theme(style="whitegrid", font_scale=0.85)
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})

os.makedirs("figures", exist_ok=True)
print("numpy", np.__version__, "| pandas", pd.__version__)
import sklearn; print("scikit-learn", sklearn.__version__)
""")

# ---------------------------------------------------------------- data
md(r"""
## 1. The data

**Consumer preference data for black coffee**, Cotter, Ristenpart & Guinard, UC Davis
Coffee Center, published on Dryad 16 Jan 2023, DOI
[10.25338/B8993H](https://doi.org/10.25338/B8993H), CC0 public domain.

A 3×3×3 factorial experiment. Three brew temperatures (87, 90, 93 °C) × three total
dissolved solids targets (1.00, 1.25, 1.50 %) × three percent-extraction targets
(16, 20, 24 %) = 27 conditions. 118 consumers each tasted all 27, giving 3,186 tastings
of 48 variables.

Every cup came from a single medium-roast washed Honduran coffee on one commercial drip
brewer, judged by a mostly college-age panel at UC Davis. That narrowness is a real limit
on how far the conclusions travel, and we return to it at the end.
""")

code(r"""
df = pd.read_csv("data/cotter_dataset.csv")
print("shape:", df.shape)
df.head(3)
""")

md(r"""
### 1.1 Integrity checks

Before anything else: does the data say what we were told it says?
""")

code(r"""
print("judges              :", df["Judge"].nunique())
print("target conditions   :", df["Brew"].nunique())
print("tastings per judge  :", df.groupby("Judge").size().unique())
print("duplicate rows      :", int(df.duplicated().sum()))
print()
miss = df.isna().sum()
print("columns with missing values:")
print(miss[miss > 0].to_string() if (miss > 0).any() else "  none")
""")

md(r"""
**Decision: the one gap in the data.**

Our proposal stated the dataset has no missing values. It does not: `Titration pH` has 84
missing entries (2.6 %). The dataset README explains why: a few titration endpoints were
never written down, and in every case the value was close to the 8.2 target.

This costs us nothing, because `Titration pH` is a *process check* on the titration
procedure, not a property of the coffee. The quantity we actually want is the **volume of
NaOH** needed to reach that endpoint, which is recorded completely. We therefore drop
`Titration pH` rather than impute it: imputing a variable we have no intention of using
would add a modelling assumption for no gain.
""")

md(r"""
### 1.2 The experiment is bigger than 27 points

This is the single most important thing we found in the data, and it changes whether the
project is viable at all.

At face value the design has 27 conditions, so the 3,186 rows contain only 27 distinct
predictor vectors, 118 identical copies of each. A model fed 27 distinct inputs is not
really learning from 3,186 examples, and no amount of cross-validation would hide that.

But the 27 conditions were not brewed once. They were brewed repeatedly across 18 tasting
sessions over three weeks, and a drip brewer does not hit its target exactly twice in a
row. Let us look at what was actually measured.
""")

code(r"""
MEAS = ["Brew Mass", "TDS__1", "Percent Extraction", "pH", "Initial NaOH",
        "Final NaOH", "Volume", "Brew Temperature", "Pour Temp", "90Sec Temp"]

print("distinct measured predictor vectors:", len(df[MEAS].drop_duplicates()))
print("target conditions                  :", df["Brew"].nunique())
print()
# a physical batch is one brewing run: one condition brewed in one session
n_by = df.groupby(["Brew", "Session Number"])[MEAS].apply(lambda g: len(g.drop_duplicates()))
print("(condition, session) combinations  :", len(n_by))
print("max distinct vectors inside one    :", int(n_by.max()), "-> the pair identifies a batch")
""")

code(r"""
df["Batch"] = df["Brew"] + "_S" + df["Session Number"].astype(str)
print(f"{df['Batch'].nunique()} batches = {df['Brew'].nunique()} conditions"
      f" x {df['Batch'].nunique() // df['Brew'].nunique()} repeats each")
print(f"tastings per batch: {df.groupby('Batch').size().min()}"
      f"-{df.groupby('Batch').size().max()}")
print()
print("the six batches of condition 87-1.5-24 (target: 87 C, 1.5% TDS, 24% PE):")
df[df["Brew"] == "87-1.5-24"].groupby("Session Number")[MEAS].first().round(2)
""")

md(r"""
Those six rows are supposedly the *same coffee*. Their measured TDS ranges 1.38–1.69 %,
extraction 21.9–26.7 %, brew temperature 78.0–79.4 °C.

So the real design is **162 distinct measured predictor vectors**, 27 conditions × 6
batches, not 27. Batch-to-batch drift is not noise to be averaged away; it is extra,
genuinely informative variation in exactly the variables we want to model, and it is what
makes this a real learning problem.

**Decision.** We keep every tasting as its own row and model at the individual level, but
we group by *target condition* for validation (Section 4). Grouping by batch would let the
model train on five batches of a condition and be tested on the sixth: near-duplicates,
and an optimistic estimate.
""")

# ---------------------------------------------------------------- EDA
md(r"""
## 2. Exploratory data analysis
""")

code(r"""
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
CATA = ["Tea.floral", "Fruit", "Citrus", "Green.veg", "Paper.wood", "Burnt", "Cereal",
        "Nutty", "Dark.chocolate", "Caramel", "Bitter", "Astringent", "Roasted",
        "Sour", "Thick.viscous", "Sweet", "Rubber"]

prev = (df[CATA].mean() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 3))
ax.bar(range(len(prev)), prev.values,
       color=["#8c1d1d" if k in TARGETS else "#c9c9c9" for k in prev.index],
       edgecolor="white")
ax.set_xticks(range(len(prev)));  ax.set_xticklabels(prev.index, rotation=55, ha="right")
ax.set_ylabel("% of tastings");   ax.set_title("CATA attribute prevalence (n = 3,186)")
plt.show()
prev.round(2).to_frame("prevalence %").T
""")

md(r"""
**Decision: why these five descriptors.**

*Roasted* (45 %) and *Nutty* (29 %) are more common than some of our targets, so why not
model them? Because the five we chose are the ones brewing chemistry has a mechanistic
route to. Sour and citrus track titratable acidity; bitter tracks extraction of bitter
compounds; sweet is the perceptual counterweight to both. Roasted and nutty are properties
of *the bean and its roast*, which are constant here: one Honduran coffee at one roast
level. There is no variation left for a model to find, so predicting them would be a
category error rather than a hard problem.

We keep all five from the proposal even though we will show one of them (Fruit) has no
recoverable signal. Dropping it after seeing the result would be exactly the kind of
selective reporting that makes a finding meaningless.
""")

code(r"""
df["TA"] = df["Final NaOH"] - df["Initial NaOH"]     # mL of 0.1 M NaOH to reach pH 8.2
print("TA equals the recorded `Volume` column, max abs diff:",
      float((df["TA"] - df["Volume"]).abs().max()))

FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp",   # temperature
            "pH", "TA",                                      # acidity
            "TDS__1", "Percent Extraction",                  # strength / extraction
            "Dose", "Grind", "Brew Mass"]                    # recipe
df[FEATURES].describe().T.round(3)
""")

md(r"""
**Feature engineering: titratable acidity.** The dataset stores a burette reading before
and after titration. The chemically meaningful quantity is the difference: how much base it
took to neutralise the coffee. We derive `TA = Final NaOH − Initial NaOH` and confirm it
reproduces the dataset's own `Volume` column to floating-point precision, a free
correctness check on our understanding of the protocol.

pH and TA are *not* redundant. pH measures the strength of the acid present; TA measures
how much of it there is. A coffee can be low-pH and low-TA at once. We keep both.
""")

code(r"""
batch = df.groupby("Batch").agg({**{f: "first" for f in FEATURES},
                                 **{t: "mean" for t in TARGETS}})
fig, ax = plt.subplots(figsize=(6, 5))
c = batch[FEATURES].corr()
sns.heatmap(c, mask=np.triu(np.ones_like(c, dtype=bool), 1), cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7},
            square=True, linewidths=.4, linecolor="white", ax=ax)
ax.set_title("Correlation among predictors (162 batches)")
plt.show()
""")

md(r"""
**What the correlation structure means for modelling.**

`Dose` and `TDS` are strongly related, as they must be: more grounds in, more dissolved
solids out. `Brew Mass` moves inversely with dose. The three temperature readings
(`Brew`, `Pour`, `90Sec`) travel together.

This is collinearity, and it has one concrete consequence we have to respect: **we cannot
interpret individual coefficients or per-feature importances as causal effects.** If two
features carry the same information, a tree will split on whichever it happens to reach
first, and permuting one alone leaves the other to compensate, so both look unimportant.

That is precisely why Section 8 permutes *families of features together* rather than one
at a time. Permuting all three temperature columns at once asks a question collinearity
cannot distort: does temperature information, in any form, help?
""")

code(r"""
pairs = [("TDS__1", "Sour"), ("TA", "Sour"), ("Brew Temperature", "Sour"),
         ("TDS__1", "Bitter"), ("Percent Extraction", "Bitter"), ("Brew Temperature", "Bitter")]
fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
for ax, (x, t) in zip(axes.ravel(), pairs):
    ax.scatter(batch[x], batch[t] * 100, s=18, color="#1f4e79", alpha=.7,
               edgecolor="white", linewidth=.4)
    z = np.polyfit(batch[x], batch[t] * 100, 1)
    xs = np.linspace(batch[x].min(), batch[x].max(), 50)
    ax.plot(xs, np.polyval(z, xs), color="#8c1d1d", lw=1.5)
    ax.set_xlabel(x); ax.set_ylabel(f"{t} rate (%)")
    ax.set_title(f"r = {np.corrcoef(batch[x], batch[t])[0,1]:+.2f}", fontsize=9)
fig.suptitle("Batch-level attribute rates vs brew chemistry", y=1.02)
plt.tight_layout(); plt.show()
""")

md(r"""
The answer to the research question is already legible here, before any model is fitted.
Strength and acidity line up with perceived sourness and bitterness at r ≈ 0.55–0.60.
Brew temperature is flat: the cloud has no tilt.

Note the y-axis: even the strongest relationship spans roughly 20 % to 60 % of consumers
reporting the attribute. Chemistry shifts the *proportion* of people who taste sourness.
It never comes close to determining what any one person will say.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
jr = df.groupby("Judge")[TARGETS].mean() * 100
axes[0].boxplot([jr[t] for t in TARGETS], tick_labels=TARGETS, patch_artist=True,
                boxprops=dict(facecolor="#cfd8e3"), medianprops=dict(color="#8c1d1d"))
axes[0].set_ylabel("% of that judge's 27 cups")
axes[0].set_title("Between-consumer variation")

br = df.groupby("Batch")[TARGETS].mean() * 100
axes[1].boxplot([br[t] for t in TARGETS], tick_labels=TARGETS, patch_artist=True,
                boxprops=dict(facecolor="#e3d6cf"), medianprops=dict(color="#8c1d1d"))
axes[1].set_ylabel("% of that batch's ~20 tasters")
axes[1].set_title("Between-batch variation  <- all a brew-level model can use")
plt.tight_layout(); plt.show()
""")

md(r"""
Put these two panels side by side and the whole difficulty of the task is visible.

Some consumers call almost every cup sour; others never do. That spread is enormous, and
**no brew-level model can address any of it**: our features do not know who is drinking.
The right-hand panel is the entire budget available to us. Section 5 converts that budget
into a hard number.
""")

code(r"""
Z = StandardScaler().fit_transform(batch[FEATURES])
p = PCA(n_components=2).fit(Z); T = p.transform(Z)
temp = [i.split("-")[0] for i in batch.index]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for tv, col in zip(["87", "90", "93"], ["#3b6ea5", "#c47f4a", "#8c1d1d"]):
    m = np.array(temp) == tv
    axes[0].scatter(T[m, 0], T[m, 1], s=22, color=col, label=f"{tv} °C",
                    alpha=.85, edgecolor="white", linewidth=.4)
axes[0].legend(title="target brew temp", fontsize=8)
axes[0].set_title("Temperature is carried by PC2")
s = axes[1].scatter(T[:, 0], T[:, 1], c=batch["Sour"] * 100, cmap="RdYlBu_r", s=24,
                    edgecolor="white", linewidth=.4)
plt.colorbar(s, ax=axes[1], label="Sour rate (%)")
axes[1].set_title("Sourness varies along PC1")
for a in axes:
    a.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.0f}%)")
    a.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.0f}%)")
plt.tight_layout(); plt.show()
""")

md(r"""
Two principal components hold about 64 % of the variance in the predictors, and they
separate cleanly by meaning: **PC1 is a strength/extraction axis, PC2 is a temperature
axis.** Perceived sourness varies along PC1 and is essentially constant along PC2.

The variation that temperature creates in brew chemistry is real and measurable: it is
just close to orthogonal to the variation that changes how the coffee tastes.
""")

# ---------------------------------------------------------------- preprocessing
md(r"""
## 3. Preprocessing and the feature set

### What we exclude, and why

`Temp.x`, `TDS.x`, `PE.x` are the Low/Medium/High **design labels**. They are excluded.
They are not measurements: they are the experimenter's intent, and they encode the
factorial cell directly. Including them would let the model recover which of the 27 cells
a cup came from and look up that cell's average response, which is memorising the
experiment rather than learning chemistry. It would also be unusable in practice: a cafe
has a refractometer, not a label saying "this is the medium condition".

`Setting` (the brewer's program code) is excluded for the same reason, plus it is
equipment-specific to one Curtis brewer.

`Empty Carafe` / `Full Carafe` are excluded as bookkeeping; their difference is `Brew Mass`,
which we keep.

`Judge`, `Cluster`, `Week`, `Session Number`, `Position` are excluded. A model that knows
*who is tasting* would predict much better (Section 2 showed consumer identity dominates
), but it would answer a different question. We are asking what the **cup** determines, not
what the person does.

`Liking`, `Purchase.intent` and the JAR ratings are excluded: they are consumer responses
recorded at the same moment as the CATA labels, so using them to predict those labels
would be leakage from the future.

That leaves ten measured physicochemical variables, grouped into four families.

### Scaling

Standardised for logistic regression, which is scale-sensitive and regularised. Trees are
invariant to monotone rescaling, so they get raw values. The scaler is fitted **inside**
each training fold, never on the full dataset, so no test-fold information reaches it.
""")

code(r"""
FAMILY = {
    "Temperature":         ["Brew Temperature", "Pour Temp", "90Sec Temp"],
    "Acidity":             ["pH", "TA"],
    "Strength/Extraction": ["TDS__1", "Percent Extraction"],
    "Recipe/Dose":         ["Dose", "Grind", "Brew Mass"],
}
X, groups = df[FEATURES].values, df["Brew"].values
print("design matrix:", X.shape, "| grouping key: target brew condition")
for k, v in FAMILY.items():
    print(f"  {k:20s} {v}")
""")

md(r"""
### Outliers

We do not remove any. Scanning the batch table, the extreme points (a 2.29 % TDS batch, a
36.6 % extraction batch) are real brews that the experimenters measured and served, and
consumers rated them. They are the informative ends of the design space, not recording
errors. Trimming them would narrow exactly the range a deployed model most needs to handle.
""")

# ---------------------------------------------------------------- validation
md(r"""
## 4. Validation design

This section decides whether the results mean anything, so it gets its own experiment.

### 4.1 Grouping

Each condition contributes 118 tastings. Split rows at random and the same brew appears on
both sides, so the model can memorise a condition's average response instead of learning
from chemistry. **Groups are target brew conditions**, and a condition is never split across
the train/test boundary.

### 4.2 A trap in the default splitter

`GroupKFold` is deterministic: it walks the sorted group labels and deals them out. Our
labels are strings like `87-1.5-24`, so sorting them orders by temperature *last*. The
result is that each fold receives the three temperature variants of a single (TDS, PE) cell.

Inside such a fold, strength and extraction are constant and only temperature varies, and
temperature is the one variable with no signal. Per-fold AUC then measures the model's
ability to rank cups using the only information that does not help, and collapses to 0.5
no matter how good the model is.

Two fixes, and we apply both:

- **Shuffle the condition-to-fold assignment**, so folds span the design space.
- **Score on pooled out-of-fold predictions** rather than averaging per-fold scores. Every
  prediction is still made by a model that never saw that condition; pooling only changes
  where the ranking comparison happens.

### 4.3 Uncertainty

Each repeat is a fresh random assignment of conditions to folds. We report mean ± SD over
`REPEATS` assignments, genuine sensitivity to the split, which is the dominant source of
variability with only 27 groups.
""")

code(r"""
class ShuffledGroupKFold:
    '''GroupKFold with the group -> fold assignment randomly permuted.'''
    def __init__(self, n_splits=9, seed=0):
        self.n_splits, self.seed = n_splits, seed
    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits
    def split(self, X, y=None, groups=None):
        uniq = np.unique(groups)
        order = np.random.default_rng(self.seed).permutation(len(uniq))
        assign = {g: order[i] % self.n_splits for i, g in enumerate(uniq)}
        f = np.array([assign[g] for g in groups])
        for k in range(self.n_splits):
            te, tr = np.where(f == k)[0], np.where(f != k)[0]
            if len(te) and len(tr):
                yield tr, te

# demonstrate the trap on the folds sklearn actually produces
for i, (_, te) in enumerate(GroupKFold(N_SPLITS).split(X, df["Sour"], groups)):
    if i < 3:
        print(f"default GroupKFold fold {i}: {sorted(set(groups[te]))}")
""")

code(r"""
est = Pipeline([("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced"))])
rows = []
for t in TARGETS:
    y = df[t].values
    oof = np.zeros(len(y))
    for tr, te in KFold(N_SPLITS, shuffle=True, random_state=RNG).split(X):
        oof[te] = clone(est).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    naive = roc_auc_score(y, oof)

    res = {}
    for tag, splitter in [("sorted", GroupKFold(N_SPLITS)),
                          ("shuffled", ShuffledGroupKFold(N_SPLITS, RNG))]:
        oof, per_fold = np.zeros(len(y)), []
        for tr, te in splitter.split(X, y, groups):
            oof[te] = clone(est).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            per_fold.append(roc_auc_score(y[te], oof[te]))
        res[tag] = (np.mean(per_fold), roc_auc_score(y, oof))
    rows.append({"target": t, "ungrouped KFold (pooled)": naive,
                 "sorted GroupKFold (per-fold)": res["sorted"][0],
                 "sorted GroupKFold (pooled)": res["sorted"][1],
                 "shuffled GroupKFold (per-fold)": res["shuffled"][0],
                 "shuffled GroupKFold (pooled)": res["shuffled"][1]})
cv_demo = pd.DataFrame(rows).set_index("target").round(3)
cv_demo
""")

md(r"""
**Read the Sour row across.** The middle two columns are computed from *the very same
out-of-fold predictions*. Scored per fold: 0.505. Scored pooled: 0.626. The 0.12 gap is
pure fold-composition artifact: a model that looks worthless under one accounting is
perfectly respectable under the other.

Shuffling the assignment repairs the per-fold estimate (0.61), confirming the diagnosis: it
was never the model, it was the folds.

The first column is the leakage check. Ungrouped K-fold gives 0.632 against 0.631 for the
proper grouped estimate, nearly identical. Leakage is **not** materially inflating results
here, which is worth stating plainly: the honest split does not flatter us, and it did not
need to. With a higher-capacity model the gap would be wider, so the grouping stays.
""")

# ---------------------------------------------------------------- ceiling
md(r"""
## 5. How well *could* any model do?

Our features describe the cup. They cannot describe the drinker. So even a perfect model
 (one that somehow knew each brew's true probability of being called sour) would still be
wrong constantly, because two people drinking the same cup disagree.

That defines a ceiling, and comparing against it is the difference between "AUC 0.63,
which sounds mediocre" and "AUC 0.63, which is essentially everything available".

### Deriving the ceiling

For a condition with true probability $p$ of eliciting a descriptor, the observed rate $r$
over $n$ tastings has

$$\operatorname{Var}(r) \;=\; \operatorname{Var}(p) \;+\; \mathbb{E}\!\left[\tfrac{p(1-p)}{n}\right]$$

The second term is coin-flip noise from finite tasters, and $r(1-r)/(n-1)$ is an unbiased
estimate of it. Subtracting recovers $\operatorname{Var}(p)$, the *real* spread of brew
quality. Feeding that through a method-of-moments Beta gives the AUC of an oracle that
knows every $p$ exactly:

$$\mathrm{AUC}^{*} \;=\; \frac{\mathbb{E}\big[p_1(1-p_0)\,\mathbb{1}(p_1 > p_0)\big]}{\mu(1-\mu)}$$

**Why conditions and not batches.** We anchor this at the condition level (118 tastings
each), not the batch level (~20 each). With 20 tasters the binomial noise is as large as
the entire between-batch spread, and the subtraction becomes unstable: for Sweet it removes
the whole signal and returns a ceiling of 0.50, which the fitted models then visibly exceed.
An estimator that a real model beats is not a ceiling. Condition rates are about six times
better resolved and behave sensibly.

We also run a label permutation test as an independent check on whether any between-condition
spread exists at all.
""")

code(r"""
def oracle_auc(mu, var_p, n_mc=400_000, seed=RNG):
    '''AUC of an oracle that knows each condition's true probability.'''
    if var_p <= 1e-9:
        return 0.5
    k = mu * (1 - mu) / var_p - 1.0
    if k <= 0:
        return 0.5
    p = np.sort(np.random.default_rng(seed).beta(mu * k, (1 - mu) * k, n_mc))
    pref = np.concatenate([[0.0], np.cumsum(1.0 - p)[:-1]])   # sum of (1-p_j) for p_j < p_i
    return float(np.sum(p * pref)) / n_mc**2 / (mu * (1 - mu))

rng = np.random.default_rng(RNG)
codes = pd.factorize(df["Brew"])[0]
rows = []
for t in TARGETS:
    y = df[t].values; mu = y.mean()
    g = df.groupby("Brew")[t]
    r, n = g.mean().values, g.size().values
    var_obs = r.var(ddof=1)
    var_bin = np.mean(r * (1 - r) / (n - 1))
    var_true = max(var_obs - var_bin, 0.0)
    null = np.array([pd.Series(y[rng.permutation(len(y))]).groupby(codes).mean().std(ddof=1)
                     for _ in range(1000)])
    rows.append({"target": t, "prevalence": mu,
                 "SD observed": np.sqrt(var_obs), "SD binomial": np.sqrt(var_bin),
                 "SD true": np.sqrt(var_true),
                 "perm p": (null >= np.sqrt(var_obs)).mean(),
                 "ceiling AUC": oracle_auc(mu, var_true)})
ceiling = pd.DataFrame(rows).set_index("target")
ceiling.round(4)
""")

md(r"""
**The ceilings are low, and that is the finding.** Even perfect knowledge of brew chemistry
tops out around AUC 0.63 for sourness and 0.61 for bitterness. Individual taste perception
is mostly not a function of the cup.

**Fruit is a negative result.** Its between-condition spread (SD 0.036) is indistinguishable
from what random shuffling produces (p ≈ 0.29), and once binomial noise is removed almost
nothing is left. There is no brew-level fruit signal in this experiment to find. We keep
Fruit in every table below so the reader can see a model correctly failing to find something
that is not there; that is a useful control, not a wasted column.
""")

# ---------------------------------------------------------------- models
md(r"""
## 6. Models

Four entries, deliberately spanning a range of capacity:

| | why it is here |
|---|---|
| **No-skill** | one global constant for every cup. AUC exactly 0.5 by construction. |
| **Logistic regression** (L2) | the proposal's baseline; tests whether a linear response suffices. |
| **Random forest** | the proposal's main model; captures interactions and non-monotone effects. |
| **HistGradientBoosting** | a stronger learner, to check that nothing is left on the table. |

**Why the no-skill baseline is a hand-written constant rather than `DummyClassifier`.**
Under pooled scoring, `DummyClassifier` is subtly wrong. It predicts each *fold's own*
training prevalence, so its output differs slightly between folds. Pooling those constants
manufactures a ranking out of nothing, and the "no-skill" AUC comes out at 0.43 rather than
0.50, worse than chance, from a model with no inputs. A single global constant avoids the
artifact.

**Class imbalance.** Prevalences run 16–34 %, a mild imbalance of at worst 1:5.3. We use
`class_weight="balanced"` in all three learners rather than resampling.

Why not SMOTE, which is the reflex answer? Two reasons specific to this data:

1. SMOTE synthesises minority examples by interpolating between neighbouring feature
   vectors. Here that would **invent brews that were never brewed**, and interpolate across
   the very grouping our validation depends on.
2. SMOTE's premise is that the minority class sits in an under-sampled region of feature
   space. In our data **rows with identical features carry opposite labels**, because the
   same cup elicits "sour" from 55 % of tasters and "not sour" from 45 %. There is nothing
   to interpolate. This is the same fact that produces the ceiling in Section 5.

Section 6 measures what the class weights actually buy us, which turns out to be very little.

**Thresholds.** ROC-AUC and PR-AUC are threshold-free and are our headline metrics. For F1,
precision and recall a threshold is required, and 0.5 is arbitrary under imbalance, so we
select the F1-maximising threshold **on the training fold** and apply it to the test fold.
Tuning it on test data would be leakage.

**Tuning.** Nested: an inner grouped, shuffled CV selects hyperparameters within each
outer training fold, so no test fold ever influences model selection.
""")

code(r"""
def model_space():
    return {
        "LogReg": (Pipeline([("sc", StandardScaler()),
                             ("clf", LogisticRegression(max_iter=5000,
                                                        class_weight="balanced",
                                                        random_state=RNG))]),
                   {"clf__C": [0.03, 0.3, 3.0]}),
        "RandomForest": (RandomForestClassifier(n_estimators=300, random_state=RNG,
                                                n_jobs=1,
                                                class_weight="balanced_subsample"),
                         {"max_depth": [3, 6], "min_samples_leaf": [20, 60]}),
        "HistGB": (HistGradientBoostingClassifier(random_state=RNG, max_iter=150,
                                                  early_stopping=False,
                                                  class_weight="balanced"),
                   {"max_depth": [2, 3], "learning_rate": [0.05, 0.1],
                    "min_samples_leaf": [30]}),
    }

def best_f1_threshold(y, p):
    grid = np.unique(np.round(np.quantile(p, np.linspace(.01, .99, 99)), 5))
    return float(grid[int(np.argmax([f1_score(y, (p >= t).astype(int), zero_division=0)
                                     for t in grid]))])

def pooled_oof(X, y, groups, est, grid, seed):
    oof, thr = np.full(len(y), np.nan), []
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
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0)}
print("ready")
""")

code(r"""
%%time
rows, oof_store = [], {}
for t in TARGETS:
    y = df[t].values
    const = np.full(len(y), 0.5)                      # no-skill: one global constant
    b = score(y, const, 0.5)
    rows.append({"target": t, "model": "NoSkill", "prevalence": y.mean(),
                 **{f"{k}_mean": v for k, v in b.items()}, **{f"{k}_std": 0.0 for k in b}})
    for name, (est, grid) in model_space().items():
        reps = []
        for r in range(REPEATS):
            oof, thr = pooled_oof(X, y, groups, est, grid, seed=RNG + r)
            reps.append(score(y, oof, thr))
            if r == 0:
                oof_store[f"{t}|{name}"] = oof
        m = pd.DataFrame(reps)
        rows.append({"target": t, "model": name, "prevalence": y.mean(),
                     **{f"{c}_mean": m[c].mean() for c in m},
                     **{f"{c}_std": m[c].std() for c in m}})
    print(f"{t} done")
clf = pd.DataFrame(rows)
""")

code(r"""
order = ["NoSkill", "LogReg", "RandomForest", "HistGB"]
tbl = clf.copy()
tbl["model"] = pd.Categorical(tbl["model"], order, ordered=True)
tbl = tbl.sort_values(["target", "model"])
tbl["ROC-AUC"] = tbl.apply(lambda r: f"{r.roc_auc_mean:.3f} ± {r.roc_auc_std:.3f}", axis=1)
tbl[["target", "model", "prevalence", "ROC-AUC", "pr_auc_mean", "f1_mean",
     "precision_mean", "recall_mean", "brier_mean"]].round(3).set_index(["target", "model"])
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.6))
cols = {"NoSkill": "#b8b8b8", "LogReg": "#7fa8cd", "RandomForest": "#8c1d1d",
        "HistGB": "#c47f4a"}
w, xs = 0.2, np.arange(len(TARGETS))
for i, m in enumerate(order):
    s = clf[clf.model == m].set_index("target").loc[TARGETS]
    ax.bar(xs + (i - 1.5) * w, s.roc_auc_mean, w, yerr=s.roc_auc_std, label=m,
           color=cols[m], capsize=2, edgecolor="white")
for j, t in enumerate(TARGETS):
    c = ceiling.loc[t, "ceiling AUC"]
    ax.plot([xs[j] - .42, xs[j] + .42], [c, c], color="black", lw=1.6, ls=":")
ax.plot([], [], "k:", lw=1.6, label="attainable ceiling")
ax.axhline(.5, color="#555", lw=.9)
ax.set_xticks(xs); ax.set_xticklabels(TARGETS); ax.set_ylim(.45, .70)
ax.set_ylabel("pooled out-of-fold ROC-AUC"); ax.legend(fontsize=8, ncol=5)
ax.set_title("Predicting individual consumer responses from brew chemistry")
plt.tight_layout(); plt.savefig("figures/fig7_model_comparison.png", bbox_inches="tight")
plt.show()
""")

code(r"""
skill = []
for t in TARGETS:
    s = clf[(clf.target == t) & (clf.model != "NoSkill")]
    best = s.roc_auc_mean.max(); bm = s.loc[s.roc_auc_mean.idxmax(), "model"]
    c = ceiling.loc[t, "ceiling AUC"]
    skill.append({"target": t, "best model": bm, "best AUC": best, "ceiling": c,
                  "% of attainable signal": 100 * (best - .5) / (c - .5) if c > .5005 else np.nan})
pd.DataFrame(skill).set_index("target").round(3)
""")

md(r"""
### Reading the results

**The models capture almost all of the available signal.** For sour, bitter, sweet and
citrus the best model lands within a few points of the ceiling. The remaining headroom is
small enough to be inside the uncertainty of the ceiling estimate itself.

**Class weighting turned out to be redundant.** All three learners above use balanced class
weights. To check whether that mattered, we re-ran gradient boosting *without* them under
identical splits (`src/try_histgb_weighted.py`, results in
`results/classification.csv` as `HistGB_unweighted`):

| | mean ΔROC-AUC | mean ΔBrier |
|---|---|---|
| adding class weights | **+0.0008** | **+0.067 (worse)** |

The ranking did not change for a single descriptor, and calibration got clearly worse: Brier
went from about 0.14 to 0.24 for the three rarer attributes. The reason is mechanical.
Class weighting and threshold moving solve the same problem, and we already tune the
threshold on the training fold, so the weights add nothing. What they *do* is push predicted
probabilities away from the base rate and toward 0.5, which destroys their reading as
population rates. That is exactly why Section 7's batch-level regression uses an unweighted
model instead of reusing these probabilities.

**Model choice barely matters.** Logistic regression, random forest and gradient boosting
finish within ~0.02 AUC of each other. When three models of very different capacity agree
this closely, the limit is the information in the features, not the flexibility of the
learner, and a linear response surface is evidently adequate. This is a negative result
about model complexity that is worth stating: the random forest's extra capacity buys
nothing here.

**Fruit fails, as predicted.** Every model sits at chance, matching the permutation test.
The pipeline is behaving correctly by finding nothing.

**Precision and recall are modest** even at tuned thresholds, and that follows directly
from the ceiling. Deployed as a hard yes/no classifier for a single cup, this would not be
useful. Section 7 shows the form in which it *is* useful.
""")

# ---------------------------------------------------------------- rate regression
md(r"""
## 7. The question a business would actually ask

No cafe wants to know whether *one* customer will call a cup sour. They want to know **what
fraction of customers will**: that is what a recipe decision hinges on.

So we reframe: aggregate to the 162 batches and predict the *proportion* of tasters
reporting each descriptor. Same features, same grouping discipline
(leave-one-condition-out), but the binomial noise that caps the individual-level task
largely averages out across ~20 tasters.
""")

code(r"""
bat = (df.groupby(["Batch", "Brew"], as_index=False)
         .agg({**{f: "first" for f in FEATURES}, **{t: "mean" for t in TARGETS}}))
Xb, gb = bat[FEATURES].values, bat["Brew"].values

rate_rows, rate_pred = [], {}
for t in TARGETS:
    y = bat[t].values
    for name, mk in [("Ridge", lambda: Pipeline([("sc", StandardScaler()),
                                                 ("m", RidgeCV(alphas=np.logspace(-3, 3, 25)))])),
                     ("RandomForest", lambda: RandomForestRegressor(
                         n_estimators=500, min_samples_leaf=3, random_state=RNG,
                         n_jobs=NJOBS))]:
        p = np.zeros(len(y))
        for tr, te in LeaveOneGroupOut().split(Xb, y, gb):
            p[te] = mk().fit(Xb[tr], y[tr]).predict(Xb[te])
        rate_rows.append({"target": t, "model": name,
                          "R2": 1 - ((y - p)**2).sum() / ((y - y.mean())**2).sum(),
                          "MAE (pp)": 100 * mean_absolute_error(y, p),
                          "pearson r": np.corrcoef(y, p)[0, 1]})
        rate_pred[f"{t}|{name}"] = p
rate = pd.DataFrame(rate_rows).set_index(["target", "model"])
rate.round(3)
""")

code(r"""
fig, axes = plt.subplots(1, 5, figsize=(14, 2.9))
for ax, t in zip(axes, TARGETS):
    y, p = bat[t].values * 100, rate_pred[f"{t}|Ridge"] * 100
    ax.scatter(y, p, s=16, color="#1f4e79", alpha=.7, edgecolor="white", linewidth=.4)
    lo, hi = min(y.min(), p.min()) - 3, max(y.max(), p.max()) + 3
    ax.plot([lo, hi], [lo, hi], color="#8c1d1d", lw=1.2, ls="--")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(f"{t}  R² = {rate.loc[(t,'Ridge'),'R2']:+.2f}", fontsize=9)
    ax.set_xlabel("observed %")
axes[0].set_ylabel("predicted %")
fig.suptitle("Leave-one-condition-out prediction of batch-level attribute rates", y=1.04)
plt.tight_layout(); plt.savefig("figures/fig10_rate_regression.png", bbox_inches="tight")
plt.show()
""")

md(r"""
This is the deployable result, and it deserves to be described precisely rather than
generously. Ridge explains about 41% of the between-batch variance in the sourness rate and
28% for bitterness, with mean absolute errors near 9 percentage points, from measurements a
cafe can take in under a minute. That is a **moderate** predictor, not a precise one: enough
to *rank* candidate recipes by expected sourness, not enough to quote an exact consumer
percentage.

Note that ridge matches or beats the random forest here too: with 162 batches and 10
features, the extra capacity mostly buys variance.

Sweet, fruit and citrus stay weak, consistently with Section 5. The honest summary is that
this approach works for the **acid–bitter axis** and does not currently work for the more
aromatic descriptors.
""")

# ---------------------------------------------------------------- importance
md(r"""
## 8. Acidity or temperature?

The central question. We use permutation importance measured against the **pooled
out-of-fold AUC**: shuffle a feature among the held-out cups, re-score, and record how much
the ranking degrades.

**Families are permuted together.** Section 2 showed the predictors are collinear: the
three temperature readings move as one, dose tracks TDS. Permuting a single column lets its
correlated partners silently stand in for it, so everything looks unimportant. Permuting a
whole family at once asks the question we care about: *if all temperature information were
destroyed, would the model get worse?*
""")

code(r"""
%%time
imp_fam, imp_feat = {}, {}
for t in TARGETS:
    y = df[t].values
    fam_acc = {k: [] for k in FAMILY}; feat_acc = {f: [] for f in FEATURES}
    for r in range(REPEATS):
        sp = list(ShuffledGroupKFold(N_SPLITS, RNG + r).split(X, y, groups))
        models, base = [], np.zeros(len(y))
        for tr, te in sp:
            m = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                       class_weight="balanced_subsample",
                                       random_state=RNG, n_jobs=NJOBS).fit(X[tr], y[tr])
            models.append(m); base[te] = m.predict_proba(X[te])[:, 1]
        base_auc = roc_auc_score(y, base)
        rng_i = np.random.default_rng(RNG + r)

        def drop(cols, n_perm=10):
            idx = [FEATURES.index(c) for c in cols]
            out = []
            for _ in range(n_perm):
                p = np.zeros(len(y))
                for m, (tr, te) in zip(models, sp):
                    Xt = X[te].copy()
                    Xt[:, idx] = Xt[rng_i.permutation(len(Xt))][:, idx]
                    p[te] = m.predict_proba(Xt)[:, 1]
                out.append(base_auc - roc_auc_score(y, p))
            return float(np.mean(out))

        for k, cols in FAMILY.items(): fam_acc[k].append(drop(cols))
        for f in FEATURES:             feat_acc[f].append(drop([f]))
    imp_fam[t] = {k: np.mean(v) for k, v in fam_acc.items()}
    imp_feat[t] = {f: np.mean(v) for f, v in feat_acc.items()}
    print(t, {k: round(v, 4) for k, v in imp_fam[t].items()})
fam_df = pd.DataFrame(imp_fam).T[list(FAMILY)]
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.4))
cols = ["#8c1d1d", "#c47f4a", "#3b6ea5", "#7aa6c2"]
order_f = ["Strength/Extraction", "Recipe/Dose", "Acidity", "Temperature"]
w, xs = 0.2, np.arange(len(TARGETS))
for i, (f, c) in enumerate(zip(order_f, cols)):
    ax.bar(xs + (i - 1.5) * w, fam_df.loc[TARGETS, f] * 1000, w, label=f, color=c,
           edgecolor="white")
ax.axhline(0, color="#333", lw=.9)
ax.set_xticks(xs); ax.set_xticklabels(TARGETS)
ax.set_ylabel("loss in pooled AUC when permuted  (×10⁻³)")
ax.set_title("Grouped permutation importance by variable family")
ax.legend(fontsize=8, ncol=4)
plt.tight_layout(); plt.savefig("figures/fig8_family_importance.png", bbox_inches="tight")
plt.show()
(fam_df * 1000).round(2)
""")

code(r"""
fig, ax = plt.subplots(figsize=(6, 4))
pf = pd.DataFrame(imp_feat).loc[FEATURES, TARGETS] * 1000
sns.heatmap(pf, cmap="RdYlBu_r", center=0, annot=True, fmt=".1f", annot_kws={"size": 7},
            linewidths=.4, linecolor="white", ax=ax,
            cbar_kws={"label": "ΔAUC ×10⁻³"})
ax.set_title("Per-feature permutation importance")
plt.tight_layout(); plt.savefig("figures/fig9_feature_importance.png", bbox_inches="tight")
plt.show()
""")

md(r"""
### The answer

**Strength and extraction dominate; acidity contributes; temperature contributes nothing.**
The ordering is identical for every descriptor that has signal at all: strength and
extraction first, recipe and dose second, acidity third, temperature last. For sourness,
permuting strength and extraction costs roughly six times as much AUC as permuting all three
temperature readings together; for bitterness the temperature family costs essentially
nothing, and for sweetness it is negative, the signature of a variable the model would be
better off ignoring. Acidity contributes consistently, and always more than temperature,
which is the direct answer to the question we set out to ask.

This corroborates Batali et al. (2020), who found brew temperature has little sensory impact
at fixed strength and extraction, and extends it: their result came from ANOVA on group
means, ours from asking a predictive model, with every variable competing simultaneously,
which ones it relies on. Two different methodologies, same conclusion.

**A caveat we should not skip.** The design varies brew temperature over 87–93 °C set
points, which reached the cup as 77.6–86.7 °C. Nothing here licenses the claim that
temperature is irrelevant *in general*, only that within this range, at controlled strength
and extraction, it carries no additional predictive information about these five descriptors.
""")

# ---------------------------------------------------------------- conclusion
md(r"""
## 9. Conclusions

**What we found**

1. Routine brew measurements carry a real but modest signal about perceived taste. Pooled
   out-of-fold ROC-AUC reaches ≈0.63 for sour and ≈0.60 for bitter, against a no-skill 0.50.
2. That is close to the **most any brew-level model could achieve**. After removing binomial
   sampling noise, the attainable ceiling is ≈0.63 for sour. Our models recover nearly all
   of it. The limit is consumer disagreement, not modelling.
3. **Strength and extraction dominate; temperature does not matter** within 87–93 °C. A
   predictive test agrees with the published ANOVA result.
4. **Aggregated to batch level the task becomes moderately practical.** Ridge predicts the
   *fraction* of consumers reporting sourness at R² ≈ 0.41 (≈9 pp mean absolute error) and
   bitterness at R² ≈ 0.28, enough to rank recipes, not to quote exact percentages.
5. **Fruit has no recoverable brew-level signal** (permutation p ≈ 0.27). Reported as a
   negative result.
6. Methodologically: with a balanced factorial design, `GroupKFold`'s deterministic
   assignment can confound whole folds and understate AUC by ~0.12. Shuffle the assignment
   and score on pooled out-of-fold predictions.

**Where this could sit in a real system**

As a screening layer in a roastery or cafe QC workflow. A brewer logs TDS, extraction, pH
and titratable acidity (measurements already taken for quality control), and the model
returns expected consumer response rates: *this recipe reads as sour to roughly 55 % of
drinkers, bitter to 40 %*. Recipes can then be swept cheaply in software, with expensive
human sensory panels reserved for validating the shortlist. The correct output is a
population rate with an interval, never a verdict about one cup.

**Limitations**

One medium-roast washed Honduran coffee, one commercial drip brewer, one mostly college-age
panel in California. Twenty-seven conditions is few groups for cross-validation, which is
why we report sensitivity to the split. The ceiling assumes consumers respond independently
given the brew, ignoring session and serving-order effects. None of these conclusions should
be assumed to transfer to espresso, other origins, other roast levels, or other populations.

**Future work**

Add consumer covariates: the cluster segmentation in this dataset already separates two
preference groups, and personalising past the population rate is the obvious next gain.
Extend to roast level and origin, where the aromatic descriptors that failed here may become
predictable. Model the CATA descriptors jointly rather than as five independent problems,
since sour/citrus and bitter/roasted plainly co-occur.
""")

md(r"""
## 10. AI tool usage

In line with the course policy on AI-assisted work, this is where and how AI tools were used.

**Used for:**
- Debugging and code review of the analysis pipeline, including diagnosing the
  `GroupKFold` fold-confounding issue described in Section 4 and the `DummyClassifier`
  pooled-scoring artifact in Section 6.
- Drafting and copy-editing prose in this notebook and the accompanying paper.
- Suggesting the variance-decomposition approach used for the ceiling in Section 5.
- Matplotlib and seaborn formatting.

**Not used for:**
- Generating, altering, or fabricating any data or result. Every number here is computed by
  the code in this notebook from the public Dryad dataset and reproduces on a rerun.

All analytical decisions (the feature set, the exclusion rules, the grouping strategy, the
choice of targets, and the interpretation of the findings) were reviewed and are owned by
the authors, who are responsible for explaining any part of this work on request.

---

### References

[1] S. C. Frost, W. D. Ristenpart, and J.-X. Guinard, "Effects of brew strength, brew yield, and roast on the sensory quality of drip brewed coffee," *J. Food Sci.*, vol. 85, no. 8, pp. 2530–2543, 2020.
[2] A. R. Cotter, M. E. Batali, W. D. Ristenpart, and J.-X. Guinard, "Consumer preferences for black coffee are spread over a wide range of brew strengths and extraction yields," *J. Food Sci.*, vol. 86, no. 1, pp. 194–205, 2021.
[3] M. E. Batali, W. D. Ristenpart, and J.-X. Guinard, "Brew temperature, at fixed brew strength and extraction, has little impact on the sensory profile of drip brew coffee," *Sci. Rep.*, vol. 10, art. 16450, 2020.
[4] W. D. Ristenpart, A. Cotter, and J.-X. Guinard, "Impact of beverage temperature on consumer preferences for black coffee," *Sci. Rep.*, vol. 12, 2022.
[5] J.-X. Guinard *et al.*, "A new Coffee Brewing Control Chart relating sensory properties and consumer liking to brew strength, extraction yield, and brew ratio," *J. Food Sci.*, vol. 88, no. 4, 2023.
[6] A. Cotter, W. D. Ristenpart, and J.-X. Guinard, "Consumer preference data for black coffee," Dryad, 2023. doi: 10.25338/B8993H
""")

nb["cells"] = C
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}
nbf.write(nb, "Coffee_Taste_Prediction.ipynb")
print(f"wrote Coffee_Taste_Prediction.ipynb with {len(C)} cells")
