"""Generate every figure used in the paper, poster and notebook."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "axes.grid": True,
    "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})

TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
NICE = {"TDS__1": "TDS (%)", "Percent Extraction": "Extraction (%)",
        "Brew Temperature": "Brew temp (°C)", "Pour Temp": "Pour temp (°C)",
        "90Sec Temp": "90 s temp (°C)", "TA": "Titratable acidity (mL)",
        "Brew Mass": "Brew mass (g)", "Dose": "Dose (g)", "Grind": "Grind setting",
        "pH": "pH"}
CATA = ["Roasted", "Sour", "Bitter", "Nutty", "Paper.wood", "Dark.chocolate",
        "Tea.floral", "Sweet", "Citrus", "Burnt", "Fruit", "Green.veg", "Caramel",
        "Astringent", "Cereal", "Thick.viscous", "Rubber"]
C = {"acc": "#8c1d1d", "mid": "#c47f4a", "base": "#7a7a7a", "hl": "#1f4e79"}


def load():
    df = pd.read_csv("data/cotter_dataset.csv")
    df["TA"] = df["Final NaOH"] - df["Initial NaOH"]
    df["Batch"] = df["Brew"] + "_S" + df["Session Number"].astype(str)
    return df


def fig_prevalence(df):
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    v = (df[CATA].mean() * 100).sort_values(ascending=False)
    cols = [C["acc"] if k in TARGETS else "#c9c9c9" for k in v.index]
    ax.bar(range(len(v)), v.values, color=cols, edgecolor="white", linewidth=0.6)
    ax.set_xticks(range(len(v)))
    ax.set_xticklabels([k.replace(".", " / ") for k in v.index], rotation=55,
                       ha="right", fontsize=7.5)
    ax.set_ylabel("Tastings reporting attribute (%)")
    ax.set_title("Check-all-that-apply attribute prevalence (n = 3,186 tastings)")
    for i, val in enumerate(v.values):
        ax.text(i, val + 0.7, f"{val:.1f}", ha="center", fontsize=6.2,
                color="#333" if v.index[i] not in TARGETS else C["acc"])
    ax.set_ylim(0, max(v.values) * 1.16)
    h = [plt.Rectangle((0, 0), 1, 1, color=C["acc"]),
         plt.Rectangle((0, 0), 1, 1, color="#c9c9c9")]
    ax.legend(h, ["Modelled in this study", "Not modelled"], fontsize=7,
              frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_prevalence.png", bbox_inches="tight")
    plt.close(fig)


def fig_corr(df):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    c = df[FEATURES].rename(columns=NICE).corr()
    mask = np.triu(np.ones_like(c, dtype=bool), k=1)
    sns.heatmap(c, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax,
                annot=True, fmt=".2f", annot_kws={"size": 5.6}, square=True,
                cbar_kws={"shrink": 0.7, "label": "Pearson r"}, linewidths=0.4,
                linecolor="white")
    ax.set_title("Correlation among physicochemical predictors")
    ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2_correlation.png", bbox_inches="tight")
    plt.close(fig)


def fig_distributions(df):
    keys = ["Brew Temperature", "pH", "TA", "TDS__1", "Percent Extraction", "Pour Temp"]
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.6))
    for ax, k in zip(axes.ravel(), keys):
        b = df.groupby("Batch")[k].first()
        ax.hist(b, bins=18, color=C["hl"], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axvline(b.mean(), color=C["acc"], lw=1.2, ls="--")
        ax.set_xlabel(NICE[k])
        ax.set_ylabel("Batches")
        ax.set_title(f"μ={b.mean():.2f}, σ={b.std():.2f}", fontsize=7.5)
    fig.suptitle("Distribution of measured brew variables across the 162 physical batches",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_distributions.png", bbox_inches="tight")
    plt.close(fig)


def fig_signal(df, pairs=None, name="fig4_signal", size=(6.8, 3.8), title=True):
    """Batch-level descriptor rate against the two contrasted variable families."""
    b = df.groupby("Batch").agg({**{f: "first" for f in FEATURES},
                                 **{t: "mean" for t in TARGETS}})
    if pairs is None:
        pairs = [("TDS__1", "Sour"), ("TDS__1", "Bitter"),
                 ("TA", "Sour"), ("Brew Temperature", "Sour"),
                 ("Percent Extraction", "Bitter"), ("Brew Temperature", "Bitter")]
    nrow = 1 if len(pairs) <= 3 else 2
    fig, axes = plt.subplots(nrow, 3, figsize=size)
    for ax, (x, t) in zip(np.atleast_1d(axes).ravel(), pairs):
        ax.scatter(b[x], b[t] * 100, s=16, color=C["hl"], alpha=0.7,
                   edgecolor="white", linewidth=0.4)
        z = np.polyfit(b[x], b[t] * 100, 1)
        xs = np.linspace(b[x].min(), b[x].max(), 50)
        r = np.corrcoef(b[x], b[t])[0, 1]
        ax.plot(xs, np.polyval(z, xs), color=C["acc"], lw=1.4)
        ax.set_xlabel(NICE[x])
        ax.set_ylabel(f"{t} rate (%)")
        ax.set_title(f"r = {r:+.2f}", fontsize=8)
    if title:
        fig.suptitle("Batch-level attribute rates versus brew chemistry", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")
    plt.close(fig)


def fig_consumer_variability(df):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    jr = df.groupby("Judge")[TARGETS].mean() * 100
    axes[0].boxplot([jr[t] for t in TARGETS], labels=TARGETS, patch_artist=True,
                    boxprops=dict(facecolor="#cfd8e3", edgecolor=C["hl"]),
                    medianprops=dict(color=C["acc"], lw=1.4),
                    flierprops=dict(markersize=2.5, markerfacecolor="#888",
                                    markeredgecolor="none"))
    axes[0].set_ylabel("Per-consumer usage rate (%)")
    axes[0].set_title("Consumers differ widely in how often\nthey use each descriptor",
                      fontsize=8.5)
    axes[0].tick_params(labelsize=7.5)

    br = df.groupby("Batch")[TARGETS].mean() * 100
    axes[1].boxplot([br[t] for t in TARGETS], labels=TARGETS, patch_artist=True,
                    boxprops=dict(facecolor="#e3d6cf", edgecolor=C["mid"]),
                    medianprops=dict(color=C["acc"], lw=1.4),
                    flierprops=dict(markersize=2.5, markerfacecolor="#888",
                                    markeredgecolor="none"))
    axes[1].set_ylabel("Per-batch agreement rate (%)")
    axes[1].set_title("Between-batch spread is the only signal\na brew-level model can use",
                      fontsize=8.5)
    axes[1].tick_params(labelsize=7.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_variability.png", bbox_inches="tight")
    plt.close(fig)


def fig_pca(df):
    b = df.groupby("Batch").agg({**{f: "first" for f in FEATURES}, "Sour": "mean"})
    cond = [i.split("_S")[0] for i in b.index]
    temp = [c.split("-")[0] for c in cond]
    Z = StandardScaler().fit_transform(b[FEATURES])
    p = PCA(n_components=2).fit(Z)
    T = p.transform(Z)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for t, col in zip(["87", "90", "93"], ["#3b6ea5", "#c47f4a", "#8c1d1d"]):
        m = np.array(temp) == t
        axes[0].scatter(T[m, 0], T[m, 1], s=20, color=col, alpha=0.8, label=f"{t} °C",
                        edgecolor="white", linewidth=0.4)
    axes[0].legend(title="Target brew temp", fontsize=7, title_fontsize=7, frameon=False)
    axes[0].set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].set_title("Brew temperature is encoded mainly by PC2", fontsize=8.5)

    s = axes[1].scatter(T[:, 0], T[:, 1], c=b["Sour"] * 100, cmap="RdYlBu_r", s=22,
                        edgecolor="white", linewidth=0.4)
    plt.colorbar(s, ax=axes[1], label="Sour rate (%)", shrink=0.85)
    axes[1].set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.1f}%)")
    axes[1].set_title("but perceived sourness varies along PC1", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig6_pca.png", bbox_inches="tight")
    plt.close(fig)


def fig_model_comparison(clf, res):
    ceil = res["ceiling"]
    models = ["NoSkill", "LogReg", "RandomForest", "HistGB"]
    cols = {"NoSkill": "#b8b8b8", "LogReg": "#7fa8cd", "RandomForest": C["acc"],
            "HistGB": C["mid"]}
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    w, xs = 0.2, np.arange(len(TARGETS))
    for i, m in enumerate(models):
        sub = clf[clf.model == m].set_index("target").loc[TARGETS]
        ax.bar(xs + (i - 1.5) * w, sub.roc_auc_mean, w, yerr=sub.roc_auc_std,
               label=m, color=cols[m], capsize=2,
               error_kw=dict(lw=0.8, ecolor="#444"), edgecolor="white", linewidth=0.5)
    for j, t in enumerate(TARGETS):
        c = ceil[t]["corrected_oracle_auc"]
        ax.plot([xs[j] - 0.42, xs[j] + 0.42], [c, c], color="black", lw=1.5, ls=":")
    ax.plot([], [], color="black", lw=1.5, ls=":", label="attainable ceiling")
    ax.axhline(0.5, color="#555", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(TARGETS)
    ax.set_ylabel("pooled out-of-fold ROC-AUC")
    ax.set_ylim(0.45, 0.70)
    ax.set_title("Predicting individual consumer responses from brew chemistry")
    ax.legend(fontsize=7, frameon=False, ncol=5, loc="upper center")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig7_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_family_importance(res):
    fam = pd.DataFrame(res["importance_family"]).T.loc[TARGETS]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    order = ["Strength/Extraction", "Recipe/Dose", "Acidity", "Temperature"]
    cols = ["#8c1d1d", "#c47f4a", "#3b6ea5", "#7aa6c2"]
    w, xs = 0.2, np.arange(len(TARGETS))
    for i, (f, c) in enumerate(zip(order, cols)):
        ax.bar(xs + (i - 1.5) * w, fam[f] * 1000, w, label=f, color=c,
               edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="#333", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(TARGETS)
    ax.set_ylabel("Drop in ROC-AUC when permuted\n(×10$^{-3}$)")
    ax.set_title("Grouped permutation importance by variable family")
    ax.legend(fontsize=7, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig8_family_importance.png", bbox_inches="tight")
    plt.close(fig)


def fig_feature_importance(res):
    pf = pd.DataFrame(res["importance_feature"]).loc[FEATURES, TARGETS] * 1000
    pf.index = [NICE[i] for i in pf.index]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    sns.heatmap(pf, cmap="RdYlBu_r", center=0, annot=True, fmt=".1f",
                annot_kws={"size": 6}, ax=ax, linewidths=0.4, linecolor="white",
                cbar_kws={"shrink": 0.8, "label": "ΔAUC ×10$^{-3}$"})
    ax.set_title("Per-feature permutation importance")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig9_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def fig_rate_regression(batch, res):
    fig, axes = plt.subplots(1, 5, figsize=(9.4, 2.3))
    for ax, t in zip(axes, TARGETS):
        r2 = res["rate_regression"][f"{t}|Ridge"]["r2"]
        y = batch[t].values * 100
        p = batch[f"pred_{t}_Ridge"].values * 100
        ax.scatter(y, p, s=14, color=C["hl"], alpha=0.7, edgecolor="white", linewidth=0.4)
        lo = min(y.min(), p.min()) - 3
        hi = max(y.max(), p.max()) + 3
        ax.plot([lo, hi], [lo, hi], color=C["acc"], lw=1.2, ls="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{t}   R² = {r2:+.2f}", fontsize=8)
        ax.set_xlabel("observed %")
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("predicted %")
    fig.suptitle("Leave-one-condition-out prediction of batch-level attribute rates",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig10_rate_regression.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = load()
    fig_prevalence(df)
    fig_corr(df)
    fig_distributions(df)
    fig_signal(df)
    # compact single-row variant for the (page-limited) paper
    fig_signal(df, pairs=[("TDS__1", "Sour"), ("TA", "Sour"), ("Brew Temperature", "Sour")],
               name="fig4_signal_compact", size=(6.8, 2.05), title=False)
    fig_consumer_variability(df)
    fig_pca(df)
    print("EDA figures done")
    if os.path.exists("results/results.json"):
        res = json.load(open("results/results.json"))
        clf = pd.read_csv("results/classification.csv")
        batch = pd.read_csv("results/batch_level.csv")
        fig_model_comparison(clf, res)
        fig_family_importance(res)
        fig_feature_importance(res)
        fig_rate_regression(batch, res)
        print("result figures done")
