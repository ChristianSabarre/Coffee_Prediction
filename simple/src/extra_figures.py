"""
The three figures the paper needs that run_analysis.py does not already write:
class balance, the distribution of each measurement, and the workflow diagram.

    python simple/src/extra_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

F = "simple/figures"
TARGETS = ["Sour", "Bitter", "Sweet", "Citrus", "Fruit"]
FEATURES = ["Brew Temperature", "Pour Temp", "90Sec Temp", "pH", "TA",
            "TDS__1", "Percent Extraction", "Dose", "Grind", "Brew Mass"]
LABEL = {"Brew Temperature": "Brew temp (C)", "Pour Temp": "Pour temp (C)",
         "90Sec Temp": "90s temp (C)", "pH": "pH", "TA": "Titratable acidity (mL)",
         "TDS__1": "TDS (%)", "Percent Extraction": "Extraction (%)",
         "Dose": "Dose (g)", "Grind": "Grind", "Brew Mass": "Brew mass (g)"}
plt.rcParams.update({"figure.dpi": 160, "font.size": 9, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False})

df = pd.read_csv("simple/data/cotter_dataset.csv")
batch = pd.read_csv("simple/results/batch_level.csv")

# ---------------------------------------------------------- 1. class balance
prev = (df[TARGETS].mean() * 100)
fig, ax = plt.subplots(figsize=(4.6, 2.8))
bars = ax.bar(prev.index, prev.values, color="#1f4e79", edgecolor="white")
ax.bar(prev.index, 100 - prev.values, bottom=prev.values, color="#d9d9d9",
       edgecolor="white")
for b, v in zip(bars, prev.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}%", ha="center",
            fontsize=8)
ax.set_ylabel("% of the 3,186 tastings")
ax.set_ylim(0, 100)
ax.set_title("Reported (blue) vs not reported (grey) for each descriptor")
fig.tight_layout()
fig.savefig(f"{F}/fig0_class_balance.png", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------ 2. feature histograms
fig, axes = plt.subplots(2, 5, figsize=(11, 4))
for ax, f in zip(axes.ravel(), FEATURES):
    ax.hist(batch[f], bins=18, color="#1f4e79", edgecolor="white")
    ax.set_title(LABEL[f], fontsize=9)
    ax.tick_params(labelsize=7)
axes[0, 0].set_ylabel("brews")
axes[1, 0].set_ylabel("brews")
fig.suptitle("Distribution of each measurement across the 162 brews", y=1.02)
fig.tight_layout()
fig.savefig(f"{F}/fig0b_distributions.png", bbox_inches="tight")
plt.close(fig)

# --------------------------------------------------------- 3. workflow diagram
STAGES = ["Dataset\ncollection", "Exploratory\ndata analysis",
          "Data\npreprocessing", "Train-test split\nby brew condition",
          "Model\ndevelopment", "Model\nevaluation",
          "SHAP feature\nimportance", "Best model\nselection"]
fig, ax = plt.subplots(figsize=(11, 1.9))
ax.set_xlim(0, len(STAGES) * 10)
ax.set_ylim(0, 10)
ax.axis("off")
for i, s in enumerate(STAGES):
    x = i * 10 + 0.6
    ax.add_patch(FancyBboxPatch((x, 2.6), 8.0, 4.8,
                                boxstyle="round,pad=0.25,rounding_size=0.6",
                                facecolor="#eef2f7" if i % 2 == 0 else "#f7efe8",
                                edgecolor="#1f4e79", linewidth=1.1))
    ax.text(x + 4.0, 5.0, s, ha="center", va="center", fontsize=8.5,
            color="#1a1a1a")
    if i < len(STAGES) - 1:
        ax.add_patch(FancyArrowPatch((x + 8.35, 5.0), (x + 10.3, 5.0),
                                     arrowstyle="-|>", mutation_scale=11,
                                     color="#8c1d1d", linewidth=1.2))
fig.tight_layout()
fig.savefig(f"{F}/fig0c_workflow.png", bbox_inches="tight")
plt.close(fig)

print("wrote fig0_class_balance.png, fig0b_distributions.png, fig0c_workflow.png")
