"""
Promote the class-weighted gradient boosting to the headline result, and keep the
unweighted run on record as the ablation.

After this, results/classification.csv contains:
    HistGB              the weighted model (all three learners now weighted)
    HistGB_unweighted   the original run, retained so the ablation is reproducible
"""
import pandas as pd

clf = pd.read_csv("results/classification.csv")
wt = pd.read_csv("results/histgb_weighted.csv")

if "HistGB_unweighted" in set(clf.model):
    raise SystemExit("already applied")

clf.loc[clf.model == "HistGB", "model"] = "HistGB_unweighted"
wt["model"] = "HistGB"
out = pd.concat([clf, wt], ignore_index=True)
out.to_csv("results/classification.csv", index=False)

print("models now in classification.csv:", sorted(out.model.unique()))
print()
cols = ["target", "model", "roc_auc_mean", "f1_mean", "recall_mean", "brier_mean"]
print(out[out.model.str.startswith("HistGB")]
      .sort_values(["target", "model"])[cols].round(3).to_string(index=False))
