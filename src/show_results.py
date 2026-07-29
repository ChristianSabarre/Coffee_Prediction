import json
import pandas as pd

R = json.load(open("results/results.json"))

print("--- SKILL ---")
for t, v in R["skill"].items():
    print(f"{t:8s} best={v['best_auc']:.3f} ({v['best_model']:12s}) "
          f"ceiling={v['ceiling']:.3f} skill={v['skill_fraction']*100:6.1f}%")

print("\n--- FAMILY IMPORTANCE (delta AUC x 1000) ---")
print((pd.DataFrame(R["importance_family"]).T * 1000).round(2).to_string())

print("\n--- PER-FEATURE IMPORTANCE (x1000) ---")
print((pd.DataFrame(R["importance_feature"]) * 1000).round(2).to_string())

print("\n--- RATE REGRESSION ---")
for k, v in R["rate_regression"].items():
    print(f"{k:24s} R2={v['r2']:+.3f}  MAE={100*v['mae']:.2f}pp  r={v['pearson']:+.3f}")

print("\n--- CLASSIFICATION (full) ---")
d = pd.read_csv("results/classification.csv")
o = ["NoSkill", "LogReg", "RandomForest", "HistGB"]
d["model"] = pd.Categorical(d["model"], o, ordered=True)
cols = ["target", "model", "prevalence", "roc_auc_mean", "roc_auc_std", "pr_auc_mean",
        "f1_mean", "precision_mean", "recall_mean", "brier_mean"]
print(d.sort_values(["target", "model"])[cols].round(3).to_string(index=False))
