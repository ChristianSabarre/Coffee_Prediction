"""Quick structural exploration of the Dryad coffee dataset."""
import pandas as pd
import numpy as np

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

df = pd.read_csv("data/cotter_dataset.csv")
print("shape:", df.shape)
print()
print("dtypes:")
print(df.dtypes.to_string())
print()
print("missing per column (non-zero only):")
m = df.isna().sum()
print(m[m > 0].to_string() if (m > 0).any() else "  none")
print()
print("n unique judges:", df["Judge"].nunique())
print("n unique brews:", df["Brew"].nunique())
print("rows per brew:", df.groupby("Brew").size().describe().to_string())
print()
print("Brew labels:", sorted(df["Brew"].unique()))
print()

CATA = ["Tea.floral", "Fruit", "Citrus", "Green.veg", "Paper.wood", "Burnt", "Cereal",
        "Nutty", "Dark.chocolate", "Caramel", "Bitter", "Astringent", "Roasted",
        "Sour", "Thick.viscous", "Sweet", "Rubber"]
print("CATA prevalence:")
print((df[CATA].mean() * 100).sort_values(ascending=False).round(2).to_string())
print()

PHYS = ["Dose", "Grind", "Brew Mass", "TDS__1", "Percent Extraction", "pH",
        "Initial NaOH", "Final NaOH", "Volume", "Brew Temperature", "Pour Temp", "90Sec Temp"]
print("physicochemical describe:")
print(df[PHYS].describe().T.round(3).to_string())
print()

# does the titration volume equal final - initial?
ta = df["Final NaOH"] - df["Initial NaOH"]
print("TA (Final-Initial) vs Volume column: max abs diff =",
      float((ta - df["Volume"]).abs().max()))
print("TA range:", round(ta.min(), 3), "-", round(ta.max(), 3))
print()

# are physicochemical values constant within a brew?
print("within-brew std of physicochemical vars (max across brews):")
print(df.groupby("Brew")[PHYS].std().max().round(6).to_string())
print()

print("Setting values:", sorted(df["Setting"].astype(str).unique()))
print("Grind values:", sorted(df["Grind"].unique()))
print()
print("Temp.x/TDS.x/PE.x levels:", df["Temp.x"].unique(), df["TDS.x"].unique(), df["PE.x"].unique())
print()
print("brew-level table:")
bl = df.groupby("Brew")[PHYS].first()
bl["Sour_rate"] = df.groupby("Brew")["Sour"].mean()
bl["Bitter_rate"] = df.groupby("Brew")["Bitter"].mean()
print(bl.round(3).to_string())
