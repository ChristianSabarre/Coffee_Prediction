"""Second pass: uncover the batch structure hidden inside each target brew condition."""
import pandas as pd
import numpy as np

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

df = pd.read_csv("data/cotter_dataset.csv")

MEAS = ["Brew Mass", "TDS__1", "Percent Extraction", "pH", "Initial NaOH",
        "Final NaOH", "Volume", "Brew Temperature", "Pour Temp", "90Sec Temp"]

# how many distinct measured profiles exist?
prof = df[["Brew"] + MEAS].drop_duplicates()
print("unique (Brew + measurement) profiles:", len(prof))
print("unique measurement profiles alone:", len(df[MEAS].drop_duplicates()))
print()

print("distinct batches per target brew condition:")
nb = df.groupby("Brew")[MEAS].apply(lambda g: len(g.drop_duplicates()))
print(nb.to_string())
print("total:", nb.sum())
print()

# is a batch identified by (Brew, Week) or (Brew, Session Number)?
for keys in [["Brew", "Week"], ["Brew", "Session Number"], ["Brew", "Week", "Session Number"]]:
    n = df.groupby(keys)[MEAS].apply(lambda g: len(g.drop_duplicates()))
    print(f"{keys}: groups={len(n)}, max distinct profiles inside a group={n.max()}")
print()

print("example - all batches of brew 87-1.5-24:")
sub = df[df["Brew"] == "87-1.5-24"]
print(sub.groupby(["Week", "Session Number"])[MEAS].first().round(3).to_string())
print()

print("how many judges tasted each (Brew, Week) batch:")
g = df.groupby(["Brew", "Week"]).size()
print(g.describe().to_string())
print()

# session/week layout
print("sessions per week:", df.groupby("Week")["Session Number"].unique().to_dict())
print("brews per session:", df.groupby("Session Number")["Brew"].nunique().to_dict())
print()

# variation of measurements across batches of the same condition
batch = df.groupby(["Brew", "Week"])[MEAS].first().reset_index()
print("batch-level table (81 rows expected):", batch.shape)
print("within-condition std across weeks (mean over 27 conditions):")
print(batch.groupby("Brew")[MEAS].std().mean().round(3).to_string())
print()
print("overall between-batch std:")
print(batch[MEAS].std().round(3).to_string())
