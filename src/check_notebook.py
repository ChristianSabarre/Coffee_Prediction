"""Verify the executed notebook: no errors, all cells ran, numbers match the pipeline."""
import json
import re

import nbformat

nb = nbformat.read("Coffee_Taste_Prediction.ipynb", as_version=4)

code = [c for c in nb.cells if c.cell_type == "code"]
errors = [(i, o) for i, c in enumerate(code) for o in c.get("outputs", [])
          if o.get("output_type") == "error"]
unrun = [i for i, c in enumerate(code) if c.get("execution_count") is None]
imgs = sum(1 for c in code for o in c.get("outputs", [])
           if "image/png" in o.get("data", {}))

print(f"cells            : {len(nb.cells)} ({len(code)} code, "
      f"{len(nb.cells)-len(code)} markdown)")
print(f"unexecuted cells : {unrun if unrun else 'none'}")
print(f"error outputs    : {len(errors)}")
for i, o in errors:
    print(f"   cell {i}: {o.get('ename')}: {str(o.get('evalue'))[:120]}")
print(f"rendered figures : {imgs}")
print(f"execution order  : {'monotonic' if [c['execution_count'] for c in code] == sorted(c['execution_count'] for c in code) else 'OUT OF ORDER'}")

# --- cross-check the notebook's own printed numbers against results/results.json
txt = "\n".join(o.get("text", "") for c in code for o in c.get("outputs", [])
                if o.get("output_type") == "stream")
txt += "\n".join(str(o.get("data", {}).get("text/plain", ""))
                 for c in code for o in c.get("outputs", []))

R = json.load(open("results/results.json"))
print("\ncross-check vs pipeline results.json")
ok = True
for t in ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]:
    ceil = R["ceiling"][t]["corrected_oracle_auc"]
    # the notebook prints the ceiling in its `ceiling` dataframe
    found = re.search(rf"{t}\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)", txt)
    got = float(found.group(1)) if found else None
    match = got is not None and abs(got - ceil) < 0.002
    ok &= match
    print(f"  {t:7s} ceiling pipeline={ceil:.4f}  notebook={got}  "
          f"{'OK' if match else 'MISMATCH'}")
print("\nverdict:", "notebook reproduces the pipeline" if ok else "DISCREPANCY - investigate")
