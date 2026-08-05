"""List every em-dash in the notebook's markdown cells, with context."""
import re
import sys

import nbformat

DASH = "—"
nb = nbformat.read("Coffee_Taste_Prediction.ipynb", as_version=4)

n = 0
for ci, c in enumerate(nb.cells):
    if c.cell_type != "markdown":
        continue
    for m in re.finditer(DASH, c.source):
        n += 1
        s = re.sub(r"\s+", " ", c.source)
        # recompute position in the flattened text
        a = max(0, m.start() - 60)
        ctx = re.sub(r"\s+", " ", c.source[a:m.start()])
        nxt = re.sub(r"\s+", " ", c.source[m.end():m.end() + 60])
        print(f"{n:3d} [cell {ci}] ...{ctx} <<>> {nxt}...")

print(f"\ntotal em-dashes in markdown: {n}")
code_hits = sum(c.source.count(DASH) for c in nb.cells if c.cell_type == "code")
print(f"em-dashes in code cells: {code_hits}")
