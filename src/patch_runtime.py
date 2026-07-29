"""Correct the stated runtime to what the notebook actually took (measured ~60 min)."""
import sys

import nbformat

NB = "Coffee_Taste_Prediction.ipynb"
OLD = """Runs top to bottom. Sections 6 and 8 do nested cross-validation repeated five times over
three model families, so allow roughly 30–45 minutes on a laptop; everything before Section 6
completes in seconds."""
NEW = """Runs top to bottom. Sections 6 and 8 do nested cross-validation repeated five times over
three model families; on the laptop this was developed on that took about an hour, so allow
that much. Everything before Section 6 completes in seconds."""

for path in (NB, "src/build_notebook.py"):
    if path.endswith(".ipynb"):
        nb = nbformat.read(path, as_version=4)
        hits = [c for c in nb.cells if c.cell_type == "markdown" and OLD in c.source]
        if not hits:
            sys.exit(f"not found in {path}")
        for c in hits:
            c.source = c.source.replace(OLD, NEW)
        nbformat.write(nb, path)
    else:
        s = open(path, encoding="utf-8").read()
        if OLD not in s:
            sys.exit(f"not found in {path}")
        open(path, "w", encoding="utf-8").write(s.replace(OLD, NEW))
    print(f"patched {path}")
