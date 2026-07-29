"""
Apply prose corrections to the EXECUTED notebook without touching cell outputs.

Rebuilding via build_notebook.py would discard the executed outputs, so text-only
fixes found after execution are applied here instead. Every replacement is exact
and asserted, so a silent miss is impossible.
"""
import sys

import nbformat

NB = "Coffee_Taste_Prediction.ipynb"

REPLACEMENTS = [
    ("""This is the deployable result. Sourness and bitterness rates are predicted with R² in a
useful range and mean absolute error of a few percentage points, from measurements a cafe
can take in under a minute with a refractometer and a pH meter.""",
     """This is the deployable result, and it deserves to be described precisely rather than
generously. Ridge explains about 41% of the between-batch variance in the sourness rate and
28% for bitterness, with mean absolute errors near 9 percentage points — from measurements a
cafe can take in under a minute. That is a **moderate** predictor, not a precise one: enough
to *rank* candidate recipes by expected sourness, not enough to quote an exact consumer
percentage."""),

    ("""For sour and bitter, permuting TDS and percent extraction costs an order of magnitude more
AUC than permuting all three temperature readings together. Temperature's importance hovers
around zero and is sometimes marginally negative — the signature of a variable the model
would be better off ignoring.""",
     """The ordering is identical for every descriptor that has signal at all: strength and
extraction first, recipe and dose second, acidity third, temperature last. For sourness,
permuting strength and extraction costs roughly six times as much AUC as permuting all three
temperature readings together; for bitterness the temperature family costs essentially
nothing, and for sweetness it is negative — the signature of a variable the model would be
better off ignoring. Acidity contributes consistently, and always more than temperature,
which is the direct answer to the question we set out to ask."""),

    ("""4. **Aggregated to batch level the task becomes practical.** Predicting the *fraction* of
   consumers reporting sour or bitter is accurate to a few percentage points.
5. **Fruit has no recoverable brew-level signal** (permutation p ≈ 0.29). Reported as a
   negative result.""",
     """4. **Aggregated to batch level the task becomes moderately practical.** Ridge predicts the
   *fraction* of consumers reporting sourness at R² ≈ 0.41 (≈9 pp mean absolute error) and
   bitterness at R² ≈ 0.28 — enough to rank recipes, not to quote exact percentages.
5. **Fruit has no recoverable brew-level signal** (permutation p ≈ 0.27). Reported as a
   negative result."""),
]

nb = nbformat.read(NB, as_version=4)
applied = 0
for old, new in REPLACEMENTS:
    hits = [c for c in nb.cells if c.cell_type == "markdown" and old in c.source]
    if not hits:
        print(f"NOT FOUND:\n---\n{old[:90]}...\n")
        continue
    for c in hits:
        c.source = c.source.replace(old, new)
    applied += 1

if applied != len(REPLACEMENTS):
    print(f"applied {applied}/{len(REPLACEMENTS)} - aborting, notebook untouched")
    sys.exit(1)

nbformat.write(nb, NB)
outs = sum(len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code")
print(f"applied {applied}/{len(REPLACEMENTS)} replacements; "
      f"{outs} code outputs preserved")
