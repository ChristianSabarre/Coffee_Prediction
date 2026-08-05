"""
Remove every em-dash from the notebook, choosing punctuation per occurrence.

Applied to both the executed notebook (markdown cells only, so the cell outputs
are preserved) and to build_notebook.py, so a future rebuild stays identical.

The regex consumes the whitespace around the dash, because the source writes
them spaced (" - "), and each replacement carries its own trailing space.
"""
import re
import sys

import nbformat

DASH_RE = re.compile(r"[ \t]*—[ \t]*\n?[ \t]*|[ \t]*\n?[ \t]*—[ \t]*")

# occurrence -> replacement
REPL = {
    1: " (", 2: "), ", 3: ": ", 4: ": ", 5: ": ", 6: ", ", 7: ": ", 8: ": ",
    9: ", ", 10: ", ", 11: ", ", 12: ": ", 13: ": ", 14: ": ", 15: ": ", 16: ", ",
    17: ": ", 18: ", ", 19: ": ", 20: ": ", 21: ": ", 22: ": ", 23: ", ", 24: " (",
    25: "), ", 26: " (", 27: ") ", 28: ", ", 29: ", ", 30: ": ", 31: ", ", 32: " (",
    33: ") ", 34: ", ", 35: ": ", 36: "; ", 37: ", ", 38: ", ", 39: ", ", 40: ": ",
    41: ", ", 42: ": ", 43: ": ", 44: ", ", 45: ", ", 46: ", ", 47: " (", 48: "), ",
    49: ": ", 50: " (", 51: ") ",
}
N = len(REPL)


def rewrite(text, counter):
    """Replace each em-dash in `text`, continuing the global occurrence count."""
    out, prev = [], 0
    for m in re.finditer("—", text):
        # widen to swallow the surrounding whitespace
        a = m.start()
        while a > 0 and text[a - 1] in " \t":
            a -= 1
        b = m.end()
        while b < len(text) and text[b] in " \t":
            b += 1
        counter[0] += 1
        if counter[0] not in REPL:
            sys.exit(f"occurrence {counter[0]} not in map")
        out.append(text[prev:a])
        out.append(REPL[counter[0]])
        prev = b
    out.append(text[prev:])
    return "".join(out)


# ---------------------------------------------------------------- notebook
nb = nbformat.read("Coffee_Taste_Prediction.ipynb", as_version=4)
total = sum(c.source.count("—") for c in nb.cells if c.cell_type == "markdown")
if total != N:
    sys.exit(f"notebook has {total} em-dashes, map has {N}")

counter = [0]
for c in nb.cells:
    if c.cell_type == "markdown":
        c.source = rewrite(c.source, counter)
nbformat.write(nb, "Coffee_Taste_Prediction.ipynb")
left = sum(c.source.count("—") for c in nb.cells)
outs = sum(len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code")
print(f"notebook: replaced {counter[0]}, remaining {left}, outputs preserved {outs}")

# ---------------------------------------------------------------- generator
src = open("src/build_notebook.py", encoding="utf-8").read()
gen_total = src.count("—")
if gen_total != N:
    print(f"WARNING: build_notebook.py has {gen_total} em-dashes, expected {N}; "
          f"skipping it so the two do not diverge silently")
else:
    counter = [0]
    open("src/build_notebook.py", "w", encoding="utf-8").write(rewrite(src, counter))
    print(f"build_notebook.py: replaced {counter[0]}, remaining "
          f"{open('src/build_notebook.py', encoding='utf-8').read().count(chr(8212))}")
