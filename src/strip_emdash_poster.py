"""Same per-occurrence em-dash removal, for the poster."""
import re
import sys

PATH = "src/make_poster.py"

MAP = {
    1:  ", ",     # will taste, and they are slow, costly
    2:  ", ",     # data for black coffee, UC Davis Coffee Center, Dryad, CC0
    3:  ", ",     # 27 predictor vectors, which would be a weak basis
    4:  ": ",     # condition is essential: 118 people taste each brew
    5:  ", ",     # only temperature varies, the one variable with no signal
    6:  ", ",     # wrong constantly, a hard ceiling, without which
    7:  "n/a",    # table cell: Fruit has no meaningful "% of signal"
    8:  ": ",     # available signal: the limit is consumer disagreement
    9:  ": ",     # (p = 0.27): a pipeline finding nothing is evidence
    10: ": ",     # contributes nothing: it hovers at zero
    11: ": ",     # screening layer in cafe QC: log the measurements
}

src = open(PATH, encoding="utf-8").read()
hits = list(re.finditer("&mdash;", src))
print(f"found {len(hits)} em-dashes")
if len(hits) != len(MAP):
    sys.exit(f"expected {len(MAP)}, found {len(hits)}")

out, prev = [], 0
for i, m in enumerate(hits, 1):
    out.append(src[prev:m.start()])
    out.append(MAP[i])
    prev = m.end()
out.append(src[prev:])
open(PATH, "w", encoding="utf-8").write("".join(out))
print("remaining:", len(re.findall("&mdash;", open(PATH, encoding="utf-8").read())))
