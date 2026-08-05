"""
Replace every em-dash in the paper with correct alternative punctuation.

A blind find-and-replace would produce comma splices and dangling clauses, so
each occurrence gets its own replacement, chosen from its context:
  " ("  / ") "   an appositive or list that reads best in parentheses
  ", "           an appositive or a clause a comma can carry
  ": "           a clause that explains or expands the one before it
  ". "           two independent clauses (next word is capitalised)

Occurrence 1 (Abstract) and 2 (Keywords) are deliberately left alone: the
em-dash after "Abstract" and "Keywords" is part of the official IEEE conference
template, not a stylistic choice, and removing it makes the paper look LESS like
the template rather than more.
"""
import re
import sys

PATH = "src/make_paper.py"
KEEP = {1, 5}          # occurrence 1 is "Abstract—", occurrence 5 is "Keywords—"

# index -> (replacement, capitalise_following_word)
MAP = {
    2:  (" (", False),   # descriptors (sour, bitter, ...
    3:  (") ", False),   # ... citrus) from brew temperature
    4:  (", ", False),   # nothing, a predictive confirmation
    6:  (", ", False),   # measurements, the formulation relevant to
    7:  (" (", False),   # properties (brew, pour and 90 s temperatures ...
    8:  ("), ", False),  # ... and brew mass), predict the probability
    9:  (", ", False),   # cups, the structure this task requires
    10: (". It ", False),  # . It derives from peer-reviewed work
    11: (", ", False),   # quantity we require, the volume of NaOH consumed,
    12: (", ", False),   # ... consumed, is complete
    13: (": ", False),   # 162 distinct measured vectors: 27 conditions
    14: (". ", True),    # along PC2. Temperature does change brew chemistry
    15: (" (", False),   # burette readings (the volume of 0.1 M NaOH ...
    16: ("), ", False),  # ... to pH 8.2), which reproduces the dataset's
    17: (": ", False),   # four families: temperature (brew, pour, 90 s)
    18: (", ", False),   # factorial cell directly, letting a model look up
    19: (", ", False),   # ... learning chemistry, and they are unavailable
    20: (": ", False),   # No outliers are removed: the extreme batches
    21: (", ", False),   # every descriptor, and the cause is not the model
    22: (", ", False),   # temperature varies, the one variable carrying
    23: (", ", False),   # ... no signal, so per-fold AUC is driven
    24: (", ", False),   # knows every p, an upper bound for any model
    25: ("; ", False),   # correction becomes unstable; for sweetness it
    26: (", ", False),   # capacity of the learner, a negative result
    27: (": ", False),   # and ours are: the three temperature readings
    28: (", ", False),   # sweetness it is negative, the signature of
    29: (": ", False),   # stated plainly: this licenses no claim
    30: (", ", False),   # nearly all of it, within 0.01 AUC of the maximum
    31: (", ", False),   # ... could achieve, so the limit is consumer
    32: (", ", False),   # titratable acidity, readings many already take
    33: (", ", False),   # ... already take, and the model returns
    34: (", ", False),   # matches its intent, always as a population rate
    35: (" (", False),   # code review (including diagnosing the fold-
    36: ("), ", False),  # ... no-skill baseline), for suggesting the
}

src = open(PATH, encoding="utf-8").read()
hits = list(re.finditer("&mdash;", src))
print(f"found {len(hits)} em-dashes")

unmapped = [i for i in range(1, len(hits) + 1) if i not in MAP and i not in KEEP]
if unmapped or len(hits) != len(MAP) + len(KEEP):
    sys.exit(f"map/source mismatch: unmapped={unmapped}, "
             f"expected {len(MAP) + len(KEEP)} got {len(hits)}")

out, prev = [], 0
for i, m in enumerate(hits, 1):
    out.append(src[prev:m.start()])
    if i in KEEP:
        out.append("&mdash;")
        prev = m.end()
        continue
    rep, cap = MAP[i]
    out.append(rep)
    prev = m.end()
    if cap:
        # skip the source's own string-concatenation whitespace, then upper-case
        tail = src[prev:]
        j = 0
        while j < len(tail) and (tail[j].isspace() or tail[j] in '"\''):
            j += 1
        out.append(tail[:j] + tail[j].upper())
        prev += j + 1
out.append(src[prev:])

open(PATH, "w", encoding="utf-8").write("".join(out))
left = len(re.findall("&mdash;", open(PATH, encoding="utf-8").read()))
print(f"done. em-dashes remaining: {left} (the two IEEE template markers)")
