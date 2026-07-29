"""How much taller is the poster content than the four columns can hold?"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("mp", "src/make_poster.py")
mp = importlib.util.module_from_spec(spec)
sys.modules["mp"] = mp
spec.loader.exec_module(mp)     # builds mp.F but __main__ guard skips build()

avail_w = mp.COL_W
body_h = mp.H - mp.HEADER_H - mp.MARGIN - 0.3 * 72
total = 0.0
for fl in mp.F:
    try:
        _, h = fl.wrap(avail_w, body_h)
    except Exception:
        h = 0
    total += h

cap = body_h * mp.NCOL
print(f"column width      : {avail_w/72:.2f} in")
print(f"column height     : {body_h/72:.2f} in")
print(f"columns           : {mp.NCOL}")
print(f"capacity          : {cap/72:.2f} in")
print(f"content height    : {total/72:.2f} in")
print(f"overflow          : {(total-cap)/72:+.2f} in "
      f"({100*total/cap:.1f}% of capacity)")
print(f"per-column surplus needed: {(total-cap)/mp.NCOL/72:+.2f} in")
