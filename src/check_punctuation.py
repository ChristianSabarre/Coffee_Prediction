"""Confirm the em-dash removal left no punctuation artifacts in the built PDFs."""
import re

import fitz

EMDASH = "‒–—―"

for name, path in [("paper", "paper/Coffee_Taste_Prediction_IEEE.pdf"),
                   ("poster", "poster/Coffee_Taste_Prediction_Poster.pdf")]:
    doc = fitz.open(path)
    raw = " ".join(p.get_text() for p in doc)
    flat = re.sub(r"[ \t]+", " ", raw)
    print(f"--- {name} ({doc.page_count} page{'s' if doc.page_count > 1 else ''}) ---")
    print(f"  em-dash (—)          : {raw.count(chr(8214-2))}")
    print(f"  en-dash (–), ranges  : {raw.count(chr(8211))}")
    print(f"  ' ,' space+comma     : {len(re.findall(' ,', flat))}")
    print(f"  ' :' space+colon     : {len(re.findall(' :', flat))}")
    print(f"  ' ;' space+semicolon : {len(re.findall(' ;', flat))}")
    print(f"  ' .' space+period    : {len(re.findall(' [.]', flat))}")
    print(f"  '( ' or ' )'         : {len(re.findall(r'\(  *| +\)', flat))}")
    for m in re.finditer(" [,;:.]", flat):
        print(f"      ...{flat[max(0, m.start()-45):m.end()+20]}...")
    print()
