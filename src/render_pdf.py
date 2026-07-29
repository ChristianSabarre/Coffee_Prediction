"""Render PDF pages to PNG so the layout can be eyeballed."""
import sys

import fitz

src = sys.argv[1]
out = sys.argv[2]
zoom = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0

doc = fitz.open(src)
print(f"{src}: {doc.page_count} pages, "
      f"{doc[0].rect.width/72:.2f} x {doc[0].rect.height/72:.2f} in")
for i, page in enumerate(doc):
    page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(f"{out}_p{i+1}.png")
    print(f"  wrote {out}_p{i+1}.png")
