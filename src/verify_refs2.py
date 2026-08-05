"""Verify the two additional ML-methodology references before citing them."""
import json
import urllib.parse
import urllib.request

QUERIES = [
    "Cross-validation strategies for data with temporal spatial hierarchical or phylogenetic structure Roberts Ecography",
    "Cross-validation failure small sample sizes lead to large error bars Varoquaux NeuroImage",
    "The precision-recall plot is more informative than the ROC plot imbalanced datasets Saito Rehmsmeier",
]

for q in QUERIES:
    url = ("https://api.crossref.org/works?rows=1&select=title,author,container-title,"
           "volume,issue,page,DOI,issued&query.bibliographic=" + urllib.parse.quote(q))
    req = urllib.request.Request(url, headers={"User-Agent": "ref-check/1.0 (mailto:s@e.edu)"})
    d = json.load(urllib.request.urlopen(req, timeout=30))["message"]["items"][0]
    au = d.get("author", [])
    print("T:", d.get("title", [""])[0])
    print("A:", ", ".join(f"{a.get('given','')} {a.get('family','')}".strip() for a in au[:8]),
          "et al." if len(au) > 8 else "")
    print("J:", (d.get("container-title") or [""])[0], "| vol", d.get("volume"),
          "| no", d.get("issue"), "| pp", d.get("page"),
          "|", d.get("issued", {}).get("date-parts", [["?"]])[0][0])
    print("D:", d.get("DOI"), "\n")
