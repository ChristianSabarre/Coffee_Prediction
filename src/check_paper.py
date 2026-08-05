"""Final compliance check of the built PDF against the assignment spec."""
import re

import fitz

doc = fitz.open("paper/Coffee_Taste_Prediction_IEEE.pdf")
text = "\n".join(p.get_text() for p in doc)
flat = re.sub(r"\s+", " ", text)

SECTIONS = ["ABSTRACT", "INTRODUCTION", "RELATED WORK", "PURPOSE OF THE STUDY",
            "PROBLEM STATEMENT", "DATASET DESCRIPTION", "EXPLORATORY DATA ANALYSIS",
            "DATA PREPROCESSING", "METHODOLOGY", "RESULTS AND DISCUSSION", "CONCLUSION",
            "AI-TOOL USAGE DISCLAIMER", "REFERENCES"]

SPEC = {
    "dataset name": "Consumer preference data for black coffee",
    "publisher": "Dryad",
    "publication date": "16 Jan 2023",
    "dataset URL": "doi.org/10.25338/B8993H",
    "observations": "3,186",
    "n features": "48 columns",
    "target variable": "Sour 33.9%",
    "missing values": "84 missing entries",
    "class distribution": "prevalence is imbalanced",
    "feature distributions": "unimodal and well spread",
    "correlation": "correlate with",
    "categorical encoding": "No categorical encoding",
    "feature scaling": "standardised",
    "feature engineering": "Titratable acidity is derived",
    "outlier treatment": "No outliers are removed",
    "train/val/test split": "train/validation/test partitioning key",
    "general objective": "General objective",
    "specific objectives": "Specific objectives",
    "beneficiaries": "Beneficiaries",
    "practical significance": "Practical significance",
    "real system use": "Deployment",
    "future work": "Future work",
    "limitations": "Limitations",
}

print("=== required sections ===")
for s in SECTIONS:
    print(f"  {'OK ' if s in text.upper() else 'MISSING':8s} {s}")

print("\n=== spec checklist items ===")
missing = []
for label, needle in SPEC.items():
    hit = needle.lower() in flat.lower()
    if not hit:
        missing.append(label)
    print(f"  {'OK ' if hit else 'MISSING':8s} {label}")

print("\n=== citations ===")
cited = sorted({int(n) for n in re.findall(r"\[(\d{1,2})\]", flat)})
nrefs = len(re.findall(r"\n?\[\d{1,2}\]\s", text.split("REFERENCES")[-1]))
print(f"  in-text citation numbers: {cited}")
print(f"  reference entries       : {nrefs}")
gaps = [i for i in range(1, max(cited) + 1) if i not in cited]
print(f"  uncited references      : {gaps if gaps else 'none'}")

print("\n=== length ===")
print(f"  total pages: {doc.page_count}")
last = doc[doc.page_count - 1]
refs_start = None
for pno, page in enumerate(doc):
    if "REFERENCES" in page.get_text().upper():
        refs_start = pno + 1
        break
print(f"  references begin on page: {refs_start}")
print(f"  -> body occupies pages 1-{refs_start}")

print("\nVERDICT:", "all spec items present" if not missing else f"MISSING: {missing}")
