# Predicting Coffee Taste from Brew Measurements

**MACHINE_BTIS1_20253 - 2** · Arianne Renae Santos, Christian Sabarre, Jericho Franco

A simplified, self-contained version of the study. One dataset, one train/test split,
one set of results, reproducible in about two minutes.

---

## The study in five lines

| | |
|---|---|
| **Input** | 10 measurements of a brewed cup: 3 temperatures, pH, titratable acidity, TDS, percent extraction, dose, grind, brew mass |
| **Output** | For each of 5 taste descriptors (sour, bitter, sweet, fruit, citrus), the probability a consumer reports it |
| **Data** | 3,186 consumer tastings of 27 controlled drip-brew conditions, UC Davis Coffee Center, public on Dryad |
| **Method** | 80/20 split by brew condition, 4 models per descriptor, confusion matrices, ROC-AUC, SHAP |
| **Result** | ROC-AUC 0.65 sour, 0.60 bitter, no-skill 0.500; fruit not predictable. Strength and extraction dominate; brew temperature contributes least |

## Files

```
simple/
  Coffee_Simple.ipynb                       the whole analysis, run top to bottom (~2 min)
  paper/Coffee_Taste_Prediction_IEEE.docx   the paper, in the official IEEE template
  paper/Coffee_Taste_Prediction_IEEE.pdf    the same paper, exported from Word
  poster/Coffee_Taste_Prediction_Poster.pdf the poster, 36 x 24 in, one page
  conference-template-letter.docx           the IEEE template the paper is built into
  data/cotter_dataset.csv                   the dataset (CC0, from Dryad)
  src/run_analysis.py                       the whole analysis as a single script
  src/make_paper_docx.py                    writes the paper into the IEEE template
  src/strict_to_transitional.py             makes the template readable by python-docx
  src/make_poster.py                        builds the poster PDF
  src/build_notebook.py                     builds the notebook
  src/docx2pdf.ps1                          exports the .docx to PDF through Word
  results/*.csv                             every number in the paper
  figures/*.png                             every figure in the paper
```

## Reproducing

```bash
pip install numpy pandas scikit-learn matplotlib seaborn shap reportlab pillow python-docx
```

Then, from the repository root:

```bash
python simple/src/run_analysis.py
```

That writes every CSV in `simple/results/` and every PNG in `simple/figures/`. To
rebuild the paper and the poster from those numbers:

```bash
PYTHONPATH=simple/src python simple/src/make_paper_docx.py && python simple/src/make_poster.py
```

The paper is written directly into the official IEEE conference template, so Word
supplies the section numerals, figure numbers, table numbers and reference numbers
itself. The template ships as ISO-Strict OOXML, which python-docx cannot open;
`strict_to_transitional.py` rewrites the namespaces first. To export the PDF (needs
Word on Windows):

```bash
powershell -File simple/src/docx2pdf.ps1 <abs-path-to.docx> <abs-path-to.pdf>
```

The notebook is independent and reproduces the same figures inline. Every random
seed is fixed at 42, so a rerun gives identical numbers.

## Headline results

Held-out 20 percent, 6 brew conditions the models never saw. ROC-AUC, no-skill = 0.500.

| Descriptor | Prevalence | Logistic reg. | Random forest | Gradient boosting |
|---|---|---|---|---|
| Sour   | 33.9% | 0.641 | 0.649 | 0.651 |
| Bitter | 31.5% | 0.575 | 0.599 | 0.584 |
| Sweet  | 19.1% | 0.563 | 0.571 | 0.578 |
| Citrus | 18.1% | 0.556 | 0.558 | 0.560 |
| Fruit  | 15.8% | 0.462 | 0.492 | 0.469 |

SHAP importance summed by measurement family:

| Descriptor | Strength / extraction | Recipe | Acidity | Temperature |
|---|---|---|---|---|
| Sour   | **0.051** | 0.045 | 0.039 | 0.014 |
| Bitter | **0.047** | 0.030 | 0.040 | 0.033 |
| Sweet  | **0.046** | 0.035 | 0.027 | 0.016 |
| Citrus | 0.029 | **0.053** | 0.028 | 0.017 |
| Fruit  | 0.020 | 0.025 | 0.010 | 0.028 |

Aggregated to the 162 physical brews, predicting the percentage of consumers who
report each flavour (ridge regression, leave-one-condition-out):

| Descriptor | R² | Mean error |
|---|---|---|
| Sour   | +0.41 | 9.1 pp |
| Bitter | +0.28 | 9.7 pp |
| Sweet  | +0.19 | 6.4 pp |
| Citrus | +0.15 | 7.2 pp |
| Fruit  | -0.01 | 7.3 pp |

## Three things worth knowing before reading the numbers

1. **The split is by brew condition, not by row.** 118 consumers tasted each cup. A
   plain random split would put the same brew on both sides and let the model memorise
   its average response instead of learning chemistry.
2. **Accuracy is below the no-information rate for every descriptor, and that is
   expected.** Every class is a minority class. A model that chases the minority
   trades many true negatives for a few true positives, and accuracy counts both
   equally. ROC-AUC and balanced accuracy are the metrics that mean something here.
3. **Fruit is reported even though it fails.** Every model sits at chance. We keep it
   in because a pipeline that correctly finds nothing where nothing exists is evidence
   that the pipeline works. Its SHAP plot is a useful warning: SHAP explains a model,
   not reality, so it still assigns importances to a model that learned nothing.

## Data

Cotter, A. R., Ristenpart, W. D., and Guinard, J.-X. (2023). *Consumer preference data
for black coffee.* Dryad Digital Repository. https://doi.org/10.25338/B8993H (CC0).

## AI-tool usage

AI assistance was used in writing and debugging the analysis code, in drafting and
copy-editing the manuscript, and in suggesting analysis approaches. It was not used to
generate, alter or fabricate any data or result. Every number here is computed by the
code in this folder from the public dataset and reproduces on a rerun.
