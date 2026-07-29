# Predicting Consumer-Perceived Taste Descriptors of Drip-Brewed Coffee

Final project — **MACHINE_BTIS1_20253 – 2**
Arianne Renae Santos · Christian Sabarre · Jericho Franco

How much of what a person tastes in a cup of drip coffee can be recovered from measurements
an instrument can take in under a minute?

We predict five check-all-that-apply descriptors — **sour, bitter, sweet, fruit, citrus** —
from brew temperature, pH, titratable acidity, total dissolved solids, percent extraction,
dose, grind and brew mass, using 3,186 consumer tastings of 27 controlled brew conditions
from the UC Davis Coffee Center.

---

## Headline results

Pooled out-of-fold ROC-AUC under grouped cross-validation, against the ceiling implied by
consumer disagreement:

| Descriptor | Best AUC | Attainable ceiling | % of signal captured |
|---|---|---|---|
| Sour | 0.630 | 0.635 | 96% |
| Bitter | 0.601 | 0.610 | 92% |
| Sweet | 0.577 | 0.572 | 107% * |
| Citrus | 0.579 | 0.589 | 89% |
| Fruit | 0.502 | 0.528 | 6% — no real signal (perm. p = 0.27) |

<sub>* above 100% is not physically possible; the ceiling is a point estimate, so this means
the model matches the bound to within its estimation error.</sub>

Three things worth knowing about these numbers:

1. **An AUC of 0.63 is close to the maximum possible.** Our features describe the cup, never
   the drinker, and 118 consumers disagree about the same coffee. We derive that ceiling
   explicitly by removing binomial sampling noise from the between-condition variance. The
   models sit right against it — the limit is consumer disagreement, not the model.
2. **Strength and extraction dominate; brew temperature contributes essentially nothing.**
   This confirms, by predictive means, a result previously established by ANOVA
   (Batali et al., 2020). Logistic regression also matches or beats both the random forest
   and gradient boosting on every descriptor — when three learners of very different capacity
   agree this closely, the features are the constraint, not the model.
3. **Aggregated to batch level the method becomes practically useful, but only moderately so.**
   Ridge regression predicts the *fraction* of consumers reporting sourness at R² = 0.41
   (9.1 pp mean absolute error) and bitterness at R² = 0.28 (9.7 pp). Good enough to rank
   candidate recipes; not good enough to quote an exact consumer percentage.

## A methodological finding

`GroupKFold` assigns groups in sorted label order. With this balanced factorial design, that
packs the three temperature variants of one (TDS, extraction) cell into the same fold —
so strength and extraction are constant inside every test fold and only temperature varies.
Per-fold AUC then collapses to chance regardless of model quality:

| Sour | per fold | pooled |
|---|---|---|
| Sorted `GroupKFold` | 0.505 | 0.626 |
| Shuffled `GroupKFold` | 0.610 | 0.631 |

Both middle values come from **identical predictions**. The fix is to randomise the
condition→fold assignment and score on pooled out-of-fold predictions.

---

## Repository layout

```
Coffee_Taste_Prediction.ipynb   main analysis, runs top to bottom
data/                           dataset + original Dryad README
src/
  pipeline.py                   full experiment -> results/
  figures.py                    all figures -> figures/
  build_notebook.py             assembles the notebook
  make_paper.py                 IEEE paper PDF
  make_poster.py                poster PDF
  verify_refs.py                checks every citation against Crossref
  explore.py, explore2.py       initial data inspection; explore2 is what
                                uncovered the 162-batch structure
  diagnose.py, diagnose2.py     the two investigations that found the
                                fold-confounding bug and the variance
                                decomposition behind the ceiling
  show_results.py               prints every result table
  render_pdf.py                 PDF -> PNG, for checking layout
paper/                          IEEE conference paper (PDF)
poster/                         conference poster (PDF)
figures/                        generated figures
results/                        metrics as CSV/JSON
```

The `explore*` and `diagnose*` scripts are kept deliberately: they are the record of how
the two non-obvious findings in this project were actually arrived at.

## Reproducing

```bash
pip install -r requirements.txt
python src/pipeline.py      # ~30 min, writes results/
python src/figures.py       # writes figures/
python src/make_paper.py
python src/make_poster.py
```

Or open `Coffee_Taste_Prediction.ipynb` and run all cells — it re-derives everything
independently of `src/`. Every seed is fixed (`RNG = 42`); reruns reproduce the numbers above.

## Data

Cotter, Ristenpart & Guinard (2023), *Consumer preference data for black coffee*, Dryad,
[doi:10.25338/B8993H](https://doi.org/10.25338/B8993H). CC0 1.0 public domain, redistributed
here unmodified for reproducibility.

## AI tool usage

Disclosed in full in Section XI of the paper and Section 10 of the notebook. In short: AI
tools were used for code review and debugging, for suggesting the variance-decomposition
approach behind the ceiling estimate, for plotting code, and for copy-editing. They were not
used to generate, alter or fabricate any data or result. All analytical decisions are the
authors'.
