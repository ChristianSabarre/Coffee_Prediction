"""
Write the paper into the official IEEE conference template (.docx).

The template ships as ISO-Strict OOXML, which python-docx cannot open, so
strict_to_transitional.py rewrites the namespaces first. Everything after that
uses the template's own styles: Heading 1 numbers itself I, II, III, "figure
caption" numbers itself Fig. 1, "table head" numbers itself TABLE I, and
"references" numbers itself [1]. So headings, captions and citations are typed
without their numbers and Word supplies them.

    python simple/src/make_paper_docx.py
"""
import os
import re

import docx
import pandas as pd
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from strict_to_transitional import convert

SRC = "simple/conference-template-letter.docx"
TMP = "simple/paper/_template_transitional.docx"
OUT = "simple/paper/Coffee_Taste_Prediction_IEEE.docx"
COL_W = Inches(3.4)

RES = pd.read_csv("simple/results/results.csv")
RATE = pd.read_csv("simple/results/rate_model.csv", index_col=0)
SHAPF = pd.read_csv("simple/results/shap_by_family.csv", index_col=0)
SPLIT = pd.read_csv("simple/results/split.csv", index_col=0).iloc[:, 0]
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
PREV = {"Sour": .339, "Bitter": .315, "Sweet": .191, "Fruit": .158, "Citrus": .181}
LEARNERS = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def r(t, m, c):
    return float(RES[(RES.target == t) & (RES.model == m)][c].iloc[0])


def best(t):
    return max(r(t, m, "roc_auc") for m in LEARNERS)


# --------------------------------------------------------------- doc helpers
def set_cols(section, n, space=360):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(space))
    cols.set(qn("w:equalWidth"), "1")
    for c in cols.findall(qn("w:col")):
        cols.remove(c)


def heading_number_suffix_space(doc):
    """
    The Heading 1 numbering separates numeral from text with a tab stopped at
    10.8 pt. "VIII." is wider than that, so the tab collapses to nothing and the
    heading renders as "VIII.Methodology". Switching the suffix to a space gives
    every heading the same separator regardless of numeral width.
    """
    num = doc.part.numbering_part.element
    ids = {n.get(qn("w:numId")): n.find(qn("w:abstractNumId")).get(qn("w:val"))
           for n in num.findall(qn("w:num"))}
    target = ids.get("4")
    for an in num.findall(qn("w:abstractNum")):
        if an.get(qn("w:abstractNumId")) != target:
            continue
        for lvl in an.findall(qn("w:lvl")):
            if lvl.find(qn("w:suff")) is None:
                suff = OxmlElement("w:suff")
                suff.set(qn("w:val"), "space")
                fmt = lvl.find(qn("w:numFmt"))
                (fmt.addnext(suff) if fmt is not None else lvl.append(suff))


def clear_body(doc):
    body = doc.element.body
    for child in list(body):
        if not child.tag.endswith("}sectPr"):
            body.remove(child)


TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*)")


def runs(par, text):
    """Fill a paragraph, honouring **bold** and *italic*."""
    for piece in TOKEN.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            par.add_run(piece[2:-2]).bold = True
        elif piece.startswith("*") and piece.endswith("*"):
            par.add_run(piece[1:-1]).italic = True
        else:
            par.add_run(piece)
    return par


def P(doc, text, style="Body Text"):
    return runs(doc.add_paragraph(style=style), text)


def H1(doc, text):
    return doc.add_paragraph(text, style="Heading 1")


def H2(doc, text):
    return doc.add_paragraph(text, style="Heading 2")


def figure(doc, path, caption, width=COL_W):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(path, width=width)
    runs(doc.add_paragraph(style="figure caption"), caption)


def _edge(tc_or_tbl, tag, sz=8):
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "none")
        e.set(qn("w:sz"), "0")
        borders.append(e)
    return borders


def table(doc, head_text, rows, widths=None, font=7.5, footnote=None):
    """An IEEE table: caption above, rules top / under-header / bottom only."""
    runs(doc.add_paragraph(style="table head"), head_text)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.autofit = False

    tblPr = t._tbl.tblPr
    # Word only honours explicit column widths under a fixed layout
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    if widths:
        tw = OxmlElement("w:tblW")
        tw.set(qn("w:w"), str(int(sum(w.inches for w in widths) * 1440)))
        tw.set(qn("w:type"), "dxa")
        tblPr.append(tw)
    # trim the default 0.08 in side padding, which otherwise eats narrow columns
    cellmar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 10), ("left", 28), ("bottom", 10), ("right", 28)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), str(w))
        e.set(qn("w:type"), "dxa")
        cellmar.append(e)
    tblPr.append(cellmar)
    borders = OxmlElement("w:tblBorders")
    for side, sz in (("top", 8), ("bottom", 8), ("left", 0), ("right", 0),
                     ("insideH", 0), ("insideV", 0)):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single" if sz else "none")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:color"), "000000")
        borders.append(e)
    tblPr.append(borders)

    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = t.cell(i, j)
            if widths:
                c.width = widths[j]
            par = c.paragraphs[0]
            par.style = doc.styles["table copy"]
            par.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0 and i > 0
                             else WD_ALIGN_PARAGRAPH.CENTER)
            par.paragraph_format.space_before = Pt(1)
            par.paragraph_format.space_after = Pt(1)
            runs(par, str(cell))
            for rn in par.runs:
                rn.font.size = Pt(font)
                if i == 0:
                    rn.bold = True
            # rule under the header row
            if i == 0:
                tcPr = c._tc.get_or_add_tcPr()
                b = OxmlElement("w:tcBorders")
                e = OxmlElement("w:bottom")
                e.set(qn("w:val"), "single")
                e.set(qn("w:sz"), "6")
                e.set(qn("w:color"), "000000")
                b.append(e)
                tcPr.append(b)
    if footnote:
        runs(doc.add_paragraph(style="table footnote"), footnote)
    doc.add_paragraph()


# =============================================================== build
def build():
    os.makedirs("simple/paper", exist_ok=True)
    convert(SRC, TMP)
    doc = docx.Document(TMP)
    clear_body(doc)
    heading_number_suffix_space(doc)

    # ---- title block, single column ------------------------------------
    doc.add_paragraph("Predicting Consumer-Perceived Taste Descriptors of "
                      "Drip-Brewed Coffee from Physicochemical Brew Measurements",
                      style="paper title")
    a = doc.add_paragraph(style="Author")
    a.add_run("Arianne Renae Santos, Christian Sabarre, Jericho Franco\n")
    it = a.add_run("MACHINE_BTIS1_20253 – 2")
    it.italic = True

    doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(doc.sections[0], 1)
    set_cols(doc.sections[1], 2)

    # ---- abstract ------------------------------------------------------
    ab = doc.add_paragraph(style="Abstract")
    ab.add_run("Abstract—").italic = True
    ab.add_run(
        f"A trained sensory panel is the standard way to find out how a brewing decision "
        f"will taste. It is also slow, costly, and out of reach for most independent "
        f"roasters. Can a refractometer and a pH meter stand in? We put that question to "
        f"3,186 consumer tastings of 27 controlled drip-brew conditions published by the UC "
        f"Davis Coffee Center. Ten physicochemical variables go in: brew, pour and "
        f"90-second temperature, pH, titratable acidity, total dissolved solids, percent "
        f"extraction, dose, grind and brew mass. Five check-all-that-apply descriptors come "
        f"out, sour, bitter, sweet, fruit and citrus, each handled as its own binary "
        f"classifier. Training used 80% of the brew conditions; the other 20% were held "
        f"back and scored once. On those unseen brews sourness reached an ROC-AUC of "
        f"{best('Sour'):.3f} and bitterness {best('Bitter'):.3f}, against 0.500 for a "
        f"no-skill baseline. Fruit was not predictable at all. SHAP analysis put brew "
        f"strength and extraction well ahead of the rest, acidity in the middle, and brew "
        f"temperature last, which confirms by a predictive route a result previously "
        f"established by analysis of variance. Aggregated to the level of a physical brew, "
        f"the proportion of consumers reporting sourness is predicted with R² = "
        f"{RATE.loc['Sour','r2']:.2f}. That aggregate form, not the single-cup verdict, is "
        f"what a café can actually use.")
    kw = doc.add_paragraph(style="Keywords")
    kw.add_run("Keywords—").italic = True
    kw.add_run("sensory prediction, coffee brewing, check-all-that-apply, SHAP, "
               "explainable machine learning")

    # ---- I. Introduction ----------------------------------------------
    H1(doc, "Introduction")
    P(doc, "Order the same coffee at two branches of the same chain and it will not always "
           "taste the same. One cup is sharp and sour. The next is flat, or bitter. Since "
           "flavour is most of what separates one specialty coffee from another [1], "
           "knowing which brewing decisions produce which perceptions carries obvious "
           "commercial weight, and the industry has leaned on guidance such as the Coffee "
           "Brewing Control Chart [2] for decades.")
    P(doc, "Checking that guidance means running a sensory panel: slow, expensive, and "
           "dependent on trained assessors. A large roaster can absorb the cost. The "
           "independent cafés and small roasters who make up most of the market, here "
           "in the Philippines as much as anywhere, cannot convene a panel every time "
           "somebody wants to change a recipe. Brew strength, extraction yield, pH and "
           "titratable acidity, on the other hand, are all measurable on a counter with a "
           "refractometer and a pH meter. If those readings carry enough information about "
           "perceived taste, they could screen recipes cheaply and leave the panel to "
           "validate a shortlist.")
    P(doc, "Machine learning fits the problem for two reasons. The relationship between "
           "brew chemistry and perception is nonlinear, interactive, and noisy across "
           "individuals, which rules out a tidy closed-form description. And modern "
           "interpretation methods let us ask what a fitted model leans on instead of "
           "assuming it. The second reason matters here more than usual, because one claim "
           "sits at the centre of this study. Batali et al. [3] used analysis of variance "
           "to show that brew temperature, at fixed strength and extraction, barely moves "
           "the sensory profile. That is counterintuitive: brewing guidance specifies "
           "temperature to the degree. We re-examine the claim predictively, putting "
           "temperature into direct competition with acidity, strength and extraction "
           "inside a single model.")

    # ---- II. Related Work ----------------------------------------------
    H1(doc, "Related Work")
    P(doc, "The dataset comes out of a run of UC Davis Coffee Center studies. Frost et al. "
           "[1] used trained descriptive panels to map how strength, yield and roast shape "
           "sensory quality. Cotter et al. [4] then found that consumer preference is "
           "spread across a wide band of brew strengths and extraction yields rather than "
           "clustered at one optimum, and separated the panel into distinct preference "
           "segments. Guinard et al. [2] pulled the whole line of work into a revised "
           "Coffee Brewing Control Chart relating sensory properties and liking to "
           "strength, extraction and brew ratio.")
    P(doc, "Two of those studies bear directly on our variables. Batali et al. [3] varied "
           "brew temperature across 87, 90 and 93 °C while holding strength and "
           "extraction fixed, and saw little consequent change in sensory profile. A later "
           "paper [5] went after acidity specifically, reporting that titratable acidity "
           "tracks perceived sourness more closely than pH does. Ristenpart et al. [6] "
           "showed that the temperature of the beverage at the moment of drinking shifts "
           "preference. All of them work through inferential statistics: analysis of "
           "variance, correspondence analysis of check-all-that-apply (CATA) counts, "
           "hedonic scaling. CATA is a consumer characterisation method whose biases have "
           "been studied in their own right [7].")
    P(doc, "Machine learning reached this dataset only recently. Gunning et al. [8] "
           "predicted consumer liking from sensory attributes and found just-about-right "
           "acidity, flavour intensity and CATA sweetness to be the dominant drivers. "
           "Their predictors, though, are themselves consumer judgements. We run the arrow "
           "the other way, predicting the sensory descriptors from purely instrumental "
           "measurements, which is the formulation that bears on replacing a panel rather "
           "than summarising one.")

    # ---- III. Purpose ---------------------------------------------------
    H1(doc, "Purpose of the Study")
    P(doc, "**General objective.** To develop and evaluate machine learning models that "
           "predict the consumer-perceived taste profile of drip-brewed black coffee from "
           "objective brewing measurements, with particular attention to brew temperature "
           "and acidity.")
    P(doc, "**Specific objectives.** *(1)* To characterise, through exploratory analysis, "
           "the distributions of and relationships among the physicochemical variables and "
           "the reported taste descriptors. *(2)* To build one binary classifier per "
           "descriptor and evaluate it on a held-out set of brew conditions using a "
           "confusion matrix and the metrics derived from it. *(3)* To determine, using "
           "SHAP, which measurements drive each prediction, and in particular whether "
           "temperature or acidity contributes more. *(4)* To translate whatever comes out "
           "into a form a coffee business could act on.")

    # ---- IV. Problem ----------------------------------------------------
    H1(doc, "Problem Statement")
    P(doc, "A coffee producer cannot presently tell, without a panel, how a given set of "
           "brewing conditions will taste. Stated as a prediction task: given a brew's "
           "measurable properties, predict the probability that a consumer reports each of "
           "five taste attributes. We treat this as five independent binary problems rather "
           "than one multi-class problem, because a single cup can elicit several "
           "descriptors at once and the labels are not mutually exclusive.")
    P(doc, "**Beneficiaries.** Roasters and café operators get a cheap screening tool "
           "for recipe development. Quality-control teams get a link from instrument "
           "readings to expected flavour. Sensory researchers get an estimate of how much "
           "taste information brew chemistry actually encodes.")
    P(doc, "**Practical significance.** If routine measurements predict perceived sourness "
           "or bitterness with any reliability, recipes can be screened at a fraction of "
           "the cost of consumer testing, and human panels reserved for final validation.")

    # ---- V. Dataset -----------------------------------------------------
    H1(doc, "Dataset Description")
    table(doc, "Dataset Summary",
          [["Property", "Value"],
           ["Name", "Consumer preference data for black coffee"],
           ["Publisher", "Dryad Digital Repository (UC Davis Coffee Center)"],
           ["Authors / date", "Cotter, Ristenpart & Guinard; 16 January 2023"],
           ["URL", "https://doi.org/10.25338/B8993H (CC0 public domain)"],
           ["Observations", "3,186 tastings (118 consumers × 27 conditions)"],
           ["Features", "48 columns; 10 used as predictors"],
           ["Targets", "Sour 33.9%, Bitter 31.5%, Sweet 19.1%, Citrus 18.1%, Fruit 15.8%"]],
          widths=[Inches(0.85), Inches(2.45)])
    P(doc, "The data come from a 3×3×3 factorial experiment varying target brew "
           "temperature (87, 90, 93 °C), total dissolved solids (1.00, 1.25, 1.50%) "
           "and percent extraction (16, 20, 24%). Each row records one consumer's "
           "assessment of one served cup: design identifiers, physicochemical measurements, "
           "and consumer responses including 9-point hedonic liking, just-about-right "
           "ratings and 17 binary CATA descriptors. What makes it usable for our purpose is "
           "that instrumental chemistry and subjective taste labels are recorded on the "
           "same cups. It also derives from peer-reviewed work [4], [6], so the measurement "
           "protocol is documented rather than assumed.")

    # ---- VI. EDA --------------------------------------------------------
    H1(doc, "Exploratory Data Analysis")
    P(doc, "**Structure.** There are 3,186 tastings covering 27 target brew conditions. "
           "That undersells the design. Each condition was brewed six separate times across "
           "the 18 tasting sessions, and a drip brewer does not reproduce a target exactly, "
           "so grouping by condition and session recovers 162 physically distinct brews. "
           "The six batches of condition 87-1.5-24, nominally the same coffee, span 1.38 to "
           "1.69% TDS and 21.9 to 26.7% extraction.")
    P(doc, "**Missing values.** One column is incomplete. Titration pH has 84 missing "
           "entries out of 3,186, which the dataset documentation attributes to endpoints "
           "that were not recorded. It is a process check on the titration rather than a "
           "property of the coffee, and the quantity we actually need, the volume of NaOH "
           "consumed, is complete. So we drop the column instead of imputing a variable we "
           "do not use. Nothing else is missing, and there are no duplicate rows.")
    P(doc, "**Distributions and class balance.** Across the 162 brews the predictors are "
           "unimodal and well spread: brew temperature 77.6 to 86.7 °C, TDS 0.93 to "
           "2.29%, extraction 13.97 to 36.64%, pH 4.94 to 5.15, titratable acidity 3.9 to "
           "10.2 mL. Attribute prevalence is imbalanced but workable, running from 33.9% "
           "for sour down to 15.8% for fruit.")
    figure(doc, "simple/figures/fig2_signal.png",
           "Percentage of consumers reporting sourness for each of the 162 brews, against "
           "three measurements. Strength and titratable acidity track sourness. Brew "
           "temperature does not.")
    P(doc, "Fig. 1 answers the central question before any model is fitted. Total dissolved "
           "solids and titratable acidity correlate with perceived sourness at r ≈ 0.56 "
           "and 0.58, while brew temperature is flat at r = +0.03. Note the vertical scale. "
           "Even the strongest of those relationships only moves the proportion reporting "
           "sourness from roughly 20% to 60%, so chemistry shifts a population rate rather "
           "than determining any individual response. Dose and TDS are strongly related, as "
           "they must be, and the three temperature readings move together. That "
           "collinearity is why Section IX interprets the model with SHAP rather than with "
           "coefficients.")

    # ---- VII. Preprocessing ---------------------------------------------
    H1(doc, "Data Preprocessing")
    P(doc, "**Feature engineering.** Titratable acidity is derived as the difference "
           "between the final and initial burette readings, giving the volume of 0.1 M NaOH "
           "needed to bring 50 mL of coffee to pH 8.2. This reproduces the dataset's own "
           "recorded volume to floating-point precision, which is a useful check that we "
           "have read the columns correctly. We keep pH and titratable acidity both: pH "
           "measures acid strength and titratable acidity measures acid quantity, and the "
           "two are not interchangeable [5]. The final predictor set is ten measured "
           "variables in four families, namely temperature (brew, pour, 90 s), acidity (pH, "
           "titratable acidity), strength and extraction (TDS, percent extraction), and "
           "recipe (dose, grind, brew mass).")
    P(doc, "**Exclusions.** The Low/Medium/High design labels and the brewer program code "
           "are excluded. They encode the factorial cell directly, which would let a model "
           "look up a cell's mean response instead of learning chemistry, and they would "
           "not exist for a new brew anyway. Consumer identifiers are excluded because a "
           "model that knows who is tasting answers a different question. Liking, purchase "
           "intent and the just-about-right ratings are excluded as leakage, since they are "
           "recorded at the same moment as the CATA labels.")
    P(doc, "**Encoding, scaling and outliers.** No categorical encoding is required, since "
           "every retained predictor is a continuous instrument reading. Features are "
           "standardised for logistic regression, with the scaler fitted on the training "
           "split only, and left raw for the tree models, which are scale-invariant. We "
           "remove no outliers. The extreme brews are real coffees that were measured and "
           "served, and they sit at exactly the ends of the design space a deployed model "
           "would most need to cover.")
    P(doc, f"**Train and test split.** The data are split 80/20 by brew condition using "
           f"StratifiedGroupKFold, giving {int(SPLIT['train_rows']):,} training tastings "
           f"from {int(SPLIT['train_conditions'])} conditions and "
           f"{int(SPLIT['test_rows'])} test tastings from "
           f"{int(SPLIT['test_conditions'])} conditions, with zero overlap. Grouping is not "
           f"optional here. 118 consumers tasted each cup, so a plain random split would "
           f"place the same brew on both sides of the boundary and let the model memorise "
           f"that brew's average response instead of learning anything from chemistry. "
           f"Respecting the grouping variable is standard practice for hierarchically "
           f"structured data [10]. Stratification keeps the positive-class ratio steady "
           f"between the two sides.")

    # ---- VIII. Methodology ----------------------------------------------
    H1(doc, "Methodology")
    P(doc, "The workflow is deliberately plain, so that someone else can replicate it "
           "exactly. For each of the five descriptors we train four models on the 80% "
           "training split and evaluate them once on the held-out 20%.")
    P(doc, "**Models.** A no-skill baseline that always predicts the majority class, whose "
           "ROC-AUC is 0.500 by construction; L2-regularised logistic regression; a random "
           "forest [11]; and histogram gradient boosting. The three real learners all use "
           "balanced class weights, which reweights the loss without duplicating or "
           "discarding tastings. We prefer that to oversampling or synthetic minority "
           "generation, which would invent coffee that was never brewed. Everything is "
           "implemented in scikit-learn [12].")
    P(doc, "**Evaluation.** For every model we build a confusion matrix on the held-out "
           "brews at a 0.5 decision threshold, and report accuracy, balanced accuracy, "
           "precision, recall and F1 from it, alongside ROC-AUC. ROC-AUC leads because it "
           "needs no threshold and its baseline is 0.500 regardless of prevalence, which "
           "makes the five descriptors directly comparable. Accuracy is reported beside the "
           "no-information rate, since at prevalences of 16 to 34% it means very little on "
           "its own.")
    P(doc, "**Interpretation.** We use SHAP [14], the practical implementation of Shapley "
           "values from cooperative game theory [13], on the random forest. If the features "
           "are players cooperating to produce a prediction, SHAP asks how much credit each "
           "one deserves; averaging the absolute contributions then ranks the measurements. "
           "We prefer this to reading regression coefficients because our predictors are "
           "correlated, and because the tree models have no readable equation to read.")

    # ---- IX. Results -----------------------------------------------------
    H1(doc, "Results")
    auc_rows = [["Descriptor", "Prev.", "No skill", "Logistic reg.",
                 "Random forest", "Gradient boosting"]]
    for t in TARGETS:
        auc_rows.append([t, f"{PREV[t]:.2f}", "0.500",
                         f"{r(t,'Logistic Regression','roc_auc'):.3f}",
                         f"{r(t,'Random Forest','roc_auc'):.3f}",
                         f"{r(t,'Gradient Boosting','roc_auc'):.3f}"])
    table(doc, "ROC-AUC on the Held-Out 20%", auc_rows,
          widths=[Inches(.68), Inches(.42), Inches(.5), Inches(.6), Inches(.6),
                  Inches(.6)])

    cm_rows = [["Desc.", "TN", "FP", "FN", "TP", "Acc", "NIR", "BA", "Prec", "Rec", "F1"]]
    for t in TARGETS:
        m = "Logistic Regression"
        cm_rows.append([t, f"{int(r(t,m,'TN'))}", f"{int(r(t,m,'FP'))}",
                        f"{int(r(t,m,'FN'))}", f"{int(r(t,m,'TP'))}",
                        f"{r(t,m,'accuracy'):.2f}", f"{r(t,m,'baseline_accuracy'):.2f}",
                        f"{r(t,m,'balanced_accuracy'):.2f}", f"{r(t,m,'precision'):.2f}",
                        f"{r(t,m,'recall'):.2f}", f"{r(t,m,'f1'):.2f}"],)
    table(doc, "Confusion Matrix and Derived Metrics, Logistic Regression", cm_rows,
          widths=[Inches(.52)] + [Inches(.26)] * 4 + [Inches(.29)] * 6,
          font=6.6, footnote="NIR is the no-information rate, the accuracy of always "
                             "predicting the majority class. BA is balanced accuracy, "
                             "the mean of recall over both classes.")

    P(doc, f"Brew chemistry carries a real but modest signal. On brews the models had never "
           f"seen, ROC-AUC reaches {best('Sour'):.3f} for sourness and "
           f"{best('Bitter'):.3f} for bitterness, against a no-skill 0.500. Sweet and "
           f"citrus are weaker but still above chance. The three learners finish within "
           f"about 0.03 of one another, which points at the information in the "
           f"measurements as the binding constraint rather than the flexibility of the "
           f"model.")
    P(doc, "Fruit is not predictable at all. Every model sits at or below chance, and "
           "Table III shows this is not a tuning failure: the classifier recovers only 34 "
           "of 127 positive cases while raising 176 false alarms. We report it rather than "
           "quietly dropping the descriptor. A pipeline that correctly finds nothing where "
           "nothing exists is evidence that the pipeline works.")
    P(doc, "Accuracy falls below the no-information rate for every descriptor, which is the "
           "clearest illustration of why it cannot be the headline metric here. Negatives "
           "outnumber positives, so a model that pursues the minority class trades many "
           "true negatives for a few true positives, and accuracy counts both equally. The "
           "accuracy-maximising classifier for fruit is the constant “not fruit”, "
           "which scores 0.821 and is useless. Balanced accuracy, averaging recall over "
           "both classes, tells the same story as ROC-AUC.")
    P(doc, "One feature of Table III is worth explaining. Every consumer who tasted a given "
           "brew sees the same ten measurements, so within one condition a model "
           "necessarily outputs a single probability, and six test conditions admit only a "
           "handful of distinct confusion matrices. That is why all three learners return "
           "identical counts for sour: they flagged the same four of the six conditions. It "
           "follows from the experiment, where the unit of prediction is a brew and the "
           "unit of observation is a tasting, and it is a further reason to carry the "
           "comparison on ROC-AUC rather than on counts of correct rows.")

    figure(doc, "simple/figures/fig5_shap.png",
           "SHAP importance on the held-out brews. Bars are the mean absolute contribution "
           "of each measurement to the prediction, coloured by family.")
    fam_rows = [["Descriptor", "Strength / extraction", "Recipe", "Acidity", "Temp."]]
    for t in TARGETS:
        fam_rows.append([t] + [f"{SHAPF.loc[t, c]:.3f}" for c in
                               ["Strength/Extraction", "Recipe", "Acidity",
                                "Temperature"]])
    table(doc, "SHAP Importance Summed by Family", fam_rows,
          widths=[Inches(.68), Inches(.75), Inches(.55), Inches(.55), Inches(.5)])

    P(doc, "Strength and extraction dominate, and temperature contributes least. For sour, "
           "bitter and sweet, total dissolved solids is the single most influential "
           "measurement, with titratable acidity second for sour and bitter. The "
           "temperature family ranks last for sour, sweet and citrus, and third for bitter. "
           "This corroborates Batali et al. [3] by a different route: their conclusion came "
           "from analysis of variance on group means, ours from asking a model with every "
           "variable competing simultaneously which ones it relies on. The scope condition "
           "should be stated plainly, because it licenses no claim that temperature is "
           "irrelevant in general. Within 87 to 93 °C, at controlled strength and "
           "extraction, it adds little predictive information about these descriptors. That "
           "is all.")
    P(doc, "Fruit is the exception, with temperature ranking first, and that result should "
           "not be read as a finding. SHAP explains a model, not reality, and it distributes "
           "credit among features even when the model has learned nothing. Since the fruit "
           "classifier performs at chance, its explanation describes noise. The lesson is "
           "that an explanation only means something once the model has demonstrable "
           "predictive skill.")

    rate_rows = [["Descriptor", "R²", "Mean error (pp)"]]
    for t in TARGETS:
        rate_rows.append([t, f"{RATE.loc[t,'r2']:+.2f}", f"{RATE.loc[t,'mae_pp']:.1f}"])
    table(doc, "Predicting the Percentage of Consumers per Brew", rate_rows,
          widths=[Inches(.95), Inches(.6), Inches(.95)])
    P(doc, f"The useful form of the result is a percentage, not a verdict. No café "
           f"needs to know whether one particular customer will call a cup sour; it needs "
           f"to know what fraction will. Aggregating the 3,186 tastings to their 162 "
           f"physical brews and predicting that proportion with ridge regression, under "
           f"leave-one-condition-out validation, gives the figures in Table V. Sourness is "
           f"predicted with R² = {RATE.loc['Sour','r2']:.2f} and a mean error of "
           f"{RATE.loc['Sour','mae_pp']:.1f} percentage points. Call that a moderate "
           f"predictor: adequate for ranking candidate recipes by expected sourness, "
           f"inadequate for quoting an exact consumer percentage to anybody.")

    H2(doc, "Limitations")
    P(doc, "The experiment covers one medium-roast washed Honduran coffee, one commercial "
           "drip brewer and a predominantly college-age Californian panel, so nothing here "
           "should be assumed to transfer to espresso, to other origins, or to other "
           "populations. Only 27 brew conditions exist, so a single 80/20 split leaves six "
           "conditions in the test set and the estimates carry real uncertainty; repeated "
           "grouped cross-validation over all 27 conditions lands within 0.02 ROC-AUC of "
           "the held-out figures for every descriptor, which is reassuring without removing "
           "the limitation. And our predictors describe the cup, never the drinker, while "
           "118 consumers disagree about the same cup. That disagreement acts as "
           "irreducible label noise and bounds what any model of this kind can achieve "
           "[15]. It is the most likely explanation for the modest absolute scores.")

    # ---- X. Conclusion ---------------------------------------------------
    H1(doc, "Conclusion")
    P(doc, "Routine brew measurements carry a real but modest signal about perceived taste. "
           "On brews the models had never seen, ROC-AUC reaches 0.65 for sourness and 0.60 "
           "for bitterness against a no-skill 0.500, while fruit is not predictable at all. "
           "SHAP shows that strength and extraction drive the prediction, acidity "
           "contributes, and brew temperature contributes least, confirming an existing "
           "analysis-of-variance result by predictive means. Aggregated to the level of a "
           "physical brew, the percentage of consumers reporting sourness is predicted with "
           "R² = 0.41.")
    P(doc, "**Where this could sit in a real system.** The natural home for this model is a "
           "screening layer in a roastery or café quality-control workflow. A brewer "
           "logs TDS, extraction, pH and titratable acidity, readings many already take, "
           "and the model returns expected consumer response rates, so candidate recipes "
           "can be ranked in software and sensory panels reserved for validating a "
           "shortlist. Much as a property portal flags whether a listing's asking price is "
           "consistent with its attributes, the system flags whether a recipe's expected "
           "sensory profile matches its intent. The output should always be a population "
           "rate, never a verdict on a single cup.")
    P(doc, "**Future work.** The clearest direction is consumer covariates. This dataset "
           "already contains a two-segment preference clustering, and personalising beyond "
           "the population rate is where the remaining headroom lies. Extending across "
           "roast levels and origins may also make the aromatic descriptors predictable, "
           "since those plausibly depend on bean and roast rather than on brew.")

    # ---- XI. AI disclaimer ------------------------------------------------
    H1(doc, "AI-Tool Usage Disclaimer")
    P(doc, "In accordance with the course policy on AI-assisted work, we disclose that AI "
           "assistance was used substantially in this project: in writing and debugging the "
           "analysis code, in drafting and copy-editing this manuscript, and in suggesting "
           "analysis approaches. AI tools were not used to generate, alter or fabricate any "
           "data or result. Every figure and number reported here is computed by the "
           "accompanying notebook from the public Dryad dataset, and reproduces on a rerun "
           "with the fixed random seed. The authors directed the study, defined its scope "
           "and targets, reviewed every analytical decision, and are able to explain and "
           "defend any part of this work.")

    # ---- references --------------------------------------------------------
    doc.add_paragraph("References", style="Heading 5")
    REFS = [
        "S. C. Frost, W. D. Ristenpart, and J.-X. Guinard, “Effects of brew strength, "
        "brew yield, and roast on the sensory quality of drip brewed coffee,” Journal "
        "of Food Science, vol. 85, no. 8, pp. 2530–2543, 2020.",
        "J.-X. Guinard, S. Frost, M. Batali, A. Cotter, L. X. Lim, and W. D. Ristenpart, "
        "“A new Coffee Brewing Control Chart relating sensory properties and consumer "
        "liking to brew strength, extraction yield, and brew ratio,” Journal of Food "
        "Science, vol. 88, no. 5, pp. 2168–2177, 2023.",
        "M. E. Batali, W. D. Ristenpart, and J.-X. Guinard, “Brew temperature, at "
        "fixed brew strength and extraction, has little impact on the sensory profile of "
        "drip brew coffee,” Scientific Reports, vol. 10, Art. no. 16450, 2020.",
        "A. R. Cotter, M. E. Batali, W. D. Ristenpart, and J.-X. Guinard, “Consumer "
        "preferences for black coffee are spread over a wide range of brew strengths and "
        "extraction yields,” Journal of Food Science, vol. 86, no. 1, pp. "
        "194–205, 2021.",
        "M. E. Batali, A. R. Cotter, S. C. Frost, W. D. Ristenpart, and J.-X. Guinard, "
        "“Titratable acidity, perceived sourness, and liking of acidity in drip brewed "
        "coffee,” ACS Food Science & Technology, vol. 1, no. 4, pp. 559–569, "
        "2021.",
        "W. D. Ristenpart, A. R. Cotter, and J.-X. Guinard, “Impact of beverage "
        "temperature on consumer preferences for black coffee,” Scientific Reports, "
        "vol. 12, Art. no. 20621, 2022.",
        "G. Ares and S. R. Jaeger, “Check-all-that-apply questions: Influence of "
        "attribute order on sensory product characterization,” Food Quality and "
        "Preference, vol. 28, no. 1, pp. 141–153, 2013.",
        "M. Gunning, M. P. Serantes Laforgue, J.-X. Guinard, and I. Tagkopoulos, "
        "“AI-driven prediction of consumer liking of coffee from sensory data,” "
        "npj Science of Food, vol. 10, no. 1, 2026.",
        "A. R. Cotter, W. D. Ristenpart, and J.-X. Guinard, “Consumer preference data "
        "for black coffee,” Dryad Digital Repository, 2023. [Online]. Available: "
        "https://doi.org/10.25338/B8993H. [Accessed: Aug. 7, 2026].",
        "D. R. Roberts et al., “Cross-validation strategies for data with temporal, "
        "spatial, hierarchical, or phylogenetic structure,” Ecography, vol. 40, no. 8, "
        "pp. 913–929, 2017.",
        "L. Breiman, “Random forests,” Machine Learning, vol. 45, no. 1, pp. "
        "5–32, 2001.",
        "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” Journal "
        "of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.",
        "L. S. Shapley, “A value for n-person games,” in Contributions to the "
        "Theory of Games, vol. II, Princeton, NJ: Princeton Univ. Press, 1953, pp. "
        "307–318.",
        "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model "
        "predictions,” in Advances in Neural Information Processing Systems 30, 2017, "
        "pp. 4765–4774.",
        "B. Frénay and M. Verleysen, “Classification in the presence of label "
        "noise: A survey,” IEEE Transactions on Neural Networks and Learning Systems, "
        "vol. 25, no. 5, pp. 845–869, 2014.",
    ]
    for ref in REFS:
        doc.add_paragraph(ref, style="references")

    doc.core_properties.title = ("Predicting Consumer-Perceived Taste Descriptors of "
                                "Drip-Brewed Coffee")
    doc.core_properties.author = "Santos, Sabarre, Franco"
    doc.save(OUT)
    os.remove(TMP)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
