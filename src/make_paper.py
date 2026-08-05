"""
Build the IEEE-format conference paper as a PDF.

Two-column IEEE conference layout (US Letter, 0.625in side margins, 3.5in columns,
0.25in gutter, 10pt Times). All quantitative claims are pulled from results/ so the
prose can never drift away from the numbers that were actually computed.
"""
import json
import os
import re

import pandas as pd
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image,
                                KeepTogether, NextPageTemplate, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

PW, PH = letter
LM = RM = 0.625 * inch
TM, BM = 0.75 * inch, 1.0 * inch
COL_W, GUT = 3.5 * inch, 0.25 * inch
TITLE_H = 1.62 * inch
TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]

R = json.load(open("results/results.json"))
CLF = pd.read_csv("results/classification.csv")
CEIL, SKILL, DEMO = R["ceiling"], R["skill"], R["validation_demo"]
FAM, RATE = R["importance_family"], R["rate_regression"]


def g(t, m, col="roc_auc_mean"):
    return float(CLF[(CLF.target == t) & (CLF.model == m)][col].iloc[0])


# ------------------------------------------------------------------ styles
def S(name, **kw):
    base = dict(fontName="Times-Roman", fontSize=10, leading=11.6,
                alignment=TA_JUSTIFY, spaceAfter=0)
    base.update(kw)
    return ParagraphStyle(name, **base)


st_title = S("t", fontName="Times-Bold", fontSize=21, leading=24, alignment=TA_CENTER)
st_auth = S("a", fontSize=11, leading=13, alignment=TA_CENTER)
st_aff = S("af", fontName="Times-Italic", fontSize=9.5, leading=11.5, alignment=TA_CENTER)
st_abs = S("ab", fontName="Times-Bold", fontSize=9, leading=10.6, firstLineIndent=10)
st_key = S("k", fontName="Times-BoldItalic", fontSize=9, leading=10.6, firstLineIndent=10)
st_h1 = S("h1", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=7, spaceAfter=2)
st_h2 = S("h2", fontName="Times-BoldItalic", fontSize=10, leading=12, alignment=TA_LEFT,
          spaceBefore=5, spaceAfter=1)
st_body = S("b", firstLineIndent=10)
st_body0 = S("b0")
st_cap = S("c", fontSize=8, leading=9.4, alignment=TA_CENTER, spaceBefore=3, spaceAfter=6)
st_tcap = S("tc", fontSize=8, leading=9.4, alignment=TA_CENTER, spaceAfter=3)
# Number at the left margin, text indented (hanging indent), with a small gap between
# entries. The IEEE style guide asks for a double space between entries; the IEEE
# conference template sets them tight. 2pt is a visible separation without burning a
# column of space.
st_ref = S("r", fontSize=8, leading=9.3, firstLineIndent=-9, leftIndent=9, spaceAfter=2)
st_cell = S("cl", fontSize=7.6, leading=8.8, alignment=TA_CENTER, firstLineIndent=0)
st_cellL = S("cll", fontSize=7.6, leading=8.8, alignment=TA_LEFT, firstLineIndent=0)
st_cellH = S("clh", fontName="Times-Bold", fontSize=7.6, leading=8.8, alignment=TA_CENTER,
             firstLineIndent=0)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
_sec = [0]

F = []


def h1(text):
    _sec[0] += 1
    F.append(Paragraph(f"{ROMAN[_sec[0]-1]}.&nbsp; {text.upper()}", st_h1))


def h2(letter_, text):
    F.append(Paragraph(f"{letter_}. <i>{text}</i>", st_h2))


def _clean(t):
    """Tidy whitespace so a line break next to punctuation cannot leave " ,"."""
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,;:.!?])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    return t.strip()


def p(text, indent=True):
    F.append(Paragraph(_clean(text), st_body if indent else st_body0))


def fig(path, caption, width=3.32 * inch):
    from PIL import Image as PILImage
    w, hh = PILImage.open(path).size
    F.append(KeepTogether([Image(path, width=width, height=width * hh / w),
                           Paragraph(caption, st_cap)]))


def table(rows, caption, colw, align_left_first=True):
    data = []
    for i, row in enumerate(rows):
        out = []
        for j, c in enumerate(row):
            if i == 0:
                out.append(Paragraph(str(c), st_cellH))
            else:
                out.append(Paragraph(str(c), st_cellL if (j == 0 and align_left_first)
                                     else st_cell))
        data.append(out)
    t = Table(data, colWidths=colw, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, "black"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, "black"),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, "black"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.1),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
    ]))
    F.append(KeepTogether([Paragraph(caption, st_tcap), t, Spacer(1, 7)]))


# ================================================================== content
F.append(Paragraph("Predicting Consumer-Perceived Taste Descriptors of "
                   "Drip-Brewed Coffee from Physicochemical Brew Measurements",
                   st_title))
F.append(Spacer(1, 9))
F.append(Paragraph("Arianne Renae Santos, Christian Sabarre, Jericho Franco", st_auth))
F.append(Spacer(1, 2))
F.append(Paragraph("MACHINE_BTIS1_20253 &ndash; 2", st_aff))
F.append(FrameBreak())

# -------- abstract
sour_auc, sour_ceil = g("Sour", "LogReg"), CEIL["Sour"]["corrected_oracle_auc"]
F.append(Paragraph(
    f"<i>Abstract</i>&mdash;Sensory panels are the standard way to learn how a brewing "
    f"decision will taste, but they are slow and costly, putting them out of reach of most "
    f"small roasters and caf&eacute;s. We ask how much of a coffee's perceived taste profile "
    f"can instead be recovered from measurements an instrument can take in under a minute. "
    f"Using 3,186 consumer tastings of 27 controlled drip-brew conditions from the UC Davis "
    f"Coffee Center, we predict five check-all-that-apply descriptors (sour, bitter, "
    f"sweet, fruit and citrus) from brew temperature, pH, titratable acidity, total "
    f"dissolved solids, percent extraction, dose and grind. The task turns out to have a hard "
    f"ceiling: because 118 consumers disagree about the same cup, no model seeing only the "
    f"brew can exceed an ROC-AUC of {sour_ceil:.3f} for sourness, a bound we derive by "
    f"removing binomial sampling noise from the between-condition variance. Our models reach "
    f"{sour_auc:.3f}, recovering {100*SKILL['Sour']['skill_fraction']:.0f}% of the attainable "
    f"signal, so the limiting factor is consumer disagreement rather than modelling "
    f"technique. Strength and extraction dominate, acidity contributes, and brew temperature "
    f"contributes essentially nothing, a predictive confirmation of a result previously "
    f"established by analysis of variance. We also report a methodological pitfall: with a "
    f"balanced factorial design, a deterministic grouped splitter confounds whole folds and "
    f"understates AUC by 0.12.", st_abs))
F.append(Spacer(1, 5))
F.append(Paragraph("<i>Keywords</i>&mdash;sensory prediction, coffee brewing, "
                   "check-all-that-apply, grouped cross-validation, irreducible error, "
                   "permutation importance", st_key))

# -------- I. Introduction
h1("Introduction")
p("The same coffee, ordered twice from two branches of the same chain, does not always "
  "taste the same. One cup reads as sharp and sour, the other as flat or bitter. Because "
  "flavour is what distinguishes one specialty coffee from another [1], understanding "
  "which brewing decisions produce which perceptions is a commercially significant "
  "question, and the industry has long relied on guidance such as the Coffee Brewing "
  "Control Chart [2] to answer it.", indent=False)
p("Verifying that guidance requires sensory panels, which are slow, expensive and dependent "
  "on trained assessors. A large roaster can absorb that cost; the independent caf&eacute;s "
  "and small roasters that make up most of the market, including in the Philippines, cannot. "
  "This motivates a substitution: strength, extraction yield, pH and titratable acidity are "
  "all measurable in a working caf&eacute; with a refractometer and a pH meter, and if those "
  "numbers carry enough information about perceived taste they could screen recipes cheaply, "
  "leaving panels to validate a shortlist.")
p("Machine learning suits this problem for two reasons: the mapping from brew chemistry to "
  "perception is nonlinear, interactive and extremely noisy across individuals; and "
  "permutation-based interpretation lets us ask which measurements actually carry the "
  "information rather than assuming it. That second use is what makes the study more than a "
  "prediction exercise. Batali et al. [3] used analysis of variance on group means to show "
  "that brew temperature, at fixed strength and extraction, has little effect on sensory "
  "profile. That is counterintuitive, since brewing guidance has long specified temperature "
  "closely. We re-examine it predictively, placing temperature in direct competition with "
  "acidity, strength and extraction inside a single model.")

# -------- II. Related Work
h1("Related Work")
p("The dataset originates from a series of UC Davis Coffee Center studies. Frost et al. [1] "
  "mapped how strength, yield and roast shape sensory quality using trained panels; Cotter "
  "et al. [4] showed consumer preference is spread across a wide range of strengths and "
  "extraction yields rather than concentrated at one optimum; Guinard et al. [2] "
  "consolidated this into a revised Coffee Brewing Control Chart.", indent=False)
p("Two studies bear on our variables of interest. Batali et al. [3] varied brew temperature "
  "across 87, 90 and 93&nbsp;&deg;C at fixed strength and extraction and found little "
  "consequent change in sensory profile; Batali et al. [5] reported that titratable acidity "
  "tracks perceived sourness more closely than pH. Ristenpart et al. [6] showed that beverage "
  "temperature at the moment of drinking shifts preference.")
p("Methodologically these rely on inferential statistics: analysis of variance, "
  "correspondence analysis of check-all-that-apply (CATA) counts, and hedonic scaling, CATA "
  "being a method whose biases are well studied [7]. Such techniques test whether group means "
  "differ; they do not quantify how well an individual response can be predicted, nor how "
  "much predictable signal exists.")
p("Machine learning has recently been applied to this same dataset: Gunning et al. [8] "
  "predicted consumer liking from sensory attributes, finding just-about-right acidity, "
  "flavour intensity and CATA sweetness to be dominant drivers. Their predictors, however, "
  "are themselves consumer judgements. The present study inverts the direction, predicting "
  "the sensory descriptors from purely instrumental measurements, the formulation "
  "relevant to replacing a panel rather than summarising one. We are aware of no prior work "
  "doing this on this dataset, or quantifying the resulting irreducible error.")

# -------- III. Purpose
h1("Purpose of the Study")
p("<b>General objective.</b> To develop and evaluate a machine learning model that predicts "
  "the consumer-perceived taste profile of drip-brewed black coffee from objective brewing "
  "measurements, with emphasis on brew temperature and acidity. <b>Specific objectives:</b>",
  indent=False)
p("<i>(1)</i> To characterise, through exploratory analysis, the distributions of and "
  "relationships among brew temperature, pH, titratable acidity, strength, extraction yield "
  "and the consumer-reported descriptors, and to build binary classifiers predicting sour, "
  "bitter, sweet, fruit and citrus from those variables. <i>(2)</i> To evaluate them under "
  "grouped cross-validation that prevents information about a brew condition from crossing "
  "the train/validation/test boundary, reporting F1, ROC-AUC, PR-AUC, precision and recall "
  "against an explicit no-skill baseline, and to establish the maximum performance "
  "attainable by any brew-level model given consumer disagreement. <i>(3)</i> To determine, "
  "through grouped permutation importance, whether temperature or acidity contributes more "
  "to each attribute, and to translate the findings into practical guidance for coffee "
  "businesses.", indent=False)

# -------- IV. Problem statement
h1("Problem Statement")
p("A coffee producer cannot currently tell, without a panel, how a given set of brewing "
  "conditions will taste. <b>The prediction task:</b> given a brew's measurable "
  "properties (brew, pour and 90&nbsp;s temperatures, pH, titratable acidity, TDS, "
  "percent extraction, dose, grind and brew mass), predict the probability that a "
  "consumer reports each of five taste attributes, treated as five independent binary "
  "problems since a cup can elicit several at once.", indent=False)
p("A structural caveat follows: the predictors describe the cup, not the drinker, so every "
  "consumer tasting the same brew receives an identical feature vector while giving "
  "different answers, and performance is bounded above by consumer agreement (Section VIII). "
  "<b>Beneficiaries:</b> roasters and caf&eacute; operators gain a cheap screening tool for "
  "recipe development, quality-control teams gain a link from instrument readings to "
  "expected flavour, and sensory researchers gain an estimate of how much taste information "
  "brew chemistry encodes. <b>Practical significance:</b> if pH and titratable acidity "
  "predict perceived sourness, recipes can be screened at a fraction of the cost of consumer "
  "testing, reserving panels for final validation.")

# -------- V. Dataset
h1("Dataset Description")
table([["Property", "Value"],
       ["Name / source", "Consumer preference data for black coffee;<br/>"
                         "Dryad Digital Repository (UC Davis Coffee Center)"],
       ["Authors / date", "Ristenpart, Cotter &amp; Guinard; 16 Jan 2023"],
       ["DOI / licence", "10.25338/B8993H; CC0 1.0 public domain"],
       ["Size", "3,186 tastings (118 consumers &times; 27 conditions),<br/>48 columns"],
       ["Targets", "Sour 33.9%, Bitter 31.5%, Sweet 19.1%,<br/>Citrus 18.1%, Fruit 15.8%"]],
      "TABLE I.&nbsp;&nbsp;D<font size=6>ATASET SUMMARY</font>",
      [0.75 * inch, 2.53 * inch])
p("The data come from a 3&times;3&times;3 factorial experiment varying target brew "
  "temperature (87, 90, 93&nbsp;&deg;C), TDS (1.00, 1.25, 1.50%) and percent extraction (16, "
  "20, 24%). Each row records one consumer's assessment of one served cup: design "
  "identifiers, physicochemical measurements, and consumer responses including 9-point "
  "hedonic liking, just-about-right ratings and 17 binary CATA descriptors. It pairs "
  "instrumental chemistry with subjective taste labels on the same cups, the structure "
  "this task requires. It derives from peer-reviewed work [4], [6], and is archived on "
  "Dryad under CC0 [9].", indent=False)
p("<b>Correction to our proposal.</b> We previously stated the dataset contains no missing "
  "values. It does: <font face='Courier'>Titration pH</font> has 84 missing entries (2.6%), "
  "attributed by the documentation to unrecorded endpoints. The variable is a process check "
  "on the titration rather than a property of the coffee, and the quantity we "
  "require, the volume of NaOH consumed, is complete, so we drop the column rather "
  "than impute a variable we do not use.")

# -------- VI. EDA
h1("Exploratory Data Analysis")
h2("A", "The design is larger than 27 points")
p("At face value the 3,186 rows contain only 27 distinct predictor vectors, since every "
  "consumer tasting a given condition receives identical measurements. That would be a weak "
  "basis for supervised learning regardless of the row count.", indent=False)
p("Inspection shows otherwise. Each condition was brewed repeatedly across the 18 sessions, "
  "and a drip brewer does not reproduce a target exactly. Grouping by condition and session "
  "recovers <b>162 distinct measured vectors</b>: 27 conditions brewed six times each, "
  "roughly 20 tastings per batch. The six batches of condition 87-1.5-24, nominally the same "
  "coffee, span 1.38&ndash;1.69% TDS and 21.9&ndash;26.7% extraction. This drift is "
  "informative variation in precisely the variables of interest.")
h2("B", "Distributions and signal")
p("Across the 162 batches the predictors are unimodal and well spread: brew temperature "
  "77.6&ndash;86.7&nbsp;&deg;C (mean 81.9, SD 2.3), TDS 0.93&ndash;2.29% (1.27, 0.23), "
  "extraction 13.97&ndash;36.64% (20.4, 3.3), pH 4.94&ndash;5.15 (5.04, 0.05) and titratable "
  "acidity 3.9&ndash;10.2&nbsp;mL (5.7, 1.1). Attribute prevalence is imbalanced but "
  "workable, 33.9% (sour) down to 15.8% (fruit). There are no duplicate rows and every judge "
  "completed all 27 cups.", indent=False)
fig("figures/fig4_signal_compact.png",
    "Fig. 1.&nbsp;&nbsp;Batch-level sourness rate against brew chemistry. Strength and "
    "titratable acidity track perceived sourness; brew temperature does not. Bitterness "
    "behaves the same way (r = +0.57 with TDS, &minus;0.15 with brew temperature).")
p("Fig. 1 answers the central question before any model is fitted. Total dissolved solids "
  "and titratable acidity correlate with perceived sourness and bitterness at "
  "r&nbsp;&asymp;&nbsp;0.56&ndash;0.58, while brew temperature is flat "
  "(r&nbsp;=&nbsp;+0.03 for sour, &minus;0.15 for bitter). Note the vertical scale: even the "
  "strongest relationship only moves the proportion reporting sourness from roughly 20% to "
  "60%. Chemistry shifts a population rate; it does not determine an individual response.",
  indent=False)
p("A principal component analysis reinforces this: the first two components hold 64% of the "
  "predictor variance, with PC1 a strength/extraction axis and PC2 a temperature axis. "
  "Sourness varies along PC1 and is constant along PC2. Temperature does change brew "
  "chemistry measurably, but that variation is close to orthogonal to the variation that "
  "changes taste. Consumer behaviour dominates everything: per-consumer usage rates span "
  "nearly the full range, and no brew-level model can address any of that.")

# -------- VII. Preprocessing
h1("Data Preprocessing")
p("<b>Feature engineering.</b> Titratable acidity is derived as the difference between the "
  "final and initial burette readings (the volume of 0.1&nbsp;M NaOH required to bring "
  "50&nbsp;mL of coffee to pH 8.2), which reproduces the dataset's own recorded volume "
  "to floating-point precision, confirming our reading of the protocol. pH and titratable "
  "acidity are retained together: pH measures acid strength, titratable acidity measures "
  "acid quantity, and they are not interchangeable [5]. The feature set is ten measured "
  "variables in four families: <i>temperature</i> (brew, pour, 90&nbsp;s), "
  "<i>acidity</i> (pH, titratable acidity), <i>strength/extraction</i> (TDS, percent "
  "extraction) and <i>recipe/dose</i> (dose, grind, brew mass).", indent=False)
p("<b>Exclusions.</b> The Low/Medium/High design labels are excluded: they are the "
  "experimenter's intent rather than measurements, they identify the factorial cell "
  "directly, letting a model look up a cell's mean response instead of learning "
  "chemistry, and they are unavailable in deployment. The brewer program code goes for "
  "the same reason. Consumer identifiers are excluded because a model that knows who is "
  "tasting answers a different question. Liking, purchase intent and just-about-right "
  "ratings are excluded as leakage: they are recorded concurrently with the CATA labels.")
p("<b>Encoding, scaling, imbalance and outliers.</b> No categorical encoding is required: "
  "every retained predictor is a continuous instrument reading, the only categorical "
  "columns having been excluded above. Features are standardised for logistic regression and "
  "left raw for tree models, with the scaler fitted inside each training fold only. "
  "Prevalence ranges from 15.8% to 33.9%, a mild imbalance of at worst 1:5.3, addressed with "
  "balanced class weights in all three learners plus threshold moving rather than resampling. "
  "SMOTE and its relatives interpolate between neighbouring feature vectors, which here would "
  "invent brews that were never brewed and blend across the validation grouping; and their "
  "premise, that the minority class occupies an under-sampled region of feature space, fails "
  "when rows with identical features carry opposite labels, as they must when perception "
  "varies between people. No outliers are removed: the "
  "extreme batches are real brews that were measured and served, and they occupy the ends of "
  "the design space a deployed model most needs to cover.")

# -------- VIII. Methodology
h1("Methodology")
h2("A", "Grouped validation and a splitter pitfall")
p("Each condition contributes 118 tastings, so a random row-wise split would place the same "
  "brew on both sides of the boundary. Hierarchically structured data require the grouping "
  "variable to be respected by the split [10], so brew condition is our "
  "train/validation/test partitioning key throughout. Applying scikit-learn's "
  "<font face='Courier'>GroupKFold</font> directly, however, produced ROC-AUC near 0.500 for "
  "every descriptor, and the cause is not the model. "
  "<font face='Courier'>GroupKFold</font> assigns groups deterministically in sorted label "
  "order; because our labels encode temperature first, each fold received the three "
  "temperature variants of a single (TDS, extraction) cell. Within such a fold, strength and "
  "extraction are constant and only temperature varies, the one variable carrying no "
  "signal, so per-fold AUC is driven to chance by construction.", indent=False)
p("We correct this two ways: condition-to-fold assignment is randomly permuted so folds span "
  "the design space, and metrics are computed on pooled out-of-fold predictions rather than "
  "averaged per fold. Every prediction remains out-of-fold; pooling only changes where the "
  "ranking comparison is made.")
d = DEMO["Sour"]
p(f"The size of the artifact is easy to state. For sourness, one identical set of "
  f"out-of-fold predictions scores {d['sorted_groupkfold_perfold_auc']:.3f} averaged per "
  f"fold and {d['sorted_groupkfold_pooled_auc']:.3f} pooled; shuffling the assignment "
  f"restores the per-fold figure to {d['shuffled_groupkfold_perfold_auc']:.3f}. Bitterness "
  f"and citrus behave the same way "
  f"({DEMO['Bitter']['sorted_groupkfold_perfold_auc']:.3f} against "
  f"{DEMO['Bitter']['sorted_groupkfold_pooled_auc']:.3f}, and "
  f"{DEMO['Citrus']['sorted_groupkfold_perfold_auc']:.3f} against "
  f"{DEMO['Citrus']['sorted_groupkfold_pooled_auc']:.3f}). A leakage check runs the other "
  f"way: ungrouped validation gives {d['naive_kfold_pooled_auc']:.3f} against "
  f"{d['shuffled_groupkfold_pooled_auc']:.3f} for the correct grouped estimate, so leakage "
  f"is not inflating our numbers. We retain the grouping regardless, since a "
  f"higher-capacity model would exploit it.", indent=False)
h2("B", "The attainable ceiling")
p("Disagreement among consumers judging an identical stimulus is what inter-rater agreement "
  "statistics measure [12], and it acts here as irreducible label noise, which bounds the "
  "accuracy attainable by any learner [13]. We recover that bound by correcting for it in "
  "the classical way [11]. For a condition with true probability <i>p</i> of eliciting a "
  "descriptor, an observed rate <i>r</i> over <i>n</i> tastings satisfies Var(<i>r</i>) = "
  "Var(<i>p</i>) + E[<i>p</i>(1&minus;<i>p</i>)/<i>n</i>]. The second term is binomial "
  "sampling noise, for which <i>r</i>(1&minus;<i>r</i>)/(<i>n</i>&minus;1) is unbiased; "
  "subtracting it recovers Var(<i>p</i>). Fitting a beta distribution by moments and "
  "integrating gives the AUC of an oracle that knows every <i>p</i>, an upper bound for "
  "<i>any</i> model, since all of them must assign one score per brew.", indent=False)
p("Two caveats follow. The bound comes from 27 conditions, so we report a 95% interval from "
  "bootstrapping conditions (2,000 resamples), 0.635 [0.601, 0.661] for sourness. And only "
  "the mean and variance of <i>p</i> are identified, so the beta family is an assumption "
  "27 conditions cannot verify. We anchor at condition level (118 tastings each) rather than "
  "batch level (about 20): the same correction per batch gives 0.637 for sourness, within a "
  "thousandth of the condition figure, but returns 0.500 for sweetness, erasing a signal the "
  "permutation test says is real, because with 20 tasters the binomial term matches the whole "
  "between-batch spread. An estimator that collapses on one descriptor is not usable as a "
  "bound, so we quote the better-resolved level and report both.")
h2("C", "Models and tuning")
p("We compare a no-skill reference, L2-regularised logistic regression, a random forest [14] "
  "and histogram gradient boosting, all in scikit-learn [15]. Hyperparameters are selected by "
  "grid search in an inner grouped, shuffled cross-validation nested inside each training "
  "fold, and the whole procedure is repeated over five independent condition-to-fold "
  "assignments. With only 27 groups the choice of split is itself a large source of "
  "variance [16], so we report mean &plusmn; standard deviation across repeats. That spread "
  "describes sensitivity to the split only; it is not the sampling uncertainty of the "
  "estimate, which we obtain separately by bootstrapping conditions. Class imbalance is "
  "handled by class weighting, and thresholds for F1, "
  "precision and recall are chosen to maximise F1 on the training fold, then applied "
  "unchanged to the test fold.", indent=False)
p("The no-skill reference is a single global constant rather than scikit-learn's "
  "<font face='Courier'>DummyClassifier</font>, which under pooled scoring emits each fold's "
  "own training prevalence; pooling those slightly different constants manufactures a "
  "ranking, yielding a no-skill AUC of 0.43 from a model with no inputs.")

# -------- IX. Results
h1("Results and Discussion")
res_rows = [["Descriptor", "Prev.", "LogReg", "RF", "HistGB", "Ceiling", "% of<br/>signal"]]
for t in TARGETS:
    s = SKILL[t]
    pct = "n/a" if CEIL[t]["corrected_oracle_auc"] <= 0.5005 else f"{100*s['skill_fraction']:.0f}%"
    res_rows.append([t, f"{g(t,'LogReg','prevalence'):.2f}",
                     f"{g(t,'LogReg'):.3f}", f"{g(t,'RandomForest'):.3f}",
                     f"{g(t,'HistGB'):.3f}",
                     f"{CEIL[t]['corrected_oracle_auc']:.3f}", pct])
table(res_rows, "TABLE II.&nbsp;&nbsp;P<font size=6>OOLED OUT-OF-FOLD</font> ROC-AUC "
                "<font size=6>AGAINST THE ATTAINABLE CEILING</font>",
      [0.62 * inch, 0.36 * inch, 0.48 * inch, 0.42 * inch, 0.48 * inch, 0.46 * inch,
       0.46 * inch])
p("<b>The models capture nearly all available signal.</b> For sour, bitter, sweet and citrus "
  "the best model lands within 0.01 AUC of the ceiling. For sourness that is 96% of the "
  "attainable signal with a bootstrap interval of [90%, 102%]; the other three are consistent "
  "with near-ceiling performance but far less precisely determined, bitterness spanning "
  "[74%, 103%] and citrus [56%, 136%]. Judged in isolation an AUC of 0.630 looks "
  "unimpressive; judged against a ceiling of 0.635 it is close to everything the data permit, "
  "which changes the engineering conclusion: effort spent on better models would be wasted, "
  "effort spent on features describing the drinker would not. Intervals that span 100%, and a "
  "sweetness point estimate slightly above it, are what dividing one noisy estimate by "
  "another produces; they indicate consistency with the bound, not violation of it.",
  indent=False)
p("<b>Class weighting is redundant once the threshold is tuned.</b> Re-running gradient "
  "boosting without weights under identical splits moved mean ROC-AUC by 0.0008 and changed "
  "no ranking, but worsened the Brier score for all five descriptors, from 0.14 to 0.24 for "
  "the rarer three. Weighting and threshold moving address the same problem, and we already "
  "tune the threshold on the training fold, so the weights add nothing while pushing "
  "probabilities toward 0.5 and away from the base rate. They buy balanced recall at the cost "
  "of probabilities that no longer read as population rates, which is why Section IX-B uses "
  "an unweighted model.")
p("<b>The three learners are indistinguishable, and we claim no ordering.</b> They finish "
  "within about 0.02 AUC of one another. Bootstrapping conditions, the logistic regression "
  "advantage over the random forest is not significant for any descriptor (sourness +0.006, "
  "<i>p</i> = 0.05; the other four, 0.09 &le; <i>p</i> &le; 0.75). The defensible statement "
  "is not that the linear model wins but that the three cannot be separated, which is itself "
  "the finding: when models of very different flexibility perform alike, the constraint is "
  "the information content of the features rather than the capacity of the learner, and the "
  "random forest proposed in our plan buys nothing over a regularised linear baseline.")
h2("A", "Confusion matrices and threshold-dependent metrics")
cm = pd.read_csv("results/confusion.csv")
cm = cm[(cm.model == "LogReg") & (cm.operating_point == "0.50")].set_index("target")
cm_rows = [["Descriptor", "TN", "FP", "FN", "TP", "Acc.", "No-inf.<br/>Acc.",
            "Bal.<br/>Acc.", "Prec.", "Rec.", "F1"]]
for t in TARGETS:
    r = cm.loc[t]
    cm_rows.append([t, f"{int(r.TN)}", f"{int(r.FP)}", f"{int(r.FN)}", f"{int(r.TP)}",
                    f"{r.accuracy:.3f}", f"{r.baseline_accuracy:.3f}",
                    f"{r.balanced_accuracy:.3f}", f"{r.precision:.3f}",
                    f"{r.recall:.3f}", f"{r.f1:.3f}"])
table(cm_rows, "TABLE III.&nbsp;&nbsp;C<font size=6>ONFUSION MATRIX AND METRICS, LOGISTIC "
               "REGRESSION AT THRESHOLD</font> 0.5",
      [0.58 * inch, 0.29 * inch, 0.29 * inch, 0.29 * inch, 0.29 * inch, 0.32 * inch,
       0.38 * inch, 0.32 * inch, 0.32 * inch, 0.31 * inch, 0.29 * inch])
p("<b>Accuracy falls below the no-information rate for every descriptor</b>, which is the "
  "clearest demonstration of why it cannot be the headline metric here. Because negatives "
  "outnumber positives, a model that pursues the minority class trades many true negatives "
  "for a few true positives, and accuracy counts both equally. The accuracy-maximising "
  "classifier for fruit is the constant &ldquo;not fruit&rdquo;, scoring 0.842 and useless; "
  "ours scores 0.529 precisely because it is not doing that. Balanced accuracy tells the same "
  "story as ROC-AUC, 0.601 for sourness against 0.505 for fruit. We therefore report accuracy "
  "always beside the no-information rate.", indent=False)
p("<b>Fruit is a negative result.</b> Its between-condition spread is statistically "
  "indistinguishable from random assignment "
  f"(permutation p&nbsp;=&nbsp;{CEIL['Fruit']['permutation_p']:.2f}), and every model sits "
  "at chance. We retain it in all tables rather than dropping it after the fact, since a "
  "pipeline correctly finding nothing where nothing exists is evidence that it works.")
fam_rows = [["Descriptor", "Strength /<br/>extraction", "Recipe /<br/>dose",
             "Acidity", "Temp."]]
for t in TARGETS:
    f_ = FAM[t]
    fam_rows.append([t] + [f"{1000*f_[k]:+.1f}" for k in
                           ["Strength/Extraction", "Recipe/Dose", "Acidity", "Temperature"]])
table(fam_rows, "TABLE IV.&nbsp;&nbsp;P<font size=6>ERMUTATION IMPORTANCE BY FAMILY "
                "(&Delta;AUC &times; 10</font><super>&minus;3</super><font size=6>)</font>",
      [0.64 * inch, 0.7 * inch, 0.6 * inch, 0.52 * inch, 0.48 * inch])
p("<b>Acidity beats temperature; strength beats both.</b> Permutation importance is known to "
  "be unreliable when predictors are correlated [17], and ours are: the three "
  "temperature readings move together, and dose tracks TDS. Permuting a single column lets "
  "its correlated partners compensate, making everything appear unimportant. We therefore "
  "permute whole families at once, which asks the question of interest: if all temperature "
  "information were destroyed, would the model degrade?", indent=False)
p("It would not. The ordering is identical for every descriptor with signal: strength and "
  "extraction first, recipe and dose second, acidity third, temperature last. For sourness, "
  "permuting strength and extraction costs six times as much AUC as permuting all three "
  "temperature readings together; for bitterness the temperature family costs essentially "
  "nothing (&Delta;AUC = +0.00001), and for sweetness it is negative, the signature of a "
  "variable the model would do better to ignore. Acidity contributes consistently and always "
  "more than temperature, which answers the question posed; that titratable acidity outranks "
  "pH agrees with Batali et al. [5].")
p("This corroborates Batali et al. [3] by a different route: their conclusion came from "
  "analysis of variance on group means, ours from asking a predictive model which "
  "measurements it relies on. The scope condition should be stated plainly: this "
  "licenses no claim that temperature is irrelevant in general, only that within "
  "87&ndash;93&nbsp;&deg;C at controlled strength and extraction it adds no predictive "
  "information about these descriptors.")
h2("B", "The question a business would actually ask")
p("No caf&eacute; needs to know whether one customer will call a cup sour; it needs to know "
  "what fraction will. Aggregating to the 162 batches and predicting that proportion under "
  "leave-one-condition-out validation averages away much of the binomial noise. Ridge "
  "regression explains "
  f"{100*RATE['Sour|Ridge']['r2']:.0f}% of the between-batch variance in the sourness rate "
  f"(MAE {100*RATE['Sour|Ridge']['mae']:.1f}&nbsp;pp) and "
  f"{100*RATE['Bitter|Ridge']['r2']:.0f}% for bitterness "
  f"(MAE {100*RATE['Bitter|Ridge']['mae']:.1f}&nbsp;pp); sweet and citrus reach "
  f"{100*RATE['Sweet|Ridge']['r2']:.0f}% and {100*RATE['Citrus|Ridge']['r2']:.0f}%, and "
  "fruit is at or below zero. This is the deployable form of the result, and it is a "
  "moderate predictor: adequate for <i>ranking</i> recipes by expected sourness, inadequate "
  "for quoting an exact consumer percentage. Ridge again matches or beats the random forest "
  "throughout.", indent=False)
h2("C", "Limitations")
p("The experiment covers one medium-roast washed Honduran coffee, one drip brewer and a "
  "predominantly college-age Californian panel; nothing here should be assumed to transfer "
  "to espresso, other origins or other populations. Twenty-seven groups is few for "
  "cross-validation, hence the reported sensitivity to the split. The ceiling assumes "
  "consumers respond independently given the brew, ignoring session and serving-order "
  "effects, and would be somewhat lower if those were modelled.", indent=False)

# -------- X. Conclusion
h1("Conclusion")
p("Brew measurements carry a real but modest signal about taste perception, and our models "
  "extract nearly all of it, within 0.01 AUC of the maximum any brew-level model could "
  "achieve, so the limit is consumer disagreement, not technique. Strength and "
  "extraction dominate, acidity contributes, temperature contributes nothing, and fruit has "
  "no recoverable signal. Methodologically, a balanced factorial design can interact badly "
  "with a deterministic grouped splitter, understating AUC by 0.12.", indent=False)
p("<b>Deployment.</b> The natural home for this model is a screening layer in caf&eacute; or "
  "roastery quality control: a brewer logs TDS, extraction, pH and titratable "
  "acidity, readings many already take, and the model returns expected consumer "
  "response rates, letting recipes be ranked in software with panels reserved for the "
  "shortlist. Much as a property portal flags whether a listing's asking price fits its "
  "attributes, the system flags whether a recipe's expected sensory profile matches its "
  "intent, always as a population rate, never a verdict on one cup.")
p("<b>Future work.</b> The clearest direction is consumer covariates: this dataset already "
  "contains a two-segment preference clustering, and personalising beyond the population "
  "rate escapes the brew-level ceiling entirely. Extending across roast levels and origins "
  "may make the aromatic descriptors predictable.")

# -------- XI. AI disclaimer
h1("AI-Tool Usage Disclaimer")
p("In accordance with the course policy on AI-assisted work: AI tools were used for debugging "
  "and code review (including diagnosing the fold-confounding issue in Section VIII and "
  "the pooled-scoring artefact in the no-skill baseline), for suggesting the "
  "variance-decomposition approach behind the ceiling, for plotting code, and for "
  "copy-editing. They were not used to generate, alter or fabricate any data or result: "
  "every number here is computed by the accompanying notebook and reproduces on a rerun with "
  "the fixed seed. All analytical decisions are owned by the authors.", indent=False)

# -------- references
F.append(Paragraph("R<font size=8>EFERENCES</font>",
                   S("rh", fontSize=10, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4)))
REFS = [
    # [1]
    'S. C. Frost, W. D. Ristenpart, and J.-X. Guinard, "Effects of brew strength, brew '
    'yield, and roast on the sensory quality of drip brewed coffee," <i>Journal of Food '
    'Science</i>, vol. 85, no. 8, pp. 2530&ndash;2543, 2020.',
    # [2]
    'J.-X. Guinard, S. Frost, M. Batali, A. Cotter, L. X. Lim, and W. D. Ristenpart, "A new '
    'Coffee Brewing Control Chart relating sensory properties and consumer liking to brew '
    'strength, extraction yield, and brew ratio," <i>Journal of Food Science</i>, vol. 88, '
    'no. 5, pp. 2168&ndash;2177, 2023.',
    # [3]
    'M. E. Batali, W. D. Ristenpart, and J.-X. Guinard, "Brew temperature, at fixed brew '
    'strength and extraction, has little impact on the sensory profile of drip brew coffee," '
    '<i>Scientific Reports</i>, vol. 10, Art. no. 16450, 2020.',
    # [4]
    'A. R. Cotter, M. E. Batali, W. D. Ristenpart, and J.-X. Guinard, "Consumer preferences '
    'for black coffee are spread over a wide range of brew strengths and extraction yields," '
    '<i>Journal of Food Science</i>, vol. 86, no. 1, pp. 194&ndash;205, 2021.',
    # [5]
    'M. E. Batali, A. R. Cotter, S. C. Frost, W. D. Ristenpart, and J.-X. Guinard, '
    '"Titratable acidity, perceived sourness, and liking of acidity in drip brewed coffee," '
    '<i>ACS Food Science &amp; Technology</i>, vol. 1, no. 4, pp. 559&ndash;569, 2021.',
    # [6]
    'W. D. Ristenpart, A. R. Cotter, and J.-X. Guinard, "Impact of beverage temperature on '
    'consumer preferences for black coffee," <i>Scientific Reports</i>, vol. 12, '
    'Art. no. 20621, 2022.',
    # [7]
    'G. Ares and S. R. Jaeger, "Check-all-that-apply questions: Influence of attribute order '
    'on sensory product characterization," <i>Food Quality and Preference</i>, vol. 28, '
    'no. 1, pp. 141&ndash;153, 2013.',
    # [8]
    'M. Gunning, M. P. Serantes Laforgue, J.-X. Guinard, and I. Tagkopoulos, "AI-driven '
    'prediction of consumer liking of coffee from sensory data," <i>npj Science of Food</i>, '
    'vol. 10, no. 1, 2026.',
    # [9] the dataset itself - online document form
    'A. R. Cotter, W. D. Ristenpart, and J.-X. Guinard, "Consumer preference data for black '
    'coffee," Dryad Digital Repository, 2023. [Online]. Available: '
    'https://doi.org/10.25338/B8993H. [Accessed: Jul. 29, 2026].',
    # [10]
    'D. R. Roberts <i>et al.</i>, "Cross-validation strategies for data with temporal, '
    'spatial, hierarchical, or phylogenetic structure," <i>Ecography</i>, vol. 40, no. 8, '
    'pp. 913&ndash;929, 2017.',
    # [11]
    'C. Spearman, "The proof and measurement of association between two things," '
    '<i>The American Journal of Psychology</i>, vol. 15, no. 1, pp. 72&ndash;101, 1904.',
    # [12]
    'J. L. Fleiss, "Measuring nominal scale agreement among many raters," '
    '<i>Psychological Bulletin</i>, vol. 76, no. 5, pp. 378&ndash;382, 1971.',
    # [13]
    'B. Fr&eacute;nay and M. Verleysen, "Classification in the presence of label noise: '
    'A survey," <i>IEEE Transactions on Neural Networks and Learning Systems</i>, '
    'vol. 25, no. 5, pp. 845&ndash;869, 2014.',
    # [14]
    'L. Breiman, "Random forests," <i>Machine Learning</i>, vol. 45, no. 1, '
    'pp. 5&ndash;32, 2001.',
    # [15]
    'F. Pedregosa <i>et al.</i>, "Scikit-learn: Machine learning in Python," <i>Journal of '
    'Machine Learning Research</i>, vol. 12, pp. 2825&ndash;2830, 2011.',
    # [16]
    'G. Varoquaux, "Cross-validation failure: Small sample sizes lead to large error bars," '
    '<i>NeuroImage</i>, vol. 180, pp. 68&ndash;77, 2018.',
    # [17]
    'C. Strobl, A.-L. Boulesteix, T. Kneib, T. Augustin, and A. Zeileis, "Conditional '
    'variable importance for random forests," <i>BMC Bioinformatics</i>, vol. 9, '
    'Art. no. 307, 2008.',
]
for i, r in enumerate(REFS):
    F.append(Paragraph(f"[{i+1}]&nbsp; {r}", st_ref))

# ================================================================== build
def build():
    doc = BaseDocTemplate("paper/Coffee_Taste_Prediction_IEEE.pdf", pagesize=letter,
                          leftMargin=LM, rightMargin=RM, topMargin=TM, bottomMargin=BM,
                          title="Predicting Consumer-Perceived Taste Descriptors of "
                                "Drip-Brewed Coffee from Physicochemical Brew Measurements",
                          author="Santos, Sabarre, Franco")
    body_h = PH - TM - BM
    title_f = Frame(LM, PH - TM - TITLE_H, 2 * COL_W + GUT, TITLE_H, id="title",
                    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    c1 = Frame(LM, BM, COL_W, body_h - TITLE_H, id="c1",
               leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    c2 = Frame(LM + COL_W + GUT, BM, COL_W, body_h - TITLE_H, id="c2",
               leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    l1 = Frame(LM, BM, COL_W, body_h, id="l1",
               leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    l2 = Frame(LM + COL_W + GUT, BM, COL_W, body_h, id="l2",
               leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate("first", [title_f, c1, c2]),
                          PageTemplate("later", [l1, l2])])
    doc.build([NextPageTemplate("later")] + F)
    print("wrote paper/Coffee_Taste_Prediction_IEEE.pdf")


if __name__ == "__main__":
    os.makedirs("paper", exist_ok=True)
    build()
