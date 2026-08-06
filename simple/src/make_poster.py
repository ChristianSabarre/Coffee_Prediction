"""
Build the conference poster as a PDF: 36 x 24 in, four columns, figure-led.

Simplified to match the analysis in simple/: one split, one set of results, and a
narrative that reads straight down each column without needing the paper.
"""
import os
import re

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

W, H = 36 * inch, 24 * inch
MARGIN = 0.8 * inch
HEADER_H = 4.05 * inch     # fits a 2-line 62pt title + authors + strap line
GUT = 0.5 * inch
NCOL = 4
COL_W = (W - 2 * MARGIN - (NCOL - 1) * GUT) / NCOL

TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
RES = pd.read_csv("simple/results/results.csv")
RATE = pd.read_csv("simple/results/rate_model.csv", index_col=0)
SHAPF = pd.read_csv("simple/results/shap_by_family.csv", index_col=0)
PREV = {"Sour": .339, "Bitter": .315, "Sweet": .191, "Fruit": .158, "Citrus": .181}

INK = colors.HexColor("#1a1a1a")
ACC = colors.HexColor("#8c1d1d")
BLUE = colors.HexColor("#1f4e79")
SOFT = colors.HexColor("#f4f1ec")
MUTE = colors.HexColor("#6b6b6b")


def g(t, m, c="roc_auc"):
    return float(RES[(RES.target == t) & (RES.model == m)][c].iloc[0])


def best(t):
    return max(g(t, m) for m in
               ["Logistic Regression", "Random Forest", "Gradient Boosting"])


def S(n, **kw):
    b = dict(fontName="Helvetica", fontSize=27, leading=33, textColor=INK,
             alignment=TA_JUSTIFY)
    b.update(kw)
    return ParagraphStyle(n, **b)


st_title = S("t", fontName="Helvetica-Bold", fontSize=62, leading=70,
             alignment=TA_CENTER, textColor=colors.white)
st_auth = S("a", fontSize=34, leading=40, alignment=TA_CENTER, textColor=colors.white)
st_sub = S("s", fontSize=27, leading=32, alignment=TA_CENTER,
           textColor=colors.HexColor("#e8ded4"))
st_h = S("h", fontName="Helvetica-Bold", fontSize=40, leading=44, textColor=ACC,
         alignment=TA_LEFT, spaceBefore=2, spaceAfter=6)
st_b = S("b", fontSize=27, leading=33)
st_bul = S("bu", fontSize=27, leading=33, leftIndent=26, firstLineIndent=-26)
st_cap = S("c", fontSize=22, leading=26, alignment=TA_CENTER, textColor=MUTE,
           spaceBefore=5, spaceAfter=12)
st_big = S("bg", fontName="Helvetica-Bold", fontSize=54, leading=58,
           alignment=TA_CENTER, textColor=ACC)
st_biglab = S("bl", fontSize=23, leading=27, alignment=TA_CENTER, textColor=MUTE)
st_cell = S("cl", fontSize=23, leading=27, alignment=TA_CENTER)
st_cellL = S("cll", fontSize=23, leading=27, alignment=TA_LEFT)
st_cellH = S("clh", fontName="Helvetica-Bold", fontSize=23, leading=27,
             alignment=TA_CENTER, textColor=colors.white)

F = []
_pending = []


def head(t):
    _pending.append(Paragraph(t.upper(), st_h))


def _emit(fl):
    if _pending:
        F.append(KeepTogether(_pending + fl))
        _pending.clear()
    else:
        F.extend(fl)


def _clean(t):
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,;:.!?])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    return re.sub(r"\s+\)", ")", t).strip()


def para(t):
    _emit([Paragraph(_clean(t), st_b), Spacer(1, 12)])


def bullets(items):
    out = []
    for i in items:
        out += [Paragraph(f"<font color='#8c1d1d'><b>&#9632;</b></font>&nbsp;&nbsp;{i}",
                          st_bul), Spacer(1, 9)]
    _emit(out[:2])
    F.extend(out[2:])
    F.append(Spacer(1, 6))


def fig(path, caption, w=0.95 * COL_W):
    from PIL import Image as PILImage
    iw, ih = PILImage.open(path).size
    _emit([Image(path, width=w, height=w * ih / iw), Paragraph(caption, st_cap)])


def table(rows, colw, hl_row=None, hl_col=None):
    data = [[Paragraph(str(c), st_cellH if i == 0 else
                       (st_cellL if j == 0 else st_cell))
             for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=colw, hAlign="CENTER")
    style = [("BACKGROUND", (0, 0), (-1, 0), BLUE),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
             ("GRID", (0, 0), (-1, -1), 0.8, colors.HexColor("#d8d2ca")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 7),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
             ("LEFTPADDING", (0, 0), (-1, -1), 8),
             ("RIGHTPADDING", (0, 0), (-1, -1), 8)]
    if hl_row:
        style.append(("BACKGROUND", (0, hl_row), (-1, hl_row),
                      colors.HexColor("#f6e3e3")))
    if hl_col:
        style.append(("BACKGROUND", (hl_col, 1), (hl_col, -1),
                      colors.HexColor("#f6e3e3")))
    t.setStyle(TableStyle(style))
    _emit([KeepTogether([t]), Spacer(1, 16)])


def statbar(items):
    cells = [[Paragraph(v, st_big) for v, _ in items],
             [Paragraph(l, st_biglab) for _, l in items]]
    t = Table(cells, colWidths=[COL_W / len(items)] * len(items), hAlign="CENTER")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), SOFT),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, 0), 14),
                           ("BOTTOMPADDING", (0, 1), (-1, 1), 14),
                           ("BOTTOMPADDING", (0, 0), (-1, 0), 0),
                           ("TOPPADDING", (0, 1), (-1, 1), 2)]))
    _emit([t, Spacer(1, 18)])


# ============================================================ COLUMN 1
head("The problem")
para("Finding out how a brewing decision will taste needs a <b>sensory panel</b>, which is "
     "slow, costly and out of reach for most independent roasters and caf&eacute;s. "
     "<b>Can instrument readings stand in for one?</b>")
statbar([("10", "measurements in"), ("5", "flavours out")])
para("<b>In:</b> ten numbers a caf&eacute; can measure in under a minute. Three "
     "temperatures, pH, titratable acidity, TDS, extraction, dose, grind, brew mass. "
     "<b>Out:</b> for sour, bitter, sweet, fruit and citrus, the probability a consumer "
     "reports it.")
para("Underneath sits a second question: <b>does acidity or brew temperature matter "
     "more?</b> Batali et al. (2020) found temperature has little sensory impact, using "
     "ANOVA. We test it predictively, every variable competing at once.")

head("The data")
para("<b>Consumer preference data for black coffee</b>, UC Davis Coffee Center, Dryad, "
     "CC0. A 3&times;3&times;3 factorial: 3 brew temperatures (87, 90, 93&nbsp;&deg;C) "
     "&times; 3 strengths &times; 3 extraction yields.")
statbar([("3,186", "tastings"), ("118", "consumers"), ("27", "conditions")])
para("<b>The design is bigger than it looks.</b> Each condition was brewed <b>six separate "
     "times</b> across 18 sessions, and a drip brewer never repeats itself exactly, giving "
     "<b>162 physically distinct brews</b>.")
para("Every descriptor is a <b>minority class</b>, 33.9% for sour down to 15.8% for fruit, "
     "so all models use balanced class weights.")

# ============================================================ COLUMN 2
head("Signal, and its absence")
fig("simple/figures/fig2_signal.png",
    "Each dot is one of the 162 brews. Strength and titratable acidity track perceived "
    "sourness; brew temperature is flat.")
para("<b>Chemistry shifts a population rate.</b> Even the strongest relationship only moves "
     "the proportion reporting sourness from about 20% to 60%. It never determines what one "
     "person will say.")

head("Method")
para("<b>80 / 20 split by brew condition.</b> A plain random split would leak: 118 people "
     "tasted each cup, so the same brew would land on both sides and the model could "
     "memorise its average response. <font face='Courier'>StratifiedGroupKFold</font> keeps "
     "every brew whole <i>and</i> the class ratio steady.")
table([["", "tastings", "conditions"],
       ["Train", "2,478", "21"],
       ["Test", "708", "6"],
       ["Overlap", "0", "0"]],
      [COL_W * 0.32, COL_W * 0.31, COL_W * 0.32], hl_row=3)
para("Four models per descriptor: a <b>baseline</b> that always says no, <b>logistic "
     "regression</b>, a <b>random forest</b> and <b>gradient boosting</b>, each scored once "
     "on the six held-out brews.")
para("<b>Why ROC-AUC leads.</b> It needs no threshold and its no-skill value is 0.500 at "
     "any prevalence, so all five descriptors are comparable.")
para("<b>What we left out.</b> The design labels and brewer program code name the factorial "
     "cell directly, so a model could look up its mean response instead of learning "
     "chemistry. Liking and the just-about-right ratings are leakage.")

# ============================================================ COLUMN 3
head("Results")
rows = [["", "prev.", "baseline", "best AUC"]]
for t in TARGETS:
    rows.append([t, f"{PREV[t]*100:.0f}%", "0.500",
                 f"<b>{best(t):.3f}</b>" if best(t) > .52 else f"{best(t):.3f}"])
table(rows, [COL_W * 0.26, COL_W * 0.20, COL_W * 0.25, COL_W * 0.26], hl_row=4)
para("<b>Sour reaches 0.65, bitter 0.60</b> on brews the models had never seen. All three "
     "learners finish within 0.03 of one another, so the limit is the information in the ten "
     "measurements, not the model. <b>Fruit is a negative result:</b> every model sits at "
     "chance, and a pipeline that finds nothing where nothing exists is evidence it works.")
fig("simple/figures/fig3_confusion.png",
    "Confusion matrices on the held-out 20%. Sour: 191 of 234 caught, at the cost of 281 "
    "false alarms.")
para("<b>Accuracy falls below the no-information rate for every descriptor</b>, as "
     "expected: chasing a minority class trades many true negatives for a few true "
     "positives. The accuracy-maximising model for fruit is the constant &ldquo;not "
     "fruit&rdquo;: 0.821, and useless.")

# ============================================================ COLUMN 4
head("Acidity or temperature?")
para("<b>SHAP</b> asks how much each measurement contributes to each prediction. Summed by "
     "family, on the held-out brews:")
frows = [["", "Str/Extr", "Recipe", "Acid", "Temp"]]
for t in TARGETS:
    frows.append([t] + [f"{SHAPF.loc[t, c]:.3f}" for c in
                        ["Strength/Extraction", "Recipe", "Acidity", "Temperature"]])
table(frows, [COL_W * 0.22, COL_W * 0.21, COL_W * 0.20, COL_W * 0.17, COL_W * 0.17],
      hl_col=4)
para("<b>Strength and extraction dominate. Acidity contributes. Temperature contributes "
     "least</b>, ranking last for sour, sweet and citrus. An ANOVA result, confirmed by a "
     "completely different route. Scope: within 87 to 93&nbsp;&deg;C, at controlled strength "
     "and extraction.")
para("<b>Fruit is the exception, and it is a warning.</b> Temperature ranks first there, but "
     "that model performs at chance, so SHAP is faithfully explaining a model that learned "
     "nothing. <b>SHAP explains a model, not reality.</b>")

head("What it is good for")
para("A caf&eacute; asks not whether <i>one</i> customer will call a cup sour, but what "
     "<b>fraction</b> will. Aggregating to the 162 brews, ridge regression predicts that "
     "percentage, leave-one-condition-out:")
table([["", "R&sup2;", "mean error"]] +
      [[t, f"{RATE.loc[t,'r2']:+.2f}", f"{RATE.loc[t,'mae_pp']:.1f} pp"] for t in TARGETS],
      [COL_W * 0.32, COL_W * 0.28, COL_W * 0.35], hl_row=1)
para("Enough to <i>rank</i> recipes by expected sourness, not to quote an exact percentage. "
     "<b>Deployment:</b> a screening layer in caf&eacute; QC. Log the measurements, rank "
     "recipes in software, reserve panels for the shortlist.")

head("Takeaways")
bullets([
    "Brew chemistry predicts taste <b>weakly, and only in aggregate</b>.",
    "<b>Split by brew, not by row</b>, or the model just memorises.",
    "Explain a model only <b>after</b> it has shown skill.",
])


def header(canv, doc):
    canv.saveState()
    canv.setFillColor(colors.HexColor("#5a1414"))
    canv.rect(0, H - HEADER_H, W, HEADER_H, stroke=0, fill=1)
    canv.setFillColor(ACC)
    canv.rect(0, H - HEADER_H, W, 0.14 * inch, stroke=0, fill=1)
    canv.restoreState()
    f = Frame(MARGIN, H - HEADER_H + 0.3 * inch, W - 2 * MARGIN, HEADER_H - 0.55 * inch,
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f.addFromList([
        Paragraph("PREDICTING CONSUMER-PERCEIVED TASTE DESCRIPTORS OF DRIP-BREWED "
                  "COFFEE FROM PHYSICOCHEMICAL BREW MEASUREMENTS", st_title),
        Spacer(1, 12),
        Paragraph("Arianne Renae Santos&nbsp;&nbsp;&middot;&nbsp;&nbsp;Christian "
                  "Sabarre&nbsp;&nbsp;&middot;&nbsp;&nbsp;Jericho Franco", st_auth),
        Paragraph("MACHINE_BTIS1_20253 &ndash; 2&nbsp;&nbsp;&middot;&nbsp;&nbsp;"
                  "Data: UC Davis Coffee Center via Dryad (doi:10.25338/B8993H)"
                  "&nbsp;&nbsp;&middot;&nbsp;&nbsp;Code: github.com/ChristianSabarre/"
                  "Coffee_Prediction", st_sub),
    ], canv)


def build():
    os.makedirs("simple/poster", exist_ok=True)
    doc = BaseDocTemplate("simple/poster/Coffee_Taste_Prediction_Poster.pdf",
                          pagesize=(W, H), leftMargin=MARGIN, rightMargin=MARGIN,
                          topMargin=MARGIN, bottomMargin=MARGIN,
                          title="Predicting Consumer-Perceived Taste Descriptors of "
                                "Drip-Brewed Coffee",
                          author="Santos, Sabarre, Franco")
    body_h = H - HEADER_H - MARGIN
    frames = [Frame(MARGIN + i * (COL_W + GUT), MARGIN, COL_W, body_h,
                    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
                    id=f"c{i}") for i in range(NCOL)]
    doc.addPageTemplates([PageTemplate("poster", frames, onPage=header)])
    doc.build(F)
    print("wrote simple/poster/Coffee_Taste_Prediction_Poster.pdf")


if __name__ == "__main__":
    build()
