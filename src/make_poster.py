"""
Build the conference poster as a PDF.

Follows the IEEE ICAD poster guidelines: 3 ft x 2 ft board, title in capitals about
1 inch high, smallest text no less than 3/8 inch, figure-led rather than text-heavy.
Rendered at true size (36 x 24 in) so it prints without rescaling.
"""
import json
import os
import re

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

W, H = 36 * inch, 24 * inch
MARGIN = 0.8 * inch
HEADER_H = 4.05 * inch      # must fit a 2-line 64pt title + authors + strap line
GUT = 0.5 * inch
NCOL = 4
COL_W = (W - 2 * MARGIN - (NCOL - 1) * GUT) / NCOL

TARGETS = ["Sour", "Bitter", "Sweet", "Fruit", "Citrus"]
R = json.load(open("results/results.json"))
CLF = pd.read_csv("results/classification.csv")
CEIL, SKILL, DEMO, FAM, RATE = (R["ceiling"], R["skill"], R["validation_demo"],
                                R["importance_family"], R["rate_regression"])

INK = colors.HexColor("#1a1a1a")
ACC = colors.HexColor("#8c1d1d")
BLUE = colors.HexColor("#1f4e79")
SOFT = colors.HexColor("#f4f1ec")
MUTE = colors.HexColor("#6b6b6b")


def g(t, m, c="roc_auc_mean"):
    return float(CLF[(CLF.target == t) & (CLF.model == m)][c].iloc[0])


def S(n, **kw):
    b = dict(fontName="Helvetica", fontSize=27, leading=33, textColor=INK,
             alignment=TA_JUSTIFY)
    b.update(kw)
    return ParagraphStyle(n, **b)


st_title = S("t", fontName="Helvetica-Bold", fontSize=62, leading=70, alignment=TA_CENTER,
             textColor=colors.white)
st_auth = S("a", fontSize=34, leading=40, alignment=TA_CENTER, textColor=colors.white)
st_sub = S("s", fontSize=27, leading=32, alignment=TA_CENTER,
           textColor=colors.HexColor("#e8ded4"))
st_h = S("h", fontName="Helvetica-Bold", fontSize=40, leading=44, textColor=ACC,
         alignment=TA_LEFT, spaceBefore=6, spaceAfter=10)
st_b = S("b", fontSize=27, leading=33)
st_bul = S("bu", fontSize=27, leading=33, leftIndent=26, firstLineIndent=-26)
st_cap = S("c", fontSize=22, leading=26, alignment=TA_CENTER, textColor=MUTE,
           spaceBefore=5, spaceAfter=12)
st_big = S("bg", fontName="Helvetica-Bold", fontSize=54, leading=58, alignment=TA_CENTER,
           textColor=ACC)
st_biglab = S("bl", fontSize=23, leading=27, alignment=TA_CENTER, textColor=MUTE)
st_cell = S("cl", fontSize=23, leading=27, alignment=TA_CENTER)
st_cellL = S("cll", fontSize=23, leading=27, alignment=TA_LEFT)
st_cellH = S("clh", fontName="Helvetica-Bold", fontSize=23, leading=27, alignment=TA_CENTER,
             textColor=colors.white)

F = []
_pending = []          # a heading waits here until the next block, so it never
                       # strands alone at the foot of a column


def head(t):
    _pending.append(Paragraph(t.upper(), st_h))


def _emit(flowables):
    """Attach any pending heading to the block that follows it."""
    if _pending:
        F.append(KeepTogether(_pending + flowables))
        _pending.clear()
    else:
        F.extend(flowables)


def _clean(t):
    """Tidy whitespace: no stray space before punctuation, no doubled spaces.

    The source strings are concatenated across lines, so a line break next to
    punctuation can otherwise leave " ," or "  :" in the rendered text.
    """
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,;:.!?])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    t = re.sub(r"\s+\)", ")", t)
    return t.strip()


def para(t):
    _emit([Paragraph(_clean(t), st_b), Spacer(1, 12)])


def bullets(items):
    out = []
    for i in items:
        out += [Paragraph(f"<font color='#8c1d1d'><b>&#9632;</b></font>&nbsp;&nbsp;{i}",
                          st_bul), Spacer(1, 9)]
    _emit(out[:2])          # keep the heading with the first bullet only
    F.extend(out[2:])
    F.append(Spacer(1, 6))


def fig(path, caption, w=0.93 * COL_W):
    from PIL import Image as PILImage
    iw, ih = PILImage.open(path).size
    _emit([Image(path, width=w, height=w * ih / iw), Paragraph(caption, st_cap)])


def table(rows, colw, hl_row=None):
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(str(c), st_cellH if i == 0 else
                               (st_cellL if j == 0 else st_cell))
                     for j, c in enumerate(r)])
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
        style.append(("BACKGROUND", (0, hl_row), (-1, hl_row), colors.HexColor("#f6e3e3")))
    t.setStyle(TableStyle(style))
    _emit([t, Spacer(1, 16)])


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
para("Sensory panels are the only reliable way to learn how a brewing decision will taste "
     ",  and they are slow, costly, and out of reach for most independent roasters and "
     "caf&eacute;s. <b>Can instrument readings stand in for one?</b> We predict what "
     "consumers taste from measurements a caf&eacute; can take in under a minute: TDS, "
     "extraction, pH, titratable acidity, temperature, dose and grind.")
para("And the question underneath it: <b>does acidity or brew temperature matter more?</b> "
     "Batali et al. (2020) found temperature has little sensory impact using ANOVA. We test "
     "it predictively, with every variable competing at once.")

head("The data")
para("<b>Consumer preference data for black coffee</b> ,  UC Davis Coffee Center, "
     "Dryad, CC0. A 3&times;3&times;3 factorial: 3 brew temperatures &times; 3 strengths "
     "&times; 3 extraction yields.")
statbar([("3,186", "tastings"), ("118", "consumers"), ("27", "conditions")])
para("<b>The design is bigger than it looks.</b> Nominally 27 predictor vectors ,  "
     "which would be a weak basis for learning. But each condition was brewed <b>six "
     "separate times</b> across 18 sessions, and a drip brewer never repeats itself "
     "exactly. That yields <b>162 distinct measured predictor vectors</b>. The six batches "
     "of one condition span 1.38&ndash;1.69% TDS.")

head("Signal, and its absence")
fig("figures/fig4_signal_compact.png",
    "Strength and titratable acidity track perceived sourness. Brew temperature is flat "
    "(bitterness behaves the same way).")
para("Chemistry shifts the <b>proportion</b> of consumers reporting an attribute from about "
     "20% to 60%. It never determines what one person will say.")
# (column break removed - natural flow across 4 columns)

# ============================================================ COLUMN 2
head("A trap in the splitter")
para("Grouping by brew condition is essential :  118 people taste each brew. But "
     "<font face='Courier'>GroupKFold</font> assigns groups in <b>sorted label order</b>. "
     "Our labels encode temperature first, so every fold received the three temperature "
     "variants of one (TDS, extraction) cell.")
para("Inside such a fold, strength and extraction are <b>constant</b> and only temperature "
     "varies ,  the one variable with no signal. Per-fold AUC collapses to 0.5 by "
     "construction, no matter how good the model is.")
demo = [["", "per fold", "pooled"],
        ["Sorted GroupKFold",
         f"{DEMO['Sour']['sorted_groupkfold_perfold_auc']:.3f}",
         f"{DEMO['Sour']['sorted_groupkfold_pooled_auc']:.3f}"],
        ["Shuffled GroupKFold",
         f"{DEMO['Sour']['shuffled_groupkfold_perfold_auc']:.3f}",
         f"{DEMO['Sour']['shuffled_groupkfold_pooled_auc']:.3f}"]]
table(demo, [COL_W * 0.46, COL_W * 0.27, COL_W * 0.27], hl_row=1)
para("<b>Identical predictions, scored two ways</b> (Sour). The 0.12 gap is pure "
     "fold-composition artefact. Fix: randomise the condition&rarr;fold assignment and "
     "score on <b>pooled out-of-fold</b> predictions.")

head("How well could anything do?")
para("Our features describe the cup, never the drinker. Two people disagree about the same "
     "coffee, so even a perfect model is wrong constantly ,  a hard ceiling, without "
     "which an AUC of 0.63 is uninterpretable. For a condition with true probability "
     "<i>p</i> over <i>n</i> tastings:")
F.append(Paragraph("Var(<i>r</i>) &nbsp;=&nbsp; Var(<i>p</i>) &nbsp;+&nbsp; "
                   "E[<i>p</i>(1&minus;<i>p</i>)/<i>n</i>]",
                   S("eq", fontSize=30, leading=36, alignment=TA_CENTER,
                     textColor=BLUE, spaceBefore=6, spaceAfter=14)))
para("Subtracting the binomial noise term recovers the <b>true</b> spread of brew quality. "
     "A method-of-moments beta then gives the AUC of an oracle that knows every <i>p</i>.")

head("Results")
fig("figures/fig7_model_comparison.png",
    "Models (bars) against the attainable ceiling (dotted).")
# (column break removed - natural flow across 4 columns)

# ============================================================ COLUMN 3
rows = [["", "best AUC", "ceiling", "% of signal"]]
for t in TARGETS:
    s = SKILL[t]
    pct = "n/a" if CEIL[t]["corrected_oracle_auc"] <= 0.5005 else \
        f"<b>{100*s['skill_fraction']:.0f}%</b>"
    rows.append([t, f"{s['best_auc']:.3f}", f"{CEIL[t]['corrected_oracle_auc']:.3f}", pct])
table(rows, [COL_W * 0.26, COL_W * 0.24, COL_W * 0.22, COL_W * 0.26])
para("<b>The models capture nearly all the available signal</b> :  the limit is consumer "
     "disagreement, not the model. All three learners finish within 0.02 AUC of each other, "
     "so extra capacity buys nothing. <b>Fruit is a negative result:</b> its spread is "
     f"indistinguishable from random (p = {CEIL['Fruit']['permutation_p']:.2f}) :  a "
     f"pipeline finding nothing is evidence it works.")

head("Acidity or temperature?")
fig("figures/fig8_family_importance.png",
    "Families permuted together, so collinear substitutes cannot mask an effect.")
para("<b>Strength and extraction dominate. Acidity contributes. Temperature contributes "
     "nothing</b> :  it hovers at zero and sometimes goes negative. An ANOVA result, "
     "confirmed predictively.")

head("What it is good for")
para("A caf&eacute; asks not whether <i>one</i> customer will call a cup sour, but what "
     "<b>fraction</b> will. Aggregating to the 162 batches, ridge regression predicts the "
     f"sourness rate at <b>R&sup2; = {RATE['Sour|Ridge']['r2']:.2f}</b> "
     f"({100*RATE['Sour|Ridge']['mae']:.1f} pp mean error) and bitterness at "
     f"<b>R&sup2; = {RATE['Bitter|Ridge']['r2']:.2f}</b> "
     f"({100*RATE['Bitter|Ridge']['mae']:.1f} pp).")
para("A <b>moderate</b> predictor: enough to <i>rank</i> recipes by expected sourness, not to "
     "quote an exact percentage. <b>Deployment:</b> a screening layer in caf&eacute; QC "
     ":  log the measurements, rank recipes in software, reserve panels for the "
     "shortlist. Always a population rate, never a verdict on one cup.")

head("Takeaways")
bullets([
    "Brew chemistry predicts taste, but only <b>weakly and only in aggregate</b>.",
    "Report performance <b>against a derived ceiling</b>, not in absolute terms.",
    "A balanced factorial design can <b>break a deterministic grouped splitter</b>.",
])


# ============================================================ build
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
    doc = BaseDocTemplate("poster/Coffee_Taste_Prediction_Poster.pdf", pagesize=(W, H),
                          leftMargin=MARGIN, rightMargin=MARGIN,
                          topMargin=MARGIN, bottomMargin=MARGIN,
                          title="Predicting Consumer-Perceived Taste Descriptors of "
                                "Drip-Brewed Coffee",
                          author="Santos, Sabarre, Franco")
    body_h = H - HEADER_H - MARGIN - 0.3 * inch
    frames = [Frame(MARGIN + i * (COL_W + GUT), MARGIN, COL_W, body_h,
                    leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
                    id=f"c{i}") for i in range(NCOL)]
    doc.addPageTemplates([PageTemplate("poster", frames, onPage=header)])
    doc.build(F)
    print("wrote poster/Coffee_Taste_Prediction_Poster.pdf")


if __name__ == "__main__":
    os.makedirs("poster", exist_ok=True)
    build()
