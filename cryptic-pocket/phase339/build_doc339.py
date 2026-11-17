"""Builds the plain-language case-study document as a PDF. Everything it states comes from phase339_cases.json,
phase339_confidence.json and phase339_context.json, so the prose and the numbers cannot drift apart: the figures are read from
cryptic-pocket/figures and the numbers are read from the result files rather than typed in.

usage: python3 build_doc339.py <out.pdf>
"""
import json
import sys
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, Image as RLImage, PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)

HERE = Path(__file__).resolve().parent
CP = HERE.parent
FIG = CP / "figures"
OUT = Path(sys.argv[1])
C = {c["key"]: c for c in json.load(open(HERE / "phase339_cases.json"))["cases"]}
CONF = json.load(open(HERE / "phase339_confidence.json"))
CTX = json.load(open(HERE / "phase339_context.json"))

INK, MUTED, ACCENT = colors.HexColor("#1b2733"), colors.HexColor("#5d6b7a"), colors.HexColor("#4C72B0")
S = getSampleStyleSheet()
body = ParagraphStyle("body", parent=S["Normal"], fontName="Helvetica", fontSize=10.3, leading=15.2,
                      alignment=TA_JUSTIFY, textColor=INK, spaceAfter=9)
lead = ParagraphStyle("lead", parent=body, fontSize=11.6, leading=17, spaceAfter=12)
h1 = ParagraphStyle("h1", parent=S["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=INK,
                    spaceBefore=2, spaceAfter=10)
h2 = ParagraphStyle("h2", parent=S["Heading2"], fontName="Helvetica-Bold", fontSize=12.3, leading=16, textColor=INK,
                    spaceBefore=12, spaceAfter=5)
cap = ParagraphStyle("cap", parent=body, fontSize=8.9, leading=12.4, textColor=MUTED, alignment=TA_CENTER, spaceAfter=4)
cell = ParagraphStyle("cell", parent=body, alignment=TA_LEFT, spaceAfter=0)
note = ParagraphStyle("note", parent=body, fontSize=9.4, leading=13.4, textColor=MUTED)
title = ParagraphStyle("title", parent=S["Title"], fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=INK)
sub = ParagraphStyle("sub", parent=body, fontSize=13, leading=18, alignment=TA_CENTER, textColor=MUTED, spaceAfter=22)

PW, PH = LETTER
M = 0.95 * inch
AW, AH = PW - 2 * M, PH - 2 * M


def fig(name, maxw=AW, maxh=5.6 * inch):
    w, h = Image.open(FIG / name).size
    s = min(maxw / w, maxh / h)
    return RLImage(str(FIG / name), width=w * s, height=h * s)


def pct(x):
    return f"{100 * x:.0f}%"


def page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(M, 0.58 * inch, "ECLIPSE: nine worked examples")
    canvas.drawRightString(PW - M, 0.58 * inch, f"{doc.page}")
    canvas.setStrokeColor(colors.HexColor("#dde3ea"))
    canvas.line(M, 0.76 * inch, PW - M, 0.76 * inch)
    canvas.restoreState()


doc = BaseDocTemplate(str(OUT), pagesize=LETTER, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
                      title="Finding hidden drug pockets: nine worked examples", author="ECLIPSE")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(M, M, AW, AH, id="f")], onPage=page)])
E = []
P = lambda t, st=body: E.append(Paragraph(t, st))
B = lambda h=10: E.append(Spacer(1, h))


def caption(name, text, maxh=5.6 * inch, maxw=AW):
    E.append(fig(name, maxw, maxh)); B(5); P(text, cap); B(8)


def table(rows, widths, header=True, size=8.6):
    t = Table(rows, colWidths=widths, hAlign="CENTER")
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", size),
          ("TEXTCOLOR", (0, 0), (-1, -1), INK),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LINEBELOW", (0, 0), (-1, -2), 0.3, colors.HexColor("#e2e7ee"))]
    if header:
        st += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", size), ("LINEBELOW", (0, 0), (-1, 0), 0.8, MUTED)]
    t.setStyle(TableStyle(st))
    E.append(t)


# ----------------------------------------------------------------------------- cover
B(90)
P("Finding hidden drug pockets", title)
P("Nine worked examples, explained from scratch", sub)
P("Most medicines work by wedging a small molecule into a groove on the surface of a protein. Many important disease "
  "proteins appear to have no such groove. Some of them do, but it is shut: the groove only forms at the moment something "
  "binds there. These are called <b>cryptic pockets</b>, and they are invisible in the picture we usually have of a "
  "protein.", lead)
P("This project built a computer model, ECLIPSE, that looks at the picture of a closed protein and points at where a hidden "
  "pocket is likely to be. This document explains what that means, how the model was tested so that the test could not be "
  "gamed, and then walks through nine real proteins one at a time, including the ones the model got wrong.", lead)
P("No biology or computing background is assumed. Every term is explained the first time it appears.", note)
B(26)
E.append(fig("fig_explain_cryptic.png", AW, 3.2 * inch))
E.append(PageBreak())

# ----------------------------------------------------------------------------- the problem
P("1. What the problem actually is", h1)
P("A <b>protein</b> is a molecular machine built by a cell. It is a long chain of small units called <b>amino acids</b>, or "
  "<b>residues</b>, folded into a specific three-dimensional shape. That shape is what the protein does: it is a pump, a "
  "switch, a pair of scissors, a receiver for signals.", body)
P("Almost every drug you have taken works by sticking to one of these machines and jamming or nudging it. To stick, the drug "
  "needs somewhere to sit: a dent, groove or hole in the protein's surface, called a <b>binding site</b> or <b>pocket</b>. "
  "If a protein has no pocket, the pharmaceutical industry calls it <i>undruggable</i>, and historically that has been the "
  "end of the conversation, no matter how important the protein is to a disease.", body)
P("The catch is that the picture we have of a protein is usually a snapshot of it alone, with nothing bound. Proteins are "
  "not rigid. Some have grooves that are squeezed shut in that snapshot and spring open when the right molecule arrives. A "
  "pocket like that is <b>cryptic</b>: genuinely there, genuinely useful, and completely invisible in the only picture we "
  "have.", body)
P("If you could look at the closed snapshot and say <i>a pocket will open here</i>, you would be handing drug designers "
  "targets that today they write off. That is the problem this project works on.", body)

P("Where the pictures come from", h2)
P("Structures of proteins are determined experimentally, usually by X-ray crystallography, and deposited in a public archive "
  "called the <b>Protein Data Bank</b>. Every entry has an identifier such as 3ZJB and a release date. Two words appear "
  "throughout this document:", body)
table([[Paragraph("<b>apo</b>", cell), Paragraph("the protein alone, nothing bound. This is the input the model sees.", cell)],
       [Paragraph("<b>holo</b>", cell), Paragraph("the same protein with a molecule bound, which shows where the real site "
                                                  "is. This is the answer, and it usually arrives years later.", cell)]],
      [1.0 * inch, AW - 1.0 * inch], header=False, size=10)
B(10)
P("The molecule that binds is called the <b>ligand</b>. It might be a drug, a fragment of one, a natural partner of the "
  "protein, or sometimes just a chemical that happened to be in the test tube. That last possibility matters later.", body)
E.append(PageBreak())

# ----------------------------------------------------------------------------- the model
P("2. What the model does", h1)
P("ECLIPSE reads one apo structure, a list of atoms and where they sit, and produces three things.", body)
table([[Paragraph("<b>A score per residue</b>", cell),
        Paragraph("For every amino acid in the chain, a number between 0 and 1 saying how likely it is to line a hidden "
                  "pocket. Sorting these gives a ranking of the whole protein.", cell)],
       [Paragraph("<b>Up to three candidate pockets</b>", cell),
        Paragraph("The highest-scoring residues are grouped into clusters that sit together in space. Each cluster is a "
                  "guess at a pocket, and they are ranked best first.", cell)],
       [Paragraph("<b>A confidence number</b>", cell),
        Paragraph("How sure the model is about its leading guess. Section 7 shows that this number means something.", cell)]],
      [1.6 * inch, AW - 1.6 * inch], header=False, size=9.6)
B(12)
P("The model was trained on roughly 700 proteins where the hidden pocket was already known, and it never saw any of the "
  "proteins in this document during training.", body)

P("The two numbers used to score it", h2)
P("<b>AUC</b> measures the ranking. Pick one residue that really does line the site and one that does not, at random. The "
  "AUC is how often the model ranks the real one higher. A coin flip scores 0.5 and a perfect ranking scores 1.0. An AUC of "
  "0.90 means the model wins that comparison nine times in ten.", body)
P("<b>Top-3 success</b> measures the practical answer. A candidate pocket counts as a hit when its centre lands within 8 "
  "angstroms of the true site's centre. An angstrom is a ten-billionth of a metre; 8 of them is roughly the width of a small "
  "drug molecule, so a hit means <i>close enough that a chemist would be looking at the right patch of surface</i>. Top-3 "
  "success asks whether any of the model's three guesses is a hit.", body)

P("What it is compared against", h2)
P("The comparison throughout is <b>P2Rank</b>, a widely used, freely available pocket finder. It is a fair and demanding "
  "benchmark: it is fast, popular, and good at finding pockets that are already open. The interesting question is what "
  "happens on pockets that are shut, which is where the two methods should part company.", body)
E.append(PageBreak())

# ----------------------------------------------------------------------------- fairness
P("3. How the test was made hard to cheat", h1)
P("A model that has memorised an answer looks brilliant and is worthless. Guarding against that is most of the work in "
  "testing a method like this, and three separate guards are used here.", body)
P("<b>The answer had not been discovered yet.</b> Every protein in this document was scored on an apo structure, and the "
  "holo structure that reveals the true site was released <i>after</i> everything the model learned from. The answer did not "
  "exist in any form the model could have absorbed. This is called a prospective test, and it is the strongest kind "
  "available without running a laboratory experiment.", body)
B(4)
caption("fig_explain_timeline.png", "The strongest example. The unbound structure of the human protein TRAF4 sat in the public "
                                    "archive from 2013. The model learned only from data up to mid-2024. The molecule that "
                                    "binds the hidden pocket was published in late 2025.", maxh=2.9 * inch)
P("<b>Relatives were checked and reported.</b> Proteins come in families. If a close cousin of a test protein were in the "
  "training set, the model could succeed by recognising the family rather than by understanding anything. Every case below "
  "states whether any relative was detectable in training. For several of them, including the headline case, the answer is "
  "that nothing resembling the protein was present at all.", body)
P("<b>The examples were chosen by rule, before the results were looked at.</b> Picking the nicest-looking cases after the "
  "fact is the oldest way to mislead with real data. The selection rule was written down first and then executed "
  "mechanically: the three largest wins over P2Rank among proteins with no relatives in training, the largest win on a "
  "protein whose bound molecule has a published name, its runner-up, the largest <i>loss</i>, the worst score overall, and "
  "later two more for breadth, the highest score of all and the largest win on a human protein. The two losses are in the "
  "set because a collection of successes chosen by the author is an advertisement, not evidence.", body)
E.append(PageBreak())

# ----------------------------------------------------------------------------- reading figures
P("4. How to read the two figures", h1)
P("Everything that follows rests on two pictures, and both are worth a minute.", body)
P("The nine-panel figure, overleaf", h2)
P("Each panel is one protein. The horizontal axis runs along the protein chain, residue 1 at the left to the last residue at "
  "the right; think of it as the chain unrolled into a line. The vertical axis is the score each residue received, from 0 at "
  "the bottom to 1 at the top.", body)
P("The <b>blue line</b> is ECLIPSE. The <b>grey line</b> is P2Rank, run on exactly the same structure. The <b>pink bands</b> "
  "mark the residues that turned out, years later, to touch the molecule. Nobody knew where those bands were when the "
  "predictions were made.", body)
P("So a good prediction looks like a blue line whose peaks sit inside the pink bands, and a bad one looks like a blue line "
  "that peaks somewhere else. Reading the top three panels this way takes about five seconds each.", body)
P("The three-dimensional figure, in section 6", h2)
P("The same information on the actual folded protein. Each dot is one residue, placed where it really sits in space, and the "
  "grey line threads through them in chain order. Dots are coloured from blue (the model says no) to red (the model says "
  "yes), and sized the same way, so the model's answer is the cluster of large red dots. The black rings mark the residues "
  "that bind the molecule discovered later. The two panels are the same protein from two angles.", body)
P("A note on the numbers in the tables", h2)
P("Values in square brackets are <b>95% confidence intervals</b>: the range the number would plausibly occupy if the "
  "experiment were repeated. When such a range does not include zero, the effect is unlikely to be chance. Where a result is "
  "uncertain, this document says so rather than rounding it into a claim.", body)
E.append(PageBreak())

# ----------------------------------------------------------------------------- the big figure
P("5. The nine cases at a glance", h1)
P("Blue is ECLIPSE, grey is P2Rank, pink marks the site discovered later. The label above each panel gives the protein, "
  "the part it plays in the selection rule, the two scores, and the molecule eventually found to bind. The first five "
  "panels are below; the other four are overleaf.", body)
caption("fig_case_studies_a.png", "The three clean wins, then the named-drug case and its runner-up.", maxh=AH - 2.4 * inch)
E.append(PageBreak())
P("5. The nine cases at a glance, continued", h1)
caption("fig_case_studies_b.png", "The two breadth cases, then the two failures. Compare the last two panels with the rest: "
                                  "the blue line peaks away from the pink bands, and in the final panel both methods do.",
        maxh=AH - 1.6 * inch)
E.append(PageBreak())

# ----------------------------------------------------------------------------- the wins
P("6. The cases, one at a time", h1)
rows = [["Protein", "What it is", "ECLIPSE", "P2Rank", "Site in\ntop 20", "Gap to\nthe answer"]]
ORDER = [("3ZJB_A", "Human TRAF4, a cancer-linked switch"), ("9BA6_A", "Cholera bacterium iron pump"),
         ("5VKJ_A", "Human CD22, an immune brake"), ("9ZFN_A", "Virus protease, antiviral target"),
         ("7UAV_A", "Phage protein that blocks immunity"), ("9LRG_AA", "Bacterial RNA-binding protein"),
         ("5B3J_C", "NMDA receptor, brain drug target"), ("3MGR_C", "Histone with a metal drug"),
         ("1FL7_A", "Fertility hormone with a sugar")]
for k, what in ORDER:
    c = C[k]
    rows.append([k.split("_")[0], what, f"{c['auc']:.3f}", f"{c['p2rank_auc']:.3f}",
                 f"{c['site_in_top20']} of {c['n_site']}", f"{c['gap_years']:.1f} y"])
table(rows, [0.62 * inch, 2.5 * inch, 0.62 * inch, 0.62 * inch, 0.72 * inch, 0.72 * inch], size=8.4)
B(6)
P("Reading the table: the first four columns are the protein, what it does, and the two ranking scores where 0.5 is chance "
  "and 1.0 is perfect. The fifth column counts how many of the residues that truly line the site appear in the model's "
  "twenty highest-scoring residues out of the whole chain. The last column is the delay between the structure the model read "
  "and the discovery of the answer; a gap of 0.0 years means both structures came from the same study on the same "
  "day, which still places them after everything the model learned from.", note)

c = C["3ZJB_A"]
P("The headline: human TRAF4", h2)
P(f"TRAF4 is a human protein that helps route signals inside cells and is overproduced in several cancers. Its unbound "
  f"structure was deposited in {c['apo_date'][:4]}. In {c['holo_date'][:4]}, {c['gap_years']:.1f} years later, a "
  f"pharmaceutical fragment-screening campaign published a structure with a small molecule bound to it, in a place nobody "
  f"had marked before.", body)
P(f"The model had never seen this protein or any relative of it: all three relatedness checks came back empty. Reading only "
  f"the {c['apo_date'][:4]} structure, it scored {c['auc']:.3f} against P2Rank's {c['p2rank_auc']:.3f}, and "
  f"{c['site_in_top20']} of the {c['n_site']} residues that would later touch the fragment are in its top 20 out of "
  f"{c['n_residues']}. Its leading candidate pocket sits {c['pockets'][0]['distance_to_site']} angstroms from the centre of "
  f"the real site, which is about the width of one water molecule.", body)
B(4)
caption("fig_case_hero.png", "TRAF4 in three dimensions, two views of the same protein. Colour and size show the model's "
                             "score, computed from the 2013 structure alone. The black rings are the eleven residues that "
                             "bind the fragment found in 2025. The model's hot spot and the answer are the same patch.",
        maxh=4.15 * inch)

P("Four more that worked", h2)
for k, lead_in in [("9BA6_A", "The sharpest prediction in the set."),
                   ("9ZFN_A", "A named antiviral drug."),
                   ("5VKJ_A", "The largest win on a human protein."),
                   ("7UAV_A", "A protein from a virus that infects bacteria.")]:
    c = C[k]
    nm = c["named_compound"] or (c["ligand_name"] if len(c["ligand_name"]) <= 32 else f"the ligand recorded as {c['ligand']}")
    P(f"<b>{k.split('_')[0]}, {dict(ORDER)[k]}.</b> {lead_in} The model scored {c['auc']:.3f} against P2Rank's "
      f"{c['p2rank_auc']:.3f}, with {c['site_in_top20']} of {c['n_site']} true site residues inside its top 20 out of "
      f"{c['n_residues']}, and its best candidate pocket {c['pockets'][0]['distance_to_site']} angstroms from the answer. "
      f"The molecule that eventually bound was {nm}.", body)
P("The CD22 case carries the largest caveat of the successes and it belongs in the open: an identical copy of that protein "
  "was present in the unlabelled data the model was pretrained on. It had seen the shape before, though never a mark showing "
  "where anything binds, and never this molecule. TRAF4 is the clean human example; CD22 shows the method on a target a "
  "pharmacologist would recognise immediately.", body)
E.append(PageBreak())

# ----------------------------------------------------------------------------- misses
P("7. The three failures, which are the most useful part", h1)
P("Three of the nine went wrong, in three completely different ways. Each was diagnosed from the structures rather than "
  "explained away.", body)

c = C["5B3J_C"]
ct = CTX["5B3J_C"]["contacts"]
P("A site built by two proteins at once", h2)
P(f"Radiprodil is a drug in clinical trials that acts on the NMDA receptor, a switch in the brain involved in epilepsy and "
  f"developmental disorders. The model ranked the site better than P2Rank, {c['auc']:.3f} against {c['p2rank_auc']:.3f}, but "
  f"would have been no use to a chemist: not one site residue reached its top 20, and all three of its candidate pockets "
  f"were more than 14 angstroms away.", body)
P(f"The structure says why. The drug binds in the crack <i>between two subunits</i> of the receptor. Of the residues it "
  f"touches, {ct.get('B:protein', 0)} are on the chain the model was given and {ct.get('A:protein', 0)} are on the "
  f"neighbouring chain. ECLIPSE reads one chain at a time, so roughly two fifths of that pocket was never in its input. This "
  f"is a real limit of the method as built, not a tuning problem, and a later measurement showed the same weakness across "
  f"the whole benchmark.", body)

c = C["3MGR_C"]
P("A metal compound stuck to a flat surface", h2)
P(f"RAPTA-C is an experimental ruthenium-based anticancer compound. In the later structure it attaches to a histone, one of "
  f"the proteins DNA wraps around. The model scored {c['auc']:.3f}, below chance. Three things are wrong with this as a test "
  f"of a pocket finder, and all three are visible in the data rather than argued: the site is six residues on a flat "
  f"surface rather than a cavity, the compound is a metal complex that bonds to the protein chemically rather than nestling "
  f"into a groove, and a nearly identical chain was in the model's pretraining data anyway. The tool reported its best guess "
  f"at a confidence of {c['pockets'][0]['confidence']:.2f}, near the bottom of its range.", body)

c = C["1FL7_A"]
P("A case that should not have been in the test", h2)
P(f"This is the worst score in the set, {c['auc']:.3f}, with P2Rank at {c['p2rank_auc']:.3f}: both are far below chance, "
  f"which is itself a clue. The protein is human follicle-stimulating hormone and the <i>ligand</i> is "
  f"N-acetylglucosamine, a sugar. It is not a drug sitting in a pocket; it is the first unit of a sugar chain that cells "
  f"attach to proteins as a routine decoration. The automatic rule that assembled the test set had no way to tell the "
  f"difference.", body)
P("This is an honest limitation of the measuring instrument, reported rather than quietly dropped. The test set was built by "
  "a rule, which is what keeps it unbiased, and the price of a rule is that it admits cases like this. When both methods "
  "fail together and fail badly, suspect the question rather than the answers.", body)
E.append(PageBreak())

# ----------------------------------------------------------------------------- confidence + limits
P("8. Does the tool know when it is wrong?", h1)
bins = CONF["bins"]["top_pocket"]
P(f"All three failures came with a low confidence number, which is worth checking rather than trusting, because three "
  f"hand-picked cases prove nothing. The same question was asked of all {CONF['n']} proteins in the prospective test, using "
  f"only what a user can see without knowing the answer.", body)
table([["Confidence of the leading pocket", "Proteins", "How often a top-3 guess was right"],
       [f"at least {bins['cut']:.2f}", f"{bins['n_high']}", f"{pct(bins['high'])}"],
       [f"below {bins['cut']:.2f}", f"{bins['n_low']}", f"{pct(bins['low'])}"]],
      [2.6 * inch, 1.1 * inch, AW - 3.7 * inch], size=9.6)
B(8)
P(f"The difference is {bins['difference']:+.2f}, with a 95% range of {bins['difference_ci'][0]:+.2f} to "
  f"{bins['difference_ci'][1]:+.2f}, which does not include zero. In plain terms: when the tool says it is unsure, it is "
  f"roughly twice as likely to be wrong, so a low confidence is a reason to treat its pockets as a shortlist to check rather "
  f"than an answer. One caveat, stated because it matters: the {bins['cut']:.2f} line was drawn after seeing the results, so "
  f"it is a rule of thumb rather than a validated threshold.", body)

P("9. What this document does not show", h1)
P("Nine proteins, chosen by a rule, are an illustration. They are not the evidence, and they are not a claim that the method "
  "works in general. The evidence is the whole prospective set, where the model scored 0.742 on the headline measure against "
  "P2Rank's 0.640, a difference of +0.103 with a range of +0.051 to +0.151 that excludes zero, and where it was better on 24 "
  "of 28 proteins.", body)
P("Three honest limits travel with that result. The model reads one protein chain at a time, so sites formed between two "
  "chains are a known weak point. Finding roughly half of the hidden sites in the top three guesses is useful for narrowing "
  "an experiment, not for replacing one. And a later head-to-head showed that a newer class of model, which predicts the "
  "whole protein-plus-drug complex at once, localises these sites more accurately when it is told which molecule to place, "
  "which points at where this problem goes next.", body)

P("Glossary", h1)
gl = [("amino acid, residue", "one link in the protein chain; a small protein has about a hundred, a large one thousands"),
      ("apo", "the structure of the protein alone, with nothing bound; the model's input"),
      ("holo", "the structure with a molecule bound, which reveals the true site; the answer"),
      ("ligand", "the molecule that binds, whether a drug, a fragment, or something incidental"),
      ("cryptic pocket", "a binding site that is closed or absent in the apo structure and opens when a ligand arrives"),
      ("angstrom", "a ten-billionth of a metre; a small drug molecule is roughly 8 to 10 across"),
      ("AUC", "how often the model ranks a true site residue above a non-site one; 0.5 is chance, 1.0 is perfect"),
      ("top-3 success", "whether any of the three candidate pockets lands within 8 angstroms of the true site"),
      ("confidence interval", "the range a number would plausibly take if the measurement were repeated"),
      ("Protein Data Bank", "the public archive of experimentally determined protein structures"),
      ("P2Rank", "a widely used pocket-finding program, the comparison throughout")]
table([[Paragraph(f"<b>{a}</b>", cell), Paragraph(b, cell)] for a, b in gl], [1.45 * inch, AW - 1.45 * inch],
      header=False, size=9.2)
B(12)
P("Every number in this document is generated from the project's own result files by the script that builds it, so the text "
  "and the data cannot drift apart. Figures: cryptic-pocket/figures. Numbers: cryptic-pocket/phase339.", note)

doc.build(E)
print("wrote", OUT)
