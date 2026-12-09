# Cryptic Pockets, Explained From Zero

## What this project measures, how it is scored, and how it compares

*A complete walkthrough of the ECLIPSE / TDA-EGNN benchmark results, written for a reader with no background in biology, machine learning or statistics. Every term is defined where it first appears.*


### What is in this document

| | |
|---|---|
| **Part 1** | The biology: what a protein is, what a pocket is, and why some are invisible |
| **Part 2** | The prediction task and the CryptoBench dataset |
| **Part 3** | What AUC, PR-AUC and MCC actually mean, and which to trust |
| **Part 4** | Pocket-level scoring: DCC, Jaccard, and success@k |
| **Part 5** | The competing methods, and what ECLIPSE is built from |
| **Part 6** | The results in four tiers, read honestly |
| **Part 7** | Two caveats that govern how to read all of it |

---

# Part 1: The biology

**A protein** is a long chain of small units called **amino acids**, or **residues**. A typical protein has 100 to 1,000 of them. The chain folds up into a specific three-dimensional blob, and that shape determines what the protein does. Your body has tens of thousands of different ones: they digest food, carry oxygen, copy DNA, transmit signals.

**A binding pocket** is a dent, groove or cavity on the protein's surface. Pockets matter enormously because *that is where drugs work*. Almost every drug you have ever taken is a small molecule that wedges itself into a pocket on some protein and jams it, blocking that protein's function. Ibuprofen plugs a pocket on an inflammation enzyme. Statins plug a pocket on a cholesterol-making enzyme.

So if you want to drug a protein, step one is: **find its pocket.**

## The problem: some pockets are invisible

Proteins are not rigid. They jiggle, breathe and flex constantly. And some pockets **do not exist** in the protein's resting shape. They only open up when a drug molecule arrives and pries them apart: the protein shifts, a cavity appears, and the drug settles in.

These are **cryptic pockets**.

Two terms are needed throughout:

- **apo** — the protein alone, with no drug bound. The resting shape. A cryptic pocket is *closed and invisible* here.
- **holo** — the protein with a drug bound. The pocket is *open and obvious* here.

Here is why this matters. Many of the most important disease proteins, cancer drivers especially, were written off as **"undruggable"** for decades because their apo structures showed no pocket worth targeting: smooth, featureless surfaces. The most famous is **KRAS**, which is mutated in roughly a quarter of all human cancers and was considered undruggable for thirty years. Then researchers found a cryptic pocket that opens only under certain conditions, and the first KRAS drugs were approved in 2021.

**A method that can look at a closed apo structure and correctly say "a pocket will open right here" could therefore unlock drug targets that currently look hopeless.** That is what this project attempts.

---

# Part 2: The prediction task

Stated precisely:

> **Input:** the 3D coordinates of a protein in its apo (closed) form.
>
> **Output:** for every residue, a score from 0 to 1 — how likely is this residue to line a cryptic pocket?
>
> **Truth:** the answer is known, because someone separately solved the holo structure and can see which residues actually ended up lining the pocket.

The difficulty is baked into the setup: **the model must predict a pocket that is not there yet.** It cannot simply look for a dent, because there is no dent. It has to infer, from subtle cues in the closed structure, that a particular patch of surface is capable of opening.

One more piece of vocabulary: each residue's position is represented by a single atom, its **CA** (alpha carbon), the central backbone atom. Saying "the residue is at this point" means its CA is at that point.

## The benchmark: CryptoBench

A **benchmark** is a fixed, shared dataset that everyone tests on, so that numbers from different research groups are comparable. **CryptoBench** is the standard one in this field. It contains 942 protein chains where a cryptic pocket is known, divided into three parts:

| split | chains | purpose |
|---|--:|---|
| train | 700 | the model learns from these |
| validation | 60 | used for tuning settings |
| **test** | **182** | **final scoring, touched once** |

Why the three-way split matters: if you tune your method against the test set, you are learning that particular set's quirks, and your reported number becomes fiction. The discipline is to decide everything using the train and validation splits, then score the test split **once**. This project enforces that by writing the full analysis plan down in a file before any test number is computed.

The test set contains **54,992 residues**, of which **5.70% are positive**, meaning they line a cryptic pocket. That imbalance is essential to understanding the next section.

---

# Part 3: What the numbers mean

## AUC (ranges 0 to 1, higher is better)

Full name ROC-AUC. In plain language:

> **Pick one random pocket-lining residue and one random non-pocket residue. AUC is the probability that the model gives the pocket one a higher score.**

- **0.5** means a coin flip, no skill at all
- **1.0** means perfect, never gets a pair the wrong way round
- **0.914** means it gets the pair right 91.4% of the time

**AUC's weakness is the single most important thing to internalise here:** it is insensitive to imbalance, which makes it flattering. Since 94.3% of residues are negatives, a model can produce a very impressive-looking AUC while its actual top predictions are mostly wrong. AUC is the number that papers lead with. It is not the number to trust most.

## PR-AUC (the honest one)

This needs two sub-definitions first:

- **Precision** — of the residues you flagged, what fraction were truly pockets? ("When you cry wolf, is there a wolf?")
- **Recall** — of all the true pocket residues, what fraction did you flag? ("Did you find all the wolves?")

These trade off against each other. Flag every residue and recall is 100% while precision is terrible. Flag only your single most confident residue and precision may be 100% while recall is near zero. **PR-AUC** summarises that entire trade-off curve as one number.

The crucial detail: **PR-AUC's "random guessing" baseline is not 0.5. It is the positive rate, 0.057.** Therefore:

> ECLIPSE's PR-AUC of **0.495** is roughly **8.7 times better than random.**

That same model has an AUC of 0.914. Identical predictions, two very different impressions. PR-AUC is the stricter and more honest reading, and the gap between 0.914 and 0.495 *is* the class imbalance showing itself.

## MCC

Matthews Correlation Coefficient, ranging from -1 to +1, where 0 is random. It is a balanced single-number score that cannot be gamed by simply exploiting the majority class. It serves as a sanity check on the other two.

## Pooled versus per-protein macro

There are two ways to average a score across 182 proteins:

- **Pooled** — dump all 54,992 residues into one pile and compute the score once. **Large proteins dominate**: a 900-residue protein counts nine times as much as a 100-residue one.
- **Per-protein macro** — compute the score separately for each protein, then average the 182 results. **Every protein counts equally.**

Macro is almost always the lower and more honest figure, because it does not let a handful of large, easy proteins carry the average. For ECLIPSE: 0.914 pooled, **0.879** macro.

---

# Part 4: Pocket-level metrics, a different question

Everything above scores **individual residues**. But a chemist does not want a list of residues, they want to be told *"the pocket is here."* So the residue scores are grouped into **candidate pockets**, which are clusters of nearby high-scoring residues, and those candidates are then ranked. Two metrics judge that output.

## DCC: did you point at the right place?

**D**istance from the **C**entre of the predicted pocket to the **C**entre of the true one. It is measured in **angstroms (Å)**, where one angstrom is a ten-billionth of a metre. For scale, a water molecule is about 2.8 Å across and a typical pocket is 10 to 15 Å wide.

**The convention is that 8 Å or less counts as a hit**, which amounts to "you landed within the pocket's own footprint".

## Jaccard: did you get the right residues?

> **Jaccard = (residues in both your prediction and the truth) divided by (residues in either one)**

A score of 1.0 is a perfect match and 0 is no overlap at all. **The convention is that 0.25 or above counts as a hit.**

**Why both metrics are needed:** they catch different failures. Predict one enormous sloppy blob covering half the protein and its centre may well land within 8 Å of the truth. DCC calls that a hit, but the prediction is useless. Jaccard catches it, because the huge union makes the ratio tiny. In short: **DCC checks the right neighbourhood, Jaccard checks the right residues.** Jaccard is the harder test.

This exact failure arose in this project. A reimplementation that produced 28-residue pockets instead of the intended 8-residue ones scored respectably on DCC while being badly wrong, and was caught and corrected only later.

## success@k: how many guesses do you get?

The model emits a *ranked* list of candidate pockets. **The notation @k means "did any of the top k candidates hit?"**

- **@1** — only the single best guess counts. The strictest setting, and the one that matters most in practice.
- **@3** — a chemist willing to look at three suggestions.
- **@10** — very permissive, a lenient screening setting.

So **DCC@1 = 0.577** means: on 57.7% of test proteins, the model's single top-ranked pocket landed within 8 Å of the real cryptic site.

Scores always rise as k rises, since more guesses mean more chances. A method that performs well at @10 but poorly at @1 **can find the pocket but cannot tell which candidate is the right one.** That turns out to be precisely this project's bottleneck.

---

# Part 5: The competitors

| method | what it is |
|---|---|
| **ECLIPSE / TDA-EGNN** | this project, described below |
| **Seq2Pocket** | a 2026 preprint; the nearest rival on per-residue metrics |
| **CryptoBench model** | the baseline published by the benchmark's own authors |
| **P2Rank** | a classic, widely used tool. Geometry-based: it hunts for concave surface patches |
| **PocketMiner** | a graph neural network built specifically for cryptic sites |
| **UniPocket**, **Algebraic Counting Field** | two other 2026 methods |
| **lacuna** | a modern tool that physically simulates the protein flexing, generating 21 alternative shapes, then looks for pockets in each |

P2Rank deserves special attention, because two of its result rows tell the entire story of this field:

| P2Rank run on | AUC |
|---|--:|
| **holo** structures (pocket open and visible) | **0.89** |
| **apo** structures (pocket closed and invisible) | **0.81** |

The same tool on the same proteins. Simply being able to *see* the pocket is worth 0.08 AUC. That gap is the cryptic-pocket problem, quantified.

## What ECLIPSE actually is

Four ingredients combined:

**1. TDA** — Topological Data Analysis, specifically a technique called *persistent homology*. This is a mathematical method that measures holes, voids and tunnels in a shape across many size scales simultaneously. It can detect a region that is *almost* a cavity, geometry that a simple "find the dent" search misses entirely. This is the project's distinctive scientific bet.

**2. EGNN** — an E(n)-**equivariant graph neural network**. The protein is represented as a graph, where residues are nodes and nearby residues are connected by edges. "Equivariant" means that rotating the input protein rotates the predictions identically, so the model cannot be confused by arbitrary orientation. This is both physically correct and a large efficiency gain.

**3. Protein language models** (ESM2-3B, ESM2-650M, ProtT5, SaProt) — these work like ChatGPT, but trained on hundreds of millions of protein *sequences* rather than text. Having learned the patterns of evolution, they encode each residue with rich context. Four are used together, a configuration referred to as "stack3".

**4. Ensembling** — train eight copies of the model from different random starting points and average their predictions, then additionally average over multiple known structures of the same protein. Averaging cancels out the quirks of any individual run.

---

# Part 6: The results, read honestly

## Tier 1: pooled per-residue

| method | AUC | PR-AUC | MCC |
|---|--:|--:|--:|
| **ECLIPSE** | **0.914** | **0.495** | **0.507** |
| Seq2Pocket | 0.894 | 0.475 | 0.460 |
| P2Rank (on holo) | 0.89 | 0.34 | 0.38 |
| CryptoBench model | 0.871 | 0.382 | 0.395 |
| P2Rank (on apo) | 0.81 | 0.21 | 0.27 |
| PocketMiner | 0.76 | 0.19 | 0.22 |

ECLIPSE leads the field. Notably it also beats P2Rank *run on holo structures*, outperforming a tool that was allowed to see the open pocket.

## Tier 2: per-protein macro

| method | AUC | PR |
|---|--:|--:|
| **ECLIPSE** | **0.879** | **0.535** |
| UniPocket | 0.816 | 0.41 |
| Algebraic Counting Field | 0.799 | 0.376 |
| P2Rank 2.5 | 0.793 | 0.358 |

Still leading, by a wider margin.

## Tier 3: the 16 strictly-cryptic proteins, which is the real test

Tiers 1 and 2 use all 182 test proteins, and many of those contain pockets that are already partly visible. A subset of **16 proteins** was identified where the pocket is *genuinely* invisible in the apo form. This is the actual hard problem.

| method | AUC |
|---|--:|
| **ECLIPSE** | **0.658** |
| Benchmark authors' ESM-free model | 0.643 |
| P2Rank 2.5 | 0.608 |
| ESM-based model | 0.528 |
| Cavity-feature model | 0.503 |

**Everything collapses here.** ECLIPSE falls from 0.914 to 0.658, which is much closer to the 0.5 coin flip than to its own headline number. Every method degrades, which indicates the difficulty lies in the problem itself rather than in any one method.

The lead also mostly evaporates. The right tool here is a **paired test**, which compares methods on the *same* proteins so that "this particular protein is intrinsically hard" cancels out. The result is reported as a **p-value**: the probability of seeing a gap this large if the two methods were truly equal. Below 0.05 is the usual bar for calling a difference real.

| ECLIPSE versus | gap in AUC | p-value | verdict |
|---|--:|--:|---|
| Cavity-feature model | +0.155 | 0.001 | **genuinely better** |
| ESM-based model | +0.131 | 0.001 | **genuinely better** |
| P2Rank 2.5 | +0.051 | **0.43** | **not distinguishable** |
| Authors' ESM-free model | +0.016 | **0.82** | **not distinguishable** |

So on the hardest cases, ECLIPSE **clearly beats two weak baselines and is statistically tied with the two decent ones.** With only 16 proteins almost nothing could reach significance, but that cuts both ways. The correct statement is "not separated", not "ahead".

## Tier 4: pocket level, against lacuna

| | ECLIPSE | lacuna |
|---|--:|--:|
| DCC@1 | 0.577 | 0.495 |
| **DCC@3** | **0.764** | 0.698 |
| DCC@5 | 0.819 | 0.769 |
| DCC@10 | 0.852 | 0.808 |

ECLIPSE is ahead at every value of k, but only **k=3** survives statistical testing; the others could be chance. And lacuna wins the **Jaccard** tail (0.753 against 0.681 at k=5), meaning its pockets have better residue-level overlap even in cases where ECLIPSE points closer to the true centre.

---

# Part 7: Two caveats that govern everything above

**1. Only lacuna is a true head-to-head comparison.** It is the one competitor actually executed locally, on byte-identical input files. Every other row is a *published* number computed on 182, 184, 192 or 193 chains: overlapping but **not identical** sets of proteins, and therefore different difficulty. A 0.02 gap between two of those rows **is not meaningful**. Only the large gaps are.

**2. Strong where the problem is easy, tied where it is hard.** The commanding Tier 1 lead comes from a test set that is 94% non-pocket residues and includes many semi-visible pockets. On the 16 genuinely cryptic proteins, ECLIPSE ties the existing field. A separate experiment measured the *maximum* possible gain available to any flexibility-simulating approach at just **+0.051**, with a range that includes zero. So this limitation is not specific to ECLIPSE; it appears to be close to the ceiling for this entire family of methods.

---

# The one-paragraph version

Some drug-target pockets are invisible until a drug opens them, which makes many disease proteins look undruggable. This project predicts where such pockets will open, working only from the closed structure, using topology plus a geometry-aware neural network plus protein language models. On the standard benchmark's overall metrics it is the best published method, with an AUC of 0.914 and roughly 8.7 times random performance on the stricter precision-recall measure. On the subset where the pocket is genuinely invisible it scores 0.658 and is statistically indistinguishable from P2Rank and from the benchmark authors' own model: it beats weak baselines decisively and ties the good ones. Its single top-ranked pocket lands on target 57.7% of the time.
