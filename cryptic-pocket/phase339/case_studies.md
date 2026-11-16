# Case studies: nine prospective predictions, in detail

Phase 333 measured ECLIPSE on 65 strictly cryptic proteins whose ligand-bound structures were released after the model's training
data. The result is a per-protein ROC-AUC of 0.742 against P2Rank's 0.640 on the 28 primary chains, a difference of +0.103 with a
95% interval of +0.051 to +0.151, better on 24 of 28. That is the evidence. This file is not evidence: it is seven of those
proteins looked at one at a time, so that a reader can see what a single prediction actually looks like.

The nine were chosen by a rule fixed in [`scope339.md`](scope339.md) before any per-residue prediction was examined: the three
largest margins among chains with no detectable homolog anywhere in training, the largest margin among chains whose holo entry
title names the compound, its runner-up, the largest negative margin, and the lowest model AUC. Two more were added later under a
breadth rule written into the same file before the chains were named: the highest model AUC in the set, and the largest margin on
a human protein. Two of the nine are misses, and they are here because a case-study section that shows only successes is an
advertisement.

## How to read a case

* **Site ranks.** The model gives every residue of the apo chain a probability. The site ranks are where the residues that turned
  out to line the ligand ended up in that ordering. Rank 1 is the model's single most confident residue in the whole chain.
* **Pockets.** The shipped tool groups its 30 most probable residues into candidate pockets (Phase 327) and returns the top three.
  A pocket counts as a hit when its centre is within 8 A of the centre of the site found later.
* **Confidence.** The calibrated numbers are the Phase 329 isotonic maps that the released tool prints. A calibrated residue value
  of 0.28 is the tool's operating threshold.
* **Crypticity.** Every chain here is strictly cryptic by the Phase 327b rule: P2Rank 2.5.1, run on the unbound structure, gives
  the site a mean probability below 0.06255. In plain terms, the pocket is not visibly there before the ligand arrives.
* **Homology.** `pool_any` is a detectable homolog in the unlabelled pretraining pool, `cb_any` in the labelled CryptoBench set,
  `leak30` a training chain above 30% identity. All three false means the model had never seen this protein or a relative of it.

## Win 1. Human TRAF4, a fragment found eleven years after the structure

**3ZJB chain A, 172 residues. Apo deposited 2013-12-04. Ligand-bound 9OGV, released 2025-10-22, a gap of 11.9 years.**

TRAF4 is a human adapter protein with E3 ubiquitin ligase activity, overexpressed in several carcinomas. The 2025 entry comes from
a fragment-based campaign titled "Identification of ligands for E3 ligases using fragment-based methods", the kind of work that
looks for a chemical handle on an E3 ligase. The fragment is small, 256 Da: N-(1,3-thiazol-2-yl)quinoxaline-6-carboxamide. P2Rank
gives the site a mean probability of 0.029 on the apo structure, so the pocket is not open in 3ZJB.

The model had nothing to copy. No homolog of TRAF4 appears in the pretraining pool, in CryptoBench, or above 30% identity anywhere
in training: all three flags are false, best identity 0.000.

| | ECLIPSE | P2Rank |
|---|---|---|
| per-protein ROC-AUC | **0.977** | 0.756 |
| site residues in the top 20 | **10 of 11** | 2 of 11 |
| rank of the best site residue | **1** | 11 |

Site ranks: 1, 2, 3, 4, 6, 10, 11, 14, 16, 18, 21 out of 172. The top candidate pocket, 18 residues, sits 3.2 A from the centre of
the fragment site with a calibrated confidence of 0.53, and the most probable site residue carries a calibrated 0.71, far above the
tool's 0.28 threshold. All eleven residues that would turn out to touch the fragment are in the model's top 21.

This is the cleanest demonstration the project has. A structure sat in the PDB for nearly twelve years, a model that had never seen
the family read it and pointed at a patch of eleven residues, and a fragment campaign later put a molecule there.

## Win 2. Tad1, a phage protein that sponges an immune signal

**7UAV chain A, 118 residues. Apo deposited 2022-10-05. Ligand-bound 8KBH, released 2024-08-21, a gap of 1.9 years.**

Bacteria defend themselves against phages with cyclic nucleotide alarms, and Tad1 from a Clostridium botulinum prophage is a
counter-defence: it binds those signals and sequesters them so the alarm never reaches its effector. The 2024 structure catches it
holding 2',3'-cGAMP. No homolog in training, all three flags false.

| | ECLIPSE | P2Rank |
|---|---|---|
| per-protein ROC-AUC | **0.904** | 0.679 |
| site residues in the top 20 | **9 of 14** | 3 of 14 |
| rank of the best site residue | **1** | 1 |

The second candidate pocket hits at 6.7 A; the first, 9.8 A away, does not clear the 8 A bar. The site is also the least cryptic of
the seven: its apo mean P2Rank probability is 0.0612 against a threshold of 0.06255, so it only just qualifies as closed.

A useful detail from the holo structure: the cGAMP copy nearest the labelled chain also touches a second Tad1 subunit, 8 residues
of it against 17 of the labelled chain. Tad1 works as a dimer and the site is partly shared. The model scores one chain at a time
and still found it.

## Win 3. KhpB/EloR, an RNA site found by a model trained on small molecules

**9LRG chain AA, 147 residues. Apo and RNA complex 9LRI both released 2025-07-23.**

KhpB/EloR from Thermus thermophilus is an RNA-binding protein with KH and R3H domains, associated with cell elongation. The
complex has RNA bound, and the labelled site is where a cytidine monophosphate of that RNA contacts the protein. No homolog in
training.

| | ECLIPSE | P2Rank |
|---|---|---|
| per-protein ROC-AUC | **0.890** | 0.534 |
| site residues in the top 20 | **4 of 6** | 1 of 6 |
| rank of the best site residue | **8** | 16 |

P2Rank is at chance here, 0.534. The second candidate pocket lands 2.0 A from the site centre, the closest hit of any case. The
first pocket, 18.5 A away and twenty-one residues wide, is a different and larger site that the model prefers, which is the failure
mode Phase 326 identified: when the ranking is wrong, it is usually wrong because another real site outranks the labelled one.

Note the caveat this case carries: apo and holo were deposited on the same day, by the same study. Prospective here means that both
postdate the training data, not that the site was discovered later. The TRAF4 case is the one where the gap is real.

## The named-compound case. Radiprodil on the NMDA receptor, and an honest partial miss

**5B3J chain C, 335 residues. Apo deposited 2016-05-11. Ligand-bound 9Q3Y, released 2026-07-22, a gap of 10.2 years.**

This is the chain the rule selects for a named compound: radiprodil, a clinical-stage GluN2B-selective negative allosteric
modulator, bound to the amino-terminal domain of the GluN1b-GluN2B NMDA receptor. The homology flags are not clean and are reported
as the rule requires: a 92.3% identical chain is present in the unlabelled pretraining pool and `leak30` is true, so the model had
seen this fold, though never a site label for it.

| | ECLIPSE | P2Rank |
|---|---|---|
| per-protein ROC-AUC | 0.717 | 0.530 |
| site residues in the top 20 | **0 of 14** | 0 of 14 |
| rank of the best site residue | 50 | 41 |

The ranking beats P2Rank, but the tool would not have been useful here: no site residue reaches the top 20, the best is 50th of
335, and all three candidate pockets are 14 A or further from the site. The most probable site residue carries a calibrated 0.08,
well under the 0.28 threshold, so the tool's own output says it is not confident.

The structure explains part of it. In 9Q3Y the radiprodil molecule contacts 15 residues of the labelled chain and 10 residues of
its partner chain: the drug binds in the cleft between the GluN1b and GluN2B subunits. ECLIPSE scores one chain in isolation, so
roughly 40% of the pocket is not in its input at all. That is a real limitation of the method as built, not a tuning problem.

**Runner-up: rupintrivir on the Tulane virus protease.** 9ZFN chain A, 175 residues, with the complex 9ZFQ released the same day.
Rupintrivir is an antiviral protease inhibitor; Tulane virus is a calicivirus used as a norovirus surrogate. ROC-AUC **0.945**
against P2Rank's 0.787, 15 of 23 site residues in the top 20, site ranks beginning 1, 2, 3, 4, 6, 8, and both of the top two
candidate pockets hit, at 6.2 A and 6.9 A, with the leading pocket at confidence 0.60. The nearest relative in the pretraining pool
is 29.8% identical, below the leak threshold, and there is nothing in CryptoBench. Of the two drug cases this is the one that
worked, and it is worth saying plainly that the rule picked the other one first.

## Breadth 1. NFeoB from Vibrio cholerae, the sharpest prediction in the set

**9BA6 chain A, 252 residues. Apo deposited 2024-10-30. GDP complex 9D8B, released 2025-09-03, a gap of 0.8 years.**

FeoB is the ferrous iron transporter that many bacteria depend on, and its N-terminal domain is a G protein: iron uptake is driven
by GTP binding and hydrolysis there. In Vibrio cholerae, the organism that causes cholera, that makes it an antibacterial target
of long standing. The later structure catches the domain with GDP bound. P2Rank scores the site at 0.020 on the apo form, so the
nucleotide pocket is not open before the nucleotide arrives.

| | ECLIPSE | P2Rank |
|---|---|---|
| per-protein ROC-AUC | **0.998** | 0.705 |
| site residues in the top 20 | **16 of 16** | 1 of 16 |
| rank of the best site residue | **1** | 20 |

This is the highest AUC in the primary set and close to the ceiling of the metric: every one of the sixteen GDP-contact residues
is in the model's top 20 of 252, fourteen of them in the first fourteen places. The leading candidate pocket, 18 residues, is 1.5 A
from the site centre with a calibrated confidence of 0.60, and the ligand touches nothing but the labelled chain.

The homology flags are mixed and are reported as they are. The nearest pretraining chain is 29.1% identical and the nearest
labelled CryptoBench chain 39.7% over the aligned region, but neither clusters with it at 30% identity and 80% coverage, so
`leak30` is false. G domains are a large and well-represented fold, so unlike TRAF4 this is a case where the model had relatives to
learn the grammar from, even if it had never seen this protein or its site.

## Breadth 2. Human CD22, a glycomimetic site eight years later

**5VKJ chain A, 312 residues. Apo deposited 2017-10-04. Ligand complex 9ROB, released 2025-12-10, a gap of 8.2 years.**

CD22 is the inhibitory co-receptor that sets the threshold for B-cell activation, which makes it a target from two directions at
once: dampening it in lymphoma and leukaemia therapy, engaging it to suppress unwanted B-cell responses in autoimmunity. The 2025
structure has a designed sialoside bound, 647 Da, a sugar scaffold decorated with a dichlorophenyl group of the kind used to build
high-affinity CD22 ligands. This is the largest margin on a human protein in the primary set.

| | ECLIPSE | P2Rank |
|---|---|---|
| per-protein ROC-AUC | **0.913** | 0.563 |
| site residues in the top 20 | **10 of 14** | 3 of 14 |
| rank of the best site residue | **1** | 12 |

P2Rank is barely above chance at 0.563 and its best site residue is 12th; the model's first six ranks are all site residues, and
its single candidate pocket, 24 residues, sits 3.1 A from the site centre at confidence 0.53.

The caveat here is the largest of any case and belongs in the open: an identical sequence is present in the unlabelled pretraining
pool, and `leak30` is true. The model had seen this protein's structure during pretraining, though never a site label for it, and
never this ligand. It is included because the rule selected it and because the rule was written to find a human target, not because
it is the cleanest test. TRAF4 is the clean human case; this one shows the method on a target a pharmacologist would recognise.

## Miss 1. RAPTA-C on the nucleosome, where there is no pocket to find

**3MGR chain C, 104 residues. Apo deposited 2010-06-16. Ligand-bound 9RXU, released 2026-07-22.**

RAPTA-C is a ruthenium-arene anticancer compound, and 9RXU shows it binding the nucleosome core particle. The labelled chain is a
histone. ECLIPSE scores 0.287, P2Rank 0.566, the largest negative margin in the primary set.

Three things are wrong with this as a test of a pocket predictor, and all three are visible in the data rather than argued. The
site is six residues on a flat histone surface, and the ligand copy nearest the labelled chain touches 6 of its residues and 1 of a
neighbouring histone, so it is a shallow interfacial adduct rather than a cavity. The compound is an organometallic complex that
coordinates to protein side chains, which is not the kind of binding the training data describes. And a 97.6% identical chain sits
in the pretraining pool, so this is not even a clean test of generalisation. The tool reports its best pocket at confidence 0.13.

## Miss 2. Follicle-stimulating hormone, where the label is a sugar

**1FL7 chain A, 86 residues. Apo deposited 2001-03-14. Ligand-bound 9YXD, released 2026-03-11, a gap of 25.0 years.**

This is the lowest model AUC in the primary set, 0.142, with P2Rank at 0.155: both are far below chance, and the model's
probabilities run almost exactly opposite to the labels. The reason is the ligand. It is NAG, N-acetylglucosamine, the first sugar
of an N-linked glycan on the alpha subunit of human FSH. A glycosylation site is a post-translational modification, not a druggable
cryptic pocket, and the automated rule that built the prospective set had no way to tell the difference.

This is an instrument limitation, declared here rather than quietly dropped. The Phase 333 set was assembled by a rule, which is
what makes it unbiased, and the price of a rule is that it admits cases like this one. Both predictors fail together, which is the
signature of a label problem rather than a model problem.

## What the nine cases show together

Six of the nine are wins, and they are not near misses that were rounded up. On TRAF4 and on the Tulane protease the site residues occupy the very top of the
model's ordering: on TRAF4 all eleven fall in the top 21 of 172, and on the Tulane protease nineteen of twenty-three fall in the
top 26 of 175, with the top candidate pocket within a few angstroms of where a chemist later put a molecule. On both, P2Rank, run
on the same unbound structure, is well behind: 0.22 of AUC on TRAF4 and 0.16 on the protease.

The misses are informative in three different ways: a site that spans two chains the model cannot see at once, a ligand type the
model was never trained on, and a label that should not have been in the set. Only the first is a problem with the model, and it is
a specific one with an obvious direction.

### The tool says when it does not know

All three misses carry a low calibrated confidence. Nine chosen cases cannot establish that, so the same question was asked of all
65 prospective chains in [`confidence339.py`](confidence339.py), using only what a user has without labels:

| top candidate pocket confidence | chains | top-3 pocket success |
|---|---|---|
| at or above 0.40 | 42 | **0.690** (CI 0.548 to 0.833) |
| below 0.40 | 23 | 0.348 (CI 0.174 to 0.522) |

The difference is +0.343, 95% interval +0.093 to +0.568. The residue-level version of the same split is +0.231 with an interval
that includes zero, so it is not established. This is post hoc: the 0.40 cut was chosen after seeing the case studies, the interval
does not pay for that choice, and none of it was pre-registered. It is reported because a user of the released tool should know
that its confidence number carries information, and because the three misses here are not a coincidence.

## Reproducing this

```
python3 case339.py <preds_allavg.pt> <apodir> phase339_cases.json ../figures
python3 context339.py phase339_cases.json <cachedir> phase339_context.json
python3 confidence339.py <preds_allavg.pt> <apodir> phase339_confidence.json
```

`preds_allavg.pt` is the Phase 333d kernel output converted by `phase322/allavg_preds.py`; its provenance and the check that it
reproduces every Phase 333 headline number exactly are in [`scope339.md`](scope339.md). The apo structures come down with that same
kernel output. The figure is `../figures/fig_case_studies.png`.
