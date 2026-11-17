# Phase 344 pre-registration: co-folding without knowing the ligand

Written before any prediction was made. Everything runs on Kaggle.

## What Phase 343 left open

Phase 343 gave Boltz-2 the true ligand and it beat ECLIPSE on matched unseen chains, 0.700 against 0.350 at rank 1, difference
+0.350 [+0.150, +0.550]. That was an oracle, stated as one in advance: a deployed user does not know which molecule will
eventually be crystallised there. This phase removes the oracle and asks the question that decides whether co-folding is a method
or a curiosity: **does a co-folding model find the cryptic site when it is given only generic probes?**

A null here would be as informative as the positive was. It would say that Phase 343's win came from knowing the molecule, not
from the model understanding the pocket, and that would change what Phase 343 means.

## Probes, fixed here

Three, chemically diverse, identical for every protein, chosen before any run and never tuned per target:

* benzene, `c1ccccc1`, the hydrophobic hot-spot probe that cosolvent mapping methods have used for twenty years
* benzenesulfonamide, `NS(=O)(=O)c1ccccc1`, a drug-like fragment carrying a polar warhead
* propan-2-ol, `CC(C)O`, a small polar probe

Three probes is also what makes the comparison parallel: ECLIPSE returns three candidate pockets, so three probe poses are
scored the same way.

## Scope

All 65 Phase 333 prospective chains except any longer than 500 residues, which is one chain (38XX_A, 751 residues) excluded for
T4 memory. 64 chains x 3 probes = 192 predictions, split across two kernels by sorted length so neither hits the session wall,
each saving per chain as it finishes. Whatever completes is reported with its count.

The MSA is fetched once per protein and reused for its other two probes, which saves server time and guarantees the three probes
see exactly the same evolutionary input.

## Endpoints

Everything else is Phase 343's protocol unchanged: predicted site = residues within 4.5 A of the predicted ligand, hit = that
set's centroid within 8 A of the true site centroid in apo coordinates, residue indices shared with ECLIPSE so no alignment is
involved anywhere.

* PRIMARY, the deployable rule: the single probe pose with the highest Boltz-2 confidence, against ECLIPSE success@1, paired over
  chains with a bootstrap interval on the difference.
* SECONDARY, the parallel rule: any of the three probe poses hits, against ECLIPSE success@3, which gives each method three
  answers.
* Reported beside them: per-probe hit rates, whether confidence separates hits from misses, and on the 20 chains Phase 343
  already ran, the oracle hit rate against the probe hit rate, which measures exactly what knowing the ligand was worth.

## Decision rule

The headline claim that co-folding beats ECLIPSE without the ligand requires the primary difference interval to exclude zero. If
it does not, the honest conclusion is that Phase 343's result is a ligand-conditioned result and co-folding replaces neither the
tool nor its benchmark, which will be written exactly that way.

## Recorded in advance

The prior is genuinely open. In favour: Boltz-2 placed the true ligand within 8 A on 14 of 20 chains, and a model that can do
that has located the pocket, not just docked a known key. Against: a probe carries no information about where its target binds,
and the model may simply park small fragments at the most obvious open cleft, which is the pre-formed site rather than the
cryptic one, and that is the exact failure mode every phase since 326 has run into.

Cost: about eight GPU hours across two sessions, which the user authorised for this question.

# Result

Both GPU sessions finished clean: 64 chains, 3 probes each, 192 Boltz-2 predictions, every one returned a pose. 158 and 162
minutes, inside the 9.5 h budget with room to spare. The merge is `phase344c-merge`; `splits344.py` reproduces everything below
the pre-registered line.

## The pre-registered comparison, which is a null

| rule | Boltz-2 probes | ECLIPSE | difference |
| --- | --- | --- | --- |
| PRIMARY, best-confidence probe vs ECLIPSE@1 | 0.406 [0.281, 0.531] | 0.438 [0.312, 0.562] | -0.031 [-0.188, +0.125] |
| SECONDARY, any of three probes vs ECLIPSE@3 | 0.531 [0.406, 0.656] | 0.578 [0.453, 0.703] | -0.047 [-0.203, +0.125] |

Both intervals include zero and both point estimates are slightly negative. Per probe the rates are benzene 0.266, sulfonamide
0.365, propanol 0.381, so the smallest and least shape-specific probe is the best of the three and the aromatic ring is the
worst, which is the opposite of what a complementarity story would predict. Boltz-2 confidence does not separate right from
wrong at all: 0.924 when the pose is on the site, 0.915 when it is not. That kills the primary rule's selection step, which is
why picking by confidence (0.406) does no better than taking propanol every time (0.381) and worse than any-of-three (0.531).

By the decision rule written above, the conclusion is the one that was named in advance: **Phase 343's win does not transfer to
probes, co-folding replaces neither the tool nor its benchmark, and the headline from 343 stands only as a ligand-conditioned
result.**

## Everything below here is exploratory

Three things turned up afterwards that were not pre-registered. The thresholds and the splits were chosen after seeing the data,
on the same 64 chains, so these are hypotheses for a future test and not findings.

**Knowing the ligand was worth nothing.** On the 20 chains Phase 343 also ran, the true-ligand oracle hits 0.700 and the probes
hit 0.750 any-of-three (0.550 best-confidence); oracle minus probe-any is -0.050 [-0.250, +0.150]. The ligand identity was not
what made Phase 343 work.

**What made Phase 343 work was chain length.** Split the 64 the way Phase 343's own 500-residue cap happened to split them:

| subset | n | probe any-of-3 | ECLIPSE@3 | difference |
| --- | --- | --- | --- | --- |
| the 20 chains Phase 343 ran | 20 | 0.750 | 0.500 | +0.250 [+0.000, +0.500] |
| the other 44 | 44 | 0.432 | 0.614 | -0.182 [-0.386, +0.023] |
| length 1 to 120 | 15 | 0.733 | 0.533 | +0.200 [-0.133, +0.533] |
| length 121 to 200 | 23 | 0.609 | 0.696 | -0.087 [-0.304, +0.174] |
| length 201 to 280 | 12 | 0.500 | 0.500 | +0.000 [-0.419, +0.417] |
| length 281 to 491 | 14 | 0.214 | 0.500 | -0.286 [-0.571, +0.000] |

Phase 343's chains were 57 to 225 residues, every one of them. Co-folding is strong on small proteins and falls apart on large
ones, where ECLIPSE is steady. That is a cleaner explanation of the +0.350 than the ligand was.

**The two methods are complementary, and for once the complementary part is not apo-derived.** Over the 64: both right 21, probes
only 13, ECLIPSE only 16, both wrong 14, agreement 0.547. The union is 0.781 against ECLIPSE's 0.578, +0.203 [+0.109, +0.312].
This is Phase 337's shape again, an oracle union with no label-free rule to realise it, with one difference that matters: every
source Phases 337 to 342 tried to combine was computed from the same apo structure, and a co-folded pose is not. Boltz-2
confidence cannot pick the winner (it is flat), but ECLIPSE's own Phase 339 confidence partly can, by handing the hard cases
over: switching to the probes when ECLIPSE's top-pocket confidence is low gives 0.672 at the 0.40 threshold Phase 339 fixed in
advance, +0.094 [-0.016, +0.203], which still includes zero, and 0.703 at 0.45 and 0.50, which does not. Five thresholds were
tried on the same 64 chains, so the honest reading is that the one threshold specified in advance does not clear and the ones
that clear were chosen after the fact. It is the most promising thing left on the board and it needs its own held-out test.
