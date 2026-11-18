# Phase 348 pre-registration: teach the model that a pre-formed binding site is not background

Written before any arm is trained.

## Why this, after eight nulls

Phases 331 to 345 closed eight routes, and they share a shape: every one of them post-processed a fixed representation.
Pocket ranking, a pocket term in the loss, re-centring, more chains under the same labels, label-free conversion rules, a
trained pocket scorer, homolog retrieval, ligand complementarity, co-folding and a confidence handoff. None changed what
the model is asked to predict.

What the measurements say the problem is:

- Detection is not the bottleneck. The site is among the candidate pockets 0.93 of the time (Phase 337) and 0.887 on the
  Phase 345 chains.
- Selection is. Given that the site is in the candidate set, the confidence picks it only 0.737 and 0.789 of the time on
  the two post-cutoff populations (Phase 346).
- The misses are other real binding sites (Phase 326), not noise.

And there is a label-structure reason for exactly that confusion. CryptoBench labels one cryptic site per chain and
treats every other binding site as a negative. Counting from the files already in this repo:

- CryptoBench's own `noncryptic-pockets.json` annotates non-cryptic pockets on **549 chains**, covering **8.1% of the
  residues** of those chains, all of them trained today as hard negatives. The positive rate is 5.7%, so the mislabelled
  class is larger than the labelled one.
- Phase 294 measured where the model's false positives land: **16.3%** of its top-20 false positives are those annotated
  non-cryptic residues, a **5.4x** enrichment over their 3.0% base rate among negatives, and a further 32.3% contact a
  ligand in another deposited structure of the same protein, 5.6x enriched. Nearly half of the "false positives" have
  binding evidence.

So the model is penalised for recognising real sites, and then its ranking failure is that it prefers real sites. This
phase changes the target so the distinction can be learned instead of punished.

## The change

Two logits per residue in place of one, with the shipped score reconstructed as their product:

- `site`: trained with the current loss on (cryptic site **or** annotated non-cryptic pocket) as positives.
- `cryptic`: trained only on residues with binding evidence, that is cryptic site against annotated non-cryptic pocket,
  with background residues excluded from this term entirely.
- reported probability = sigmoid(site) x sigmoid(cryptic), which is P(cryptic site) under the factorisation and a drop-in
  replacement for the current output, so the Phase 327 grouping, the Phase 329 calibration and every existing metric
  apply unchanged.

The factorisation is the point: the `site` head keeps the ligandability signal the model is already good at (test ROC-AUC
0.914), while the `cryptic` head learns the discrimination on the small subset of residues where the question is
meaningful, without the background swamping it.

Arms, all on Phase 322b's notebook with only the head and the loss changed:

- `base`: the unchanged single-head path, re-run for the paired comparison.
- `tri`: the factorisation above, both terms at equal weight.
- `soft3`: a 3-way softmax over background / other site / cryptic site, to test whether the factorisation or the mere
  presence of a third class is what matters.

## Labels

Class 1 comes from CryptoBench's own `noncryptic-pockets.json`, mapped onto the label vector through
`phase292/motion_targets.json` residue numbers, which is the mapping Phase 294 used. Two exclusions, fixed here:

1. A residue that is a labelled positive stays class 2. The mask is intersected with the complement of `y`, as in Phase 294.
2. An annotated pocket whose residue centroid lies within 8 A of the labelled site centroid is dropped entirely, because
   8 A is this project's own criterion for "the same site" and such an annotation is likely the cryptic site in another
   conformation rather than a different site.

Chains with no annotation, 391 of the 940, contribute nothing to the `cryptic` term and are masked out of it. That is a
real limitation of the instrument and is reported, not hidden: the phase tests whether the distinction can be taught
from 58% of chains.

The second evidence type, ligand contacts in other deposited structures, is **not** used. Its Phase 290 cache was deleted
in the repository cleanup and re-mining it is a separate cost. If this phase confirms, that evidence roughly doubles the
available class-1 residues and becomes the obvious follow-up.

## Instrument and endpoints

The Phase 306/322b deployment-matched cross-validation instrument, 4 CryptoBench folds over 760 chains, inner early
stopping, held-out prediction on apo plus PDB siblings plus the AlphaFold model. **This is a screen: 2 seeds per arm,
nothing is adopted here.**

**Primary.** Pocket success@3 on the cryptic cross-validation chains, with the Phase 327 grouping and the 8 A hit rule,
paired by fold and seed against `base`. This endpoint is chosen because it is what the mechanism predicts: the change
should move selection among real sites, not residue detection.

**Guard.** Pooled PR-AUC on the cross-validation chains must not fall by more than 0.01 against `base`. A selection gain
bought by breaking residue-level detection is not a gain, since the residue probabilities are what the tool reports.

**Secondary.** Pocket success@1; per-protein ROC-AUC; the `site` head's own AUC against the union of both site types,
which says whether the factorisation learned the decomposition it was given; and the rate at which the top pocket falls
on an annotated non-cryptic pocket, which is the error this phase is meant to remove.

**Decision.** Promote to the full 8-seed run and the strict instrument (test16 plus csb98) only if the primary improves
with a paired interval excluding zero and the guard holds. Otherwise the phase is a null and is written up as one, with
the conclusion that the label structure was not the constraint either.

## What would make this phase useless

If `base` and `tri` differ by less than the seed-to-seed spread of `base` itself, two seeds cannot tell them apart. The
screen therefore reports that spread first, and if the arms sit inside it the result is "underpowered, needs the 8-seed
run to say anything", not "null".

## Clarifications, fixed before any arm ran

Three details the section above left implicit, written down now so they cannot be chosen later.

**The primary's chain set is all 760 cross-validation chains**, not a cryptic subset. There is no strictly cryptic
definition for the cross-validation chains: Phase 325 tried to build one by relabelling and it failed its own gate. The
quantity used is therefore the one the tool's README already reports for this instrument, pocket success@3 on the 760,
which stands at 0.70. The cryptic-enriched subsets that Phase 322's analysis script defines are a secondary read.

**Pocket grouping inside the kernel uses CA coordinates**, as Phase 334's pocket term did, rather than the heavy-atom
residue centroids the released tool uses. Both arms and the base are scored with the identical rule, so the comparison is
unaffected; the absolute value will sit slightly off the released figure, and the heavy-atom version is used if the
screen promotes.

**Labels are matched by residue token, not by position.** The relabel cell already computes each chain's author residue
numbers in the graph's own order to place the official labels; the non-cryptic tokens go through that same list, so no
separate residue ordering is trusted. 696 chains carry at least one annotated pocket, 7,583 pockets in all, median 13
residues. The count of chains where no token matches, and of pockets dropped by the 8 A rule, is reported with the result.
