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

# Result

Run 2026-11-18 on a T4, 18 minutes for 3 arms x 2 seeds x 4 folds. All 942 chains reproduced the stored main labels, so the
instrument is the Phase 322b one unchanged.

## The labels came out much thinner than the motivation suggested

    annotated pockets found                 5,425
    dropped by the 8 A same-site rule       2,921   (54%)
    chains left carrying a class-1 label      342   of 942 (253 of the 700 train chains)
    class-1 residues                        6,848   = 2.379% of residues, against 5.716% for class 2

More than half of CryptoBench's annotated non-cryptic pockets sit within 8 A of that chain's own labelled cryptic site, so
by the pre-registered exclusion they are the same site in another conformation, not a different site. The phase therefore
tested the idea on 2.4% of residues rather than the 8.1% the file suggested, and on 36% of the training chains. That is a
real weakening of the instrument and it was not foreseeable before running the exclusion.

## The pre-registered decision: not promoted, the guard fails

    primary   success@3   tri   +0.0105  per seed [-0.0039, +0.0250]
                          soft3 +0.0033  per seed [-0.0013, +0.0079]
    guard     pooled PR   tri   -0.0248       soft3 -0.0923      (limit -0.0100)

The primary does not clear zero for either arm, the per-seed signs disagree for `tri`, and the guard fails for both by
more than the margin it allows. Nothing is promoted. By the letter of the pre-registration this phase is a null.

## What the secondaries say, which is not nothing

    arm     seed   success@1   success@3   pooled PR   per-chain AUC   top pocket on an annotated other site
    base    0        0.4566      0.6671      0.4143        0.8488               0.0579
    base    1        0.4592      0.6645      0.4123        0.8450               0.0618
    tri     0        0.4947      0.6632      0.3766        0.8529               0.0500
    tri     1        0.5013      0.6895      0.4003        0.8528               0.0566
    soft3   0        0.4447      0.6658      0.2860        0.8389               0.0500
    soft3   1        0.4632      0.6724      0.3560        0.8451               0.0447

`tri` moves **pocket success@1 by +0.040 on both seeds**, 0.4566 and 0.4592 against 0.4947 and 0.5013, with no overlap
between the arms' and the base's values. Per-chain ROC-AUC also rises on both seeds, 0.8488 and 0.8450 against 0.8529 and
0.8528. The error the phase was built to remove shrank: the top pocket lands on an annotated other site 0.0579 and 0.0618
of the time for base against 0.0500 and 0.0566 for `tri`. And `soft3` is worse than `tri` everywhere, so the
factorisation is doing the work rather than the mere presence of a third class.

Top-1 is a secondary endpoint and two seeds are two seeds, so this is a signal, not a result. But it is the metric Phase
346 singled out as the one homology inflates and selection governs, and it moved in the right direction by four points
on a 2.4% label signal.

## The guard failure has a mechanism, and it points somewhere

Pooled PR-AUC pools every residue of every chain into one ranking, so it is sensitive to whether scores are comparable
**across** chains. Per-chain AUC, which only ranks residues within a chain, went up. The product
P(site) x P(cryptic | site) is two sigmoids multiplied, and nothing in the training makes that product comparable between
proteins, so cross-chain comparability degrades while within-chain ranking improves. That is consistent with every number
in the table and it is testable.

It also suggests the fix the next phase should test, which is a design the pre-registration did not consider: the two
heads answer different questions, so they should be read for different purposes. Use the `site` head's probability as the
residue map the tool reports and as the input to pocket grouping, where cross-chain calibration matters, and use the
`cryptic` head only to rank the candidate pockets within a chain, where it is the question being asked. That separates
the decomposition instead of collapsing it into one number, and it would be scored against the same primary and the same
guard.

## Conclusion

Three-class supervision is not adopted: the guard fails and the primary does not clear zero. The idea is not refuted
either. On a label signal four times thinner than expected it improved within-chain selection by four points on both
seeds while degrading only the cross-chain comparability of the score, and that degradation has a mechanical explanation
with an obvious next test. The two follow-ups, in order: separate what each head is read for, and recover the label
supply that the 8 A rule removed by adding the Phase 290 other-structure ligand evidence, which roughly doubles the
class-1 residues and does not depend on CryptoBench's own annotation.

## Correction, written after Phase 349

The signal reported above is withdrawn. Phase 349 ran the same base arm on four seeds and got
success@1 0.4553, 0.4592, 0.5053, 0.4671: a spread of 0.050, which is larger than the +0.040 reported here. The two
seeds used above reproduce exactly and are the two lowest of the four. Base seed 2 alone scores higher than any `tri`
value in the table above, so the "both seeds agree" argument carried no weight against this instrument's own noise. The
numbers in this file are correct; the inference from them was not.
