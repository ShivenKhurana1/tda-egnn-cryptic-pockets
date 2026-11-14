# Phase 334 scope: train the pocket objective, do not post-process it

A scope, not a pre-registration. Nothing here is a commitment to run. If it is approved, the grid, bars and guards below move into
`prereg334.md` unchanged and the run order starts after that.

## Why this and not another ranker

Phase 331 froze the residue probabilities and learned a ranker on top of them: 24 configurations, best CV success@3 0.708 against the
0.699 baseline, below the +0.02 adopt bar, and 0.684 against 0.693 on the strict 114. Its own reading was that no feature carries
ranking information beyond the residue probabilities, so "80% top-3 success needs better residue probabilities, not better
post-processing". Phases 323, 328, 330a and 332 then found nothing above those probabilities either.

Every one of those attempts left the training objective alone. The model is still fit with per-residue `BCEWithLogitsLoss` plus
`pos_weight`, a Huber term on the predicted centre and the two auxiliary heads at weight 0.3. Nothing in that loss knows that the
reported metric is whether the labelled site's pocket outranks every decoy pocket on summed probability. This phase changes the loss,
which is the one lever the project's own diagnosis points at and has never pulled.

## The gap, measured

Phase 331a: with 100 candidates a pocket at the site exists for 0.825 of the strict proteins (CV 0.833), while the summed-probability
order puts it in the top 3 for 0.693.

Read that honestly. A perfect ranker over the current probabilities caps at about 0.825 strict, so the 0.80 goal sits just under a
ceiling that assumes flawless ordering. This phase therefore has to move both terms: the ordering, and the share of chains where a
site pocket is in the candidate set at all. Only the second can carry the metric past 0.80 with any margin, and a pocket-aware loss is
plausible for both, because it pushes probability mass onto the site rather than merely re-sorting what is there. If the ceiling does
not move, this phase cannot reach the goal on its own and should say so.

## What changes

One added term, `L = L_residue + beta * L_pocket`, with `L_residue` and the auxiliary heads exactly as they are now.

Each step, per chain: group the current probabilities with the Phase 327 rule (30 candidates, 12 A, at least 3 residues), with no
gradient through the grouping, which is an assignment and not a differentiable function. A pocket's score is the sum of its residue
probabilities, which is differentiable given the assignment. Let `g*` be the candidate group holding the most labelled site residues
and `g-` the highest-scoring group with no site residue in it.

* `margin`: `softplus(m - (S(g*) - S(g-)))`, m = 1.0. Directly the ordering statistic the metric depends on.
* `listwise`: `-log(exp(S(g*)/tau) / sum_g exp(S(g)/tau))`, tau = 1.0. The same idea over every candidate rather than the best decoy.

Chains where no group holds a site residue contribute `L_pocket` = 0, and their count per epoch is logged, because that count is the
candidate-existence term and it is the thing that has to fall.

Grid, deliberately small after Phase 331's 24-configuration null: {margin, listwise} x beta {0.3, 1.0}, four arms plus the existing
base. No feature search, no architecture change, no second grid if this one fails.

One approximation, stated in advance: inside the loss the grouping uses CA coordinates, which the training graphs already carry, not
the heavy-atom centroids the evaluation uses. CA-to-centroid offsets are 1 to 2 A against a 12 A grouping radius, and this keeps a
per-residue-atom prep kernel out of the pipeline. Evaluation stays on centroids, unchanged, so the reported metric is the Phase 327 one.

## Instrument, bars and guards

Selection is the Phase 306/322b deployment-matched CV instrument, as Phase 332c used it: 4 CryptoBench folds, inner early stopping,
held-out prediction on the apo chain plus its ligand-free PDB siblings. Baseline on it: success@3 0.704, cryptic-enriched per-protein
AUC 0.7759.

* PRIMARY: CV pocket success@3, Phase 327 grouping and the 8 A rule. Adopt bar +0.02 over base, which is Phase 331b's bar unchanged.
* GUARD 1, the residue metric: pooled PR must not fall, judged the way Phase 332c judged cw10's failure, a 95% CI excluding zero on
  the downside. The confirmed prospective result is residue-level, +0.103 per-protein AUC over P2Rank, and no pocket gain is worth
  trading it away.
* GUARD 2, the pre-formed rest: the non-cryptic chains' per-protein AUC must not fall outside seed noise. A model that finds cryptic
  pockets by forgetting ordinary ones is not the deliverable.
* REPORTED: candidate existence at K = 100 any rank, success@1, success@3 at 6 A, pocket precision, per-protein AP and P@20.

Two tiers, so the budget buys one real test rather than four weak ones:

1. Screen, 2 seeds x 4 folds per arm. A screen, not a test: it only ranks the four arms, and nothing is adopted here.
2. Test, the surviving arm on the full 8 seeds x 4 folds, with the bar and both guards, paired per seed against base as in Phase 332c.

If the test arm is adopted, confirmation is one 8-seed fine-tune on all 760 chains, scored on the strict 114 with a paired protein
bootstrap against 0.693, plus the full headline table so nothing regresses quietly.

The 65 prospective chains are read once, last, and never for selection. `prereg333.md` forbids training or tuning on them, and that
holds here.

## Cost

Phase 324, 8 seeds fine-tuned on 760 chains plus deployed scoring of every set, took 8,616 seconds on a T4, so about 2.4 hours. The
CV instrument is four folds, so a full 8-seed arm is roughly 6 to 9 hours and a 2-seed screen arm roughly 2 hours.

* screen, 4 arms x ~2 h: about 8 h
* test, 1 arm x 8 seeds x 4 folds: about 6 to 9 h
* confirmation, 1 arm x 8 seeds on all 760 plus scoring: about 2.5 h

About 17 to 20 hours of a 30 hour weekly quota, with room for one failed kernel. Nothing here needs a second week.

## Kill criteria, set before the run

* No arm clears +0.02 on the screen's own ranking and the test arm misses the bar: null, recorded, phase closed. No second grid.
* Bar cleared but a guard fails: not adopted, and the trade is reported explicitly with both numbers.
* Adopted on CV but the strict 114 does not move beyond its bootstrap interval: reported as a CV-only effect, headline unchanged.
* Candidate existence at K = 100 does not move: recorded as the finding that the 0.80 goal needs a different lever, whatever happens
  to the ordering.

## Prior

Poor, and worth saying so. Phases 323, 328, 330a, 331 and 332 are all null on this metric, and Phase 332's diagnosis is that only about
9% of the fine-tuning signal is the thing being reported on, which a loss term does not change. What is different here is that the
objective itself has never been the variable, and that the metric this phase targets is the one that failed to transfer prospectively
in stage 3: residue ranking held up out of sample at 0.742, pocket success@3 fell from 0.693 to 0.500. Even a positive result caps near
0.825 without a candidate-existence gain, so the honest ceiling on this phase alone is "closes part of the gap to 0.80", not "reaches it".
