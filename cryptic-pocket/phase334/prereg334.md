# Phase 334 pre-registration: a pocket-ranking term in the training loss

Written before the first kernel ran. The design is `scope334.md` unchanged except for the budget, corrected below against the real
cost anchor. Tier 1 is a screen and adopts nothing. Tier 2 is the test and is only built if tier 1 produces a candidate.

## Change under test

`L = L_residue + beta * L_pocket`, with the residue BCE, its `pos_weight`, the centre Huber term and the two auxiliary heads at
weight 0.3 all exactly as they are in the Phase 322b code path.

Each training step, per chain in the batch: the current probabilities are grouped by the Phase 327 rule, 30 candidates, 12 A,
at least 3 residues, under `no_grad`, since the grouping is an assignment and not a differentiable function. A group's score is the
sum of its residue probabilities, which is differentiable given the assignment. `g*` is the group holding the most labelled site
residues, `g-` the highest-scoring group holding none.

* `margin`: `softplus(1.0 - (S(g*) - S(g-)))`
* `listwise`: `cross_entropy(S / 1.0, index of g*)` over every candidate group

A chain contributes nothing when it has no labelled site residue, when no group survives the minimum size, when no group contains a
site residue (counted as `no_site_group`, the candidate-existence failure this phase is trying to reduce), or, for `margin` only, when
every group contains a site residue. Those counts are logged per fold.

Inside the loss the grouping uses the CA coordinates the training graphs already carry, not the heavy-atom centroids. Evaluation uses
centroids as always, so the reported metric is unchanged. CA-to-centroid offsets are 1 to 2 A against a 12 A radius.

Arms: `m03` = margin beta 0.3, `m10` = margin beta 1.0, `l03` = listwise beta 0.3, `l10` = listwise beta 1.0. Plus `base`, which is
beta 0 and therefore the unchanged Phase 322b path.

## Instrument

The Phase 306/322b deployment-matched CV instrument, as Phase 332c used it: 4 CryptoBench folds, inner early stopping on 8% of the
training pool, held-out prediction on the apo chain plus its ligand-free PDB siblings plus its AlphaFold model. Early stopping stays on
pooled PR and is untouched by the new term.

Baselines on this instrument, from Phase 332c: pocket success@3 0.704, cryptic-enriched per-protein AUC 0.7759.

## Tier 1, screen (not a test)

4 arms x seeds {0, 1} x 4 folds, plus `base` at seed 0 as a drift check against the stored Phase 322b seed-0 predictions. Two kernels,
split by seed, so each stays inside the session limit.

Reported per arm: CV pocket success@3 (Phase 327 grouping, 8 A), candidate existence at K = 100 any rank, pooled PR, and the
`no_site_group` and `no_decoy` counts. Ranking only. No arm is adopted here, no claim is made from two seeds, and if the `base` drift
check does not land near the stored seed-0 numbers the screen is reported as uninterpretable rather than read.

Tier 1 stops the phase if no arm beats base's 2-seed success@3 by at least 0.02 and none reduces `no_site_group`. That is recorded as
a null and the phase closes. No second grid.

## Tier 2, test (built only if tier 1 produces a candidate)

The single best arm, 8 seeds x 4 folds, with `base` run in the same kernels so every paired comparison stays on one machine, as Phase
332c did.

* PRIMARY: CV pocket success@3, Phase 327 grouping and the 8 A rule. Adopt bar +0.02 over base, which is Phase 331b's bar unchanged.
* GUARD 1: pooled held-out PR over all 760 chains, 95% CI not entirely below zero, the test Phase 332c's cw10 failed.
* GUARD 2: per-protein AUC on the non-cryptic-enriched chains, not outside seed noise.
* Secondary: success@1, success@3 at 6 A, pocket precision, per-protein AP and P@20, cryptic-enriched per-protein AUC, per-seed pooled PR.

Adopted only if the PRIMARY clears the bar and both guards pass. Then, and only then, one 8-seed fine-tune on all 760 chains scored on
the strict 114 against 0.693 with a paired protein bootstrap, plus the full headline table.

The 65 prospective chains are read once, last, and never for selection. `prereg333.md` forbids training or tuning on them.

## Budget, corrected

Phase 322b ran 1 arm x 8 seeds x 4 folds, 32 fits, inside an 11 hour budget, so about 20 minutes per fit on a T4. `scope334.md`
guessed 2 hours per screen arm; the anchor says 2.7 hours for 2 seeds.

* tier 1: 32 fits for the four arms plus 4 for the base drift check, about 12 hours across two kernels
* tier 2, if built: 2 arms x 8 seeds x 4 folds, about 21 hours, which is a second week

Tier 1 therefore fits this week's quota with margin for one failed kernel, and tier 2 is a separate decision with its own week. If
tier 1 is null, the phase costs 12 hours in total.

## Kill criteria

* No arm clears the screen's +0.02 and none reduces `no_site_group`: null, phase closed, no second grid.
* Tier 2 bar cleared but a guard fails: not adopted, the trade reported with both numbers.
* Adopted on CV but the strict 114 does not move beyond its bootstrap interval: reported as CV-only, headline unchanged.
* Candidate existence at K = 100 does not move: recorded as the finding that 0.80 needs a different lever, whatever the ordering does.

Anything computed after the first screen output is read is labelled POST HOC.

## Measured cost, recorded after seed 1 finished and before any contrast was read

The budget above is wrong. It took Phase 322b's 32 fits in 11 h as 20 min per fit, giving tier 1 about 12 h and tier 2 about 21 h.
Seed 1 actually ran its 4 arms x 4 folds, held-out inference over apo, siblings and AlphaFold models included, in 20.3 min of training
time, about 1.25 min per fit. Phase 322b's wall clock was evidently dominated by work that is not the fine-tuning fits.

Consequence for the tier 2 decision: the full 8-seed version of this experiment costs a few GPU hours, not a second week, so the tier 1
screen is no longer a cost gate on tier 2. The screen still decides whether tier 2 is worth running at all, on the pre-registered bars.
