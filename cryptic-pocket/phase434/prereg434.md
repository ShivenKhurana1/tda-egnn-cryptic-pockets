# Phase 434 pre-registration — the learning curve on the closed-site stratum

Written before the kernel was built and before any figure in this phase existed.

## 0. The question this phase exists to answer

The user asked whether the clean-37 deficit is a lack of data. Phase 433 answered three
quarters of that:

- **Not estimation variance.** Across eight independently seeded runs the per-chain miss
  fraction is 7.4x over-dispersed relative to binomial; 10 of 12 clean cryptic chains are
  missed by all eight seeds or by none (chi-square p 6.7e-13).
- **Not scarcity of closed examples.** The CV training pool is 50.7% closed-site (379 of 747
  counted, 137 at zero apo cavity) against ~90% in the cryptic instruments.
- **The deficit is the probability map on closed sites.** Adopted success@3 runs 0.3533 ->
  0.9133 monotonically across apo-voxel quintiles (rho +0.4513, p 9.2e-39), and the one arm
  that more than doubles reach on the most-closed quintile (0.3733 -> 0.7667) converts it
  into nothing (0.3533 -> 0.3267, random control 0.2933).

Phase 433 section 5 names what it could not reach: **the slope.** Whether more closed-site
data would move 0.353 needs retraining at several training-set sizes. That is this phase.

## 1. Design

Identical to Phase 432b's amended fold path in every respect but one: the loss is the
published BCE, unchanged, and the only thing that varies is **how much of each fold's
training part is used**.

- Sizes: **0.25, 0.50, 0.75, 1.00** of the training part of each fold.
- 4-fold CV over the 733 CV chains that carry a fold, fixed **10 epochs** (the median of
  394b's eight published epochs), **4 seeds** per size.
- The held-out part of each fold is **always the whole fold**, so the evaluation population
  is byte-identical at every size: 733 out-of-fold chains, every time.
- Subsampling is **stratified** on crypticity at Phase 300's own threshold TC = 414, so
  training-set *composition* is held fixed while *volume* varies. Without this, size and
  composition confound and the phase answers nothing.
- The kernel dumps out-of-fold predictions only. Success@3 is computed locally through the
  adopted pocket stage, exactly as Phases 428-433 do; the kernel scores nothing.

## 2. Strata, fixed before any result

Over the out-of-fold chains, using `phase300/crypticity_counts.json` shipped inline and
sha256-pinned:

- **CLOSED**: apo voxel count <= 414.
- **OPEN**: apo voxel count > 414.
- **NO COUNT**: no stored count. Reported separately and never pooled into either.
- Additionally the two extreme quintiles of Phase 433 E3, for comparability with its table.

## 3. Predictions, recorded before computing

- **F1**: closed-stratum success@3 rises monotonically across the four sizes.
- **F2**: the top slope (1.00 minus 0.75) on the closed stratum is **>= +0.02**, i.e. the
  curve has not saturated and more data of the same kind would still buy something.
- **F3**: the top slope on the OPEN stratum is **smaller** than on the closed stratum.
- **F4**: at size 1.00 the closed-stratum success@3 lands within 0.05 of the pooled value
  Phase 433 E3 reports for its two most-closed quintiles.
- **F5**: no size reaches 0.80 on the closed stratum.

F2 is the load-bearing one. If it fails -- if the curve is flat at the top -- then more
data of the same distribution is refuted as the lever, and the remaining routes are a
different input (not the apo structure alone) or a different task formulation.

## 4. Gates

- **GATE S** — splits 673/60/182, node dim 2638, pos_weight 20.73, as 394b's own.
- **GATE R** — the lifted published path reproduces 394b's eight val PRs to within 0.01.
- **GATE X** — at size 1.00, fold-path CV success@3 lands within Phase 397c's 0.0263 reseed
  variance of the published 0.6947368421052632. Scored locally.
- **GATE Z** — at every size the out-of-fold chain set is identical and has 733 members, and
  the closed share of each training set is within 0.02 of the full-size closed share.
- **GATE P** — the crypticity payload's sha256 matches the builder's.

## 5. What this phase cannot decide

It measures the slope of THIS architecture on THIS feature set over a 4x range of training
volume. It cannot say what a 10x or 100x pool would do, and it cannot distinguish "more data
helps" from "more data helps only up to a ceiling set by the apo structure". A positive F2
licenses the Phase 427 pairing route as worth its cost; it does not predict the endpoint.

## 6. Cost

4 sizes x 4 seeds x 4 folds = 64 fold-trainings, whose cost scales with size:
16 x (0.25 + 0.50 + 0.75 + 1.00) = 40 full-size-equivalent fold-trainings, against Phase
432b's 80. With 394b's measured 1.3 min per 10-epoch pass over 673 chains, that is roughly
45 minutes, plus about 11 minutes for the GATE R stage. One T4, well inside the session limit.
