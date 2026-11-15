# Phase 338 pre-registration

Fixed before `features338.py` and `rank338.py` were run. Nothing here was chosen after seeing a number.

## Instrument

5-fold cross-validation over the 760 CV chains, folds by chain at seed 0, which is Phase 331b's instrument. The endpoint is
pocket success@3, the Phase 327 rule, a top-3 pocket centre within 8 A of the site centre. Selection happens on CV only. The
chosen configuration is then fitted on all 760 CV chains and reported once on test other (166) and the strict 114.

## Grid

* Feature sets: `P` probability only (lsum, mean, max, lsize, rank, rel); `A` = P plus burial, depth, neighbour count and
  composition; `B` = A plus the two P2Rank probability columns; `C` = B plus the two pool columns `src` and `p2rank`.
* Models: logistic regression (standardised, C = 1) and a gradient-boosted classifier (depth 3, 200 iterations, learning rate
  0.05), both pointwise with the hit as the label, which is Phase 331b's pair.
* Eight configurations. No head-distance variant, because the benchmark-set predictions carry no localisation centre and the
  strict 114 contain csb98, so a head variant could not be reported on the target set, exactly as in Phase 331b.

## Baseline

The shipped Phase 327 configuration, grow at K = 30 and d = 12 ordered by summed probability. Its success@3 is measured on this
instrument rather than quoted, and printed beside every arm. Phase 337 stage 1b measured it at CV 0.695 and strict 0.693.

## Bar and tie-break

A configuration is adopted only if its CV success@3 beats the baseline's by at least 0.02, the bar used in Phases 331b, 334,
335, 336 and 337. Among configurations within 0.005 of the best, the one with the smaller feature set is preferred, which is
Phase 331b's rule and which here prefers a scorer that does not depend on P2Rank being available.

## Guard

Phase 327's guard, with the baseline measured first: mean top-3 pocket size at most 25 residues and pooled site precision over
the top-3 residues at least 0.8 times the plain top-20 residue list's precision. Phase 337 stage 1b failed every arm on the
precision half because P2Rank pockets are larger, so this guard is expected to bind here and is part of the decision, not a
formality. An arm that clears the bar but fails the guard is reported as failing.

## Verified premise, not assumed

The feature run asserts the pool's existence on the strict 114 is at least 0.92, so that a null result cannot be explained by
the pool having silently lost the property this phase is built on.

## Recorded in advance

Phase 337 stage 1b is the evidence that bears on this, and it is discouraging: seven label-free rules all scored below the
baseline, and the three carrying P2Rank information were the three worst, which says the added candidates are hard to tell from
decoys by any simple function of the signals available. A trained scorer sees the same signals, in combination, with the labels
to fit against, so the question is whether the combination carries what no single rule does.

At Phase 331's measured conversion of 0.840, the union pool's 0.930 existence corresponds to about 0.78 on strict, so the
honest ceiling for this phase is near but below the project's 0.80 goal. If this phase clears its bar, the goal becomes a
question of a better pool on top of a working scorer, which is Phase 337 stage 2, already specified and costed. If it does not
clear the bar, selection is irreducible with these inputs, every route the project has is closed, and the correct next action
is to write up rather than to run a ninth experiment.

## Result

Features: 1040 chains, 14,300 candidate pockets, 13.8 per chain. The premise assertion passed, pool existence 0.930 on the
strict 114 and 0.879 on CV, identical to Phase 337 stage 1.

```
baseline (Phase 327 K30 summed order) CV success@3 0.695; adopt bar 0.715
  baseline guard: size 10.1 precision 0.330, floor 0.8 x top-20 0.304 -> passes
  features P logistic CV success@3 0.696 (+0.001) size 21.2 precision 0.240 guard out
  features P gbm      CV success@3 0.684 (-0.011) size 21.2 precision 0.238 guard out
  features A logistic CV success@3 0.691 (-0.004) size 21.1 precision 0.239 guard out
  features A gbm      CV success@3 0.682 (-0.013) size 21.2 precision 0.239 guard out
  features B logistic CV success@3 0.689 (-0.005) size 21.1 precision 0.240 guard out
  features B gbm      CV success@3 0.684 (-0.011) size 21.2 precision 0.239 guard out
  features C logistic CV success@3 0.691 (-0.004) size 21.0 precision 0.240 guard out
  features C gbm      CV success@3 0.684 (-0.011) size 21.1 precision 0.239 guard out
best CV 0.696; tie-break pick ('P', 'logistic'); arms meeting bar and guard: none
  test other success@3: scorer 0.777 vs baseline 0.777, +0.000 [-0.030, +0.030]
  strict     success@3: scorer 0.675 vs baseline 0.693, -0.018 [-0.079, +0.044]
  strict     success@1: scorer 0.500 vs baseline 0.500, +0.000 [-0.035, +0.035]
```

Not one of the eight clears the bar, the whole grid sits within 0.014 of the baseline on CV, and every arm fails the precision
half of the guard that the baseline passes. Adding P2Rank's own probability columns (`B`) and the pool columns (`C`) changes
nothing, so the candidates P2Rank contributes are not separable from decoys by any of these signals, fitted or not.

The kill criterion fired. With existence at 0.930 and no scorer able to convert any of the extra 0.105, selection is
irreducible with these inputs. Phase 337 stage 2 is not run, because it buys more existence, which this phase has now shown is
not the scarce quantity. Every route the project has is closed and the correct next action is to write up.
