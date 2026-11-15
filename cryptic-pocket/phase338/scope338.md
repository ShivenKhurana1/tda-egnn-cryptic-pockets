# Phase 338: a trained scorer over the union pool

## The one variable that changes

Phase 331b trained a pocket ranker and failed, strict success@3 stuck at 0.693. Phase 337 showed why that failure was not
informative about ranking: Phase 331's candidate pool was grown from the model's own probabilities alone, so the site was in the
pool only 0.825 of the time, and no ranker can promote a candidate that does not exist. Phase 337 stage 1 raised pool existence
to 0.930 on the strict 114 by adding P2Rank 2.5.1's own apo pockets, and stage 1b showed that no label-free rule converts any of
that into top-3 success.

This phase changes exactly one thing against Phase 331: the pool. Same candidate features, same two model families, same
selection instrument, same bar, same report-once discipline. If a trained scorer converts the union pool, the project's six
nulls were a pool artefact. If it does not, selection is irreducible with these inputs and the project is done experimenting.

## Why this is CPU and not GPU

Phase 331's ranker was a logistic regression and a shallow gradient-boosted classifier over about 25 hand-made pocket features,
fitted on roughly ten thousand candidate pockets. That is seconds of CPU per fit. The per-residue model is not retrained and is
not touched, so no Kaggle GPU session is needed and no quota is spent.

## Pool

The Phase 337 stage 1 union: Phase 327 grown pockets at K = 100 and d = 12, top 10 by summed probability, plus every P2Rank apo
pocket, merged by the stage 1b rule (residue-index Jaccard at least 0.5, higher summed probability kept). Pool existence is
asserted in the feature run so that the premise of the phase is verified rather than assumed.

## Features

Phase 331's feature code is imported rather than copied, so the probability, burial, depth, composition and P2Rank columns are
the same code that produced Phase 331's result. Two columns are added, because the pool is now heterogeneous and Phase 331's
was not: `src`, which says whether a candidate came from the grown pool or from P2Rank, and `p2rank`, P2Rank's own pocket index
for the candidates it contributed. `rank` and `rel` are redefined over the unified summed-probability ordering, since the
grown-only ordering they referred to no longer covers the pool.

## What would count

The bar is Phase 331's: a configuration must beat the baseline's CV success@3 by at least 0.02 to be adopted, selected by 5-fold
CV over the 760 CV chains with folds by chain at seed 0, then reported once on test other and the strict 114 with a paired
protein bootstrap. The project's goal is 0.80 on strict, and the arithmetic of this phase is that 0.930 existence at Phase 331's
measured conversion would land near 0.78, so even a fully successful outcome here is close to but short of the goal.

## Cost

Feature generation is a parallel CPU pass over 1040 chains, tens of minutes. Selection is minutes. No GPU, no downloads, no
Kaggle quota.
