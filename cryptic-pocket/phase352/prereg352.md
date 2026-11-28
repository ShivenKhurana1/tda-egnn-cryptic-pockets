# Phase 352 pre-registration: resolving the aux-head route with an adequate instrument

Fixed before `build_nb352.py` was written and before any seed beyond Phase 349's four was run.

## Why this phase exists

Phase 349 recorded the three-class and auxiliary-head route as closed on four seeds. Its own pre-registration says two seeds
resolve nothing under about 0.07 and four seeds nothing under about 0.05, and that any future pocket-ranking claim needs eight
seeds. The per-seed paired deltas it published are

```
aux        [+0.0211, +0.0316, -0.0487, +0.0368]   mean +0.0102  sd 0.0398  sem 0.0199
tri_split  [+0.0342, +0.0395, -0.0408, +0.0145]   mean +0.0118  sd 0.0367  sem 0.0184
```

against a standing bar of +0.02. The standard error is as large as the bar, so that experiment cannot separate +0.02 from zero.
This is the only route the project has recorded as closed on an instrument its own pre-registration declared inadequate, and
this phase measures it properly rather than leaving the record as it stands.

## What 30 seeds means here, stated because it is a substitution

Only eight pretrained checkpoints exist. `phase266c` loops `range(8)`, and in Phase 349 seed `k` loads
`pretrain266_full_seed{k}.pt`, so thirty independent pretrainings are not available without twenty-two new pretraining runs,
which is a far larger spend than this measurement is worth. This phase runs **thirty fine-tuning seeds over those eight
checkpoints**, with `checkpoint = seed mod 8`. The seed still drives the early-stopping split through
`RandomState(1000 * seed + f)` and the torch and numpy initialisation and batch order, so all thirty runs differ. What is shared
in groups of three or four is the pretraining randomness.

The comparison is paired at the seed, so an arm and `base` see the same checkpoint and the same early-stopping split and
checkpoint identity cancels in the delta. The residual concern is correlation between deltas that share a checkpoint, and it is
handled by reporting a bootstrap clustered on the eight checkpoints beside the naive interval. **The clustered interval is the
primary**, because it is the conservative one. If the two disagree the phase reports the clustered one and says so.

## Arms

`base`, `aux`, `tri_split`, exactly Phase 349's definitions. `build_nb352.py` patches Phase 349's builder rather than restating
the model, so the arms cannot drift. `aux_mean` stays as the free diagnostic it was.

## Primary endpoint

Pocket success@1 on the deployment-matched CV instrument, deployed probability, paired per seed, `tri_split` against `base`.
`tri_split` is the primary because it had the higher mean on Phase 349's screen, which is an independent four seeds and not part
of this measurement; `aux` is reported as a secondary replication. Adoption requires the clustered 95% lower bound to exceed
zero. Position against the standing +0.02 bar is reported separately, since clearing zero and clearing the bar are different
claims.

## Guards, unchanged from Phase 349

Success@3 not below -0.01 and pooled PR not below -0.01. An arm that fails a guard is not adopted whatever success@1 does.

## Pre-registered variance decomposition

Reported whatever the outcome: the sd of the paired delta over thirty seeds, split into a between-checkpoint and a
within-checkpoint component, and the realised standard error of both kinds. The project currently carries Phase 349's 0.023,
which is the spread of base's absolute success@1 and not the spread of the quantity any comparison actually uses. This phase
replaces it with a measured number so the next pocket-ranking phase can size itself correctly.

## Expected precision, and the honest range

At sd 0.038 over thirty seeds the naive standard error is 0.0069, which resolves the bar. If the between-checkpoint component
dominates, the clustered standard error is as large as 0.038 / sqrt(8) = 0.0134, which does not. Which of these holds is not
known in advance and is itself one of the pre-registered outputs. The phase will state its realised precision before its
verdict.

## Kill criterion

If the clustered lower bound includes zero, the route is closed with an adequate instrument and recorded as closed, replacing
Phase 349's under-powered closure with a real one. If a guard fails, the arm is rejected regardless.

## What this phase cannot do, recorded in advance

At four seeds success@3 was -0.0016 for `aux` and -0.0026 for `tri_split`. The 0.693 strict top-3 and the 80% goal are stated
in success@3, not success@1. A confirmed success@1 gain therefore does not move the headline; it moves the first pick the
released tool shows a user, which is a real but different thing. No number from this phase will be reported as progress toward
0.80.

## Cost and quota

3 arms by 30 seeds by 4 folds is 360 fits. Phase 349's own wall clock was 48 fits in 83 minutes, 1.73 minutes per fit, so about
10.4 GPU hours. Split into three kernels of ten seeds each, about 3.5 hours apiece, to stay inside both the 12 hour kernel cap
and the notebook's own 11 hour budget guard. That is within one week of the 30 hour quota. The quota is not circumvented: if a
push is refused for quota, the phase waits for the reset.

## Analysis code frozen before the data

`analyze352.py` was written and its mechanics tested on a stand-in third shard while the real shard 2 was still on the GPU, so
the estimator, the two intervals, the decomposition and the guard arithmetic were all fixed before thirty seeds existed. The
stand-in was a renumbered copy of shard 1 and its intervals are therefore meaningless; only its control flow was being checked.
