# Phase 410 results — the structural pocket ranker does not convert the coverage

Pre-registered in `prereg410.md` (commit `580b9ef`) before any fitting; script `model410.py`
committed at `8a82a4d` and trimmed at `7879298`. Artifact: `out/phase410_ranker.json`.
Run time 133.5 min, CPU, 4 threads.

## 0. The question

Phase 408 showed the candidate pool reaches 0.8355 on CV at K=120 while success@3 sits at 0.6921.
Phase 409 showed that neither 16 label-free ranking rules nor Phase 382's learned scorer converts any
of that. Both were built on the same object: 27 hand-made scalars and a monotone function of residue
probability. This phase tested the last untested object in the pocket stage — a ranker that reads the
pocket as a **geometric set of residues**, with per-residue atom counts, atomic radius of gyration and
burial at four shells, through three E(3)-invariant message-passing layers.

## 1. Gates

| gate | state | evidence |
|---|---|---|
| G1 — `sum` reproduces Phase 408/409 depth-3 at every K and population, 1e-12 | **PASSED** | in-run |
| G2 — no chain key on both sides of any fold | **PASSED** (both geometries) | in-run |
| G4 — oracle@1 equals pool reach at every geometry | **PASSED** | in-run |
| G5 — arm A reproduces Phase 409's logreg and HGB figures exactly | **PASSED** | verified by hand, see below |
| G3 — the shuffled-label control | **passes as pre-registered; the script reported FAILED** | see below |

**G5 was named in the pre-registration and the script never implemented it.** That is my omission,
not a change of plan. Checked by hand afterwards against `phase409/out/phase409_scorer.json`: all
eight figures (2 geometries x logreg/HGB x depth 1/3) match to 1e-12 —
K=30 logreg 0.5197368421053 / 0.6907894736842, HGB 0.5078947368421 / 0.6921052631579;
K=120 logreg 0.4802631578947 / 0.6894736842105, HGB 0.4736842105263 / 0.6868421052632.
So arm A is Phase 382's protocol exactly, and the arm comparison is between arms, not code paths.

**G3 disagrees with itself.** The pre-registration states the condition one-sidedly — the shuffled arm
"gains at most 0.02 at depth 3 on CV". The script coded it two-sidedly, `abs(gap) <= 0.02`. The
shuffled arm's gain is **-0.4079** (0.2842 against `sum` 0.6921), which satisfies the pre-registered
condition and fails the script's. As pre-registered, **G3 passes**: a model trained on targets permuted
within each chain cannot find the site, so the pipeline is not leaking. The script's two-sided form was
wrong for what the control is for, and I am recording that rather than quietly adopting the reading
that suits me.

## 2. The arm decomposition — the result

CV 760, out-of-fold, `GroupKFold` by chain, depth 3:

| | K=30 (guard passes) | K=120 (primary) |
|---|---|---|
| `sum` (shipped) | **0.6947** | **0.6921** |
| pool reach | 0.7118 | 0.8355 |
| headroom | +0.0171 | **+0.1434** |
| A — 27 scalars, classifier (logreg) | 0.6908 (-0.0039) | 0.6895 (-0.0026) |
| A — 27 scalars, classifier (HGB) | 0.6921 (-0.0026) | 0.6868 (-0.0053) |
| B — 27 scalars, listwise | 0.6908 (-0.0039) | 0.6888 (-0.0033) |
| **C — structural set, listwise** | 0.6921 (-0.0026) | **0.6487 (-0.0434)** |
| C, shuffled labels | — | 0.2842 |

**Nothing beats `sum` at depth 3, at either budget, on any population.**

| K=120, depth 3 | `sum` | reach | B | C |
|---|---|---|---|---|
| strict 114 | 0.7018 | 0.8421 | 0.6842 (-0.0175) | 0.6140 (-0.0877) |
| clean 37 | 0.6486 | 0.7838 | 0.6216 (-0.0270) | 0.5270 (-0.1216) |
| test-other 166 | 0.7711 | 0.8916 | 0.7651 (-0.0060) | 0.7259 (-0.0452) |

## 3. Verdicts against the predictions

**V1 — REFUTED on sign; the bound held.** `C - A` at depth 3 on CV, K=120, is **-0.0408**. I predicted
+0.00 to +0.03. The half of the prediction that mattered for the decision — that it would not clear
+0.02 — held, but it held by the structural ranker being four points *worse* than Phase 382's scalars,
not marginally better.

**V2 — held literally, and vacuously.** `B - A` = **-0.0007**, `C - B` = **-0.0401**. On the signed
comparison I wrote, `B - A > C - B` is true, so the prediction passes; but it passes because the
objective contributes **nothing at all** and the representation contributes a large negative, not
because the objective does the work. I predicted the objective would contribute positively. It did not.
The listwise loss is worth 0.0007 of success@3 — one chain in 1,500.

**V3 — REFUTED.** I predicted the shuffled arm within +/-0.01 of zero. It lands at 0.2842, a gain of
-0.4079. My reasoning was wrong in a specific way: I assumed a model trained on noise would fall back
to something `sum`-like, but the arms do not rank by `sum` at all — they rank by their own learned
score, and with no usable target that score is near-arbitrary. For scale, Phase 408's uniformly-random
ranking of the same pockets gives 0.1895 at K=120, so the shuffled arm retains a weak residual
ordering from its features while finding nothing about the site.

**V4 — HELD, at the limit.** I predicted the best arm would leave more than 70% of the +0.1434
headroom uncollected. Every arm is below `sum`, so **100% is uncollected** and the best arm is
negative against the shipped baseline.

## 4. What the shape of the failure says

Arm C's deficit **grows with the budget**: -0.0026 at K=30, -0.0434 at K=120, against the same
architecture, the same 20 epochs and the same two seeds, with 2,301 and 7,511 training pockets. A
representation that is merely uninformative does not degrade as candidates are added; one that is
under-trained for the harder discrimination does. Per-seed spread at K=120 is small where it matters
(CV depth-3 sd 0.0013) and larger on the small populations (clean 37 depth-3 sd 0.0405, about 1.5
chains), so the CV figures are not seed artefacts.

Phase 409's dissociation reappears in arms A and B: at K=120 they *help* at rank 1 (+0.0171 logreg,
+0.0066 B) and hurt at rank 3. Arm C hurts at both (-0.0822 at rank 1).

One fact worth keeping visible: at K=30 on the clean 37, `sum`@3 and pool reach are both 0.6216, so
there is no headroom at all and every arm ties at 0.6216. That geometry is the only one the guard
passes.

## 5. Limits, as pre-registered in Section 8

This is evidence against **this encoder trained this way**: ~40k parameters, 20 epochs, two seeds, 760
training chains, CPU only, pocket-level supervision from one hit per chain. It is not evidence against
structural pocket ranking in general, and Section 4's budget dependence is the reason to say so
explicitly. A larger model, a longer schedule, or pretraining on general pockets was not tested.

K=240 was dropped from the grid after a timing probe showed ~7 CPU-hours; its headroom (+0.1908) and
guard verdict are the same as K=120's. Seeds were cut from three to two and epochs from 30 to 20 for
the same reason. All four trims are recorded in the script.

No result in this phase was adoptable under any outcome: every K >= 40 cell fails the Phase 327 guard's
precision limb on CV, which Section 6 stated before the run.

## 6. Decision

The pre-registered rule: if C fails to clear +0.02 on CV at depth 3, the pocket stage is closed on its
last untested object. It fails by -0.0434 against `sum` and -0.0408 against Phase 382. **The pocket
stage is closed.** Grouping (Phase 380), ranking rules (381, 409), a learned scalar scorer (382, 409),
the budget (408) and now the representation have each been tested; none converts the 0.1434 of
coverage into top-3. The remaining routes change the **input** (test-time conformer generation, scoped
in Phase 383) or the **encoder** (fine-tuning, which every feature here is frozen with respect to).
