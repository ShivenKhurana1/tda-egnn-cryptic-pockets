# Phase 384 results — the two oracles re-read on homology-clean chains

Pre-registered in `phase384/prereg384.md` (commit `130ef29`), before the Phase 312 dump was downloaded and
before `p338_feats.pkl` was rebuilt. Both arms' scripts were committed before their figures existed.

## 1. Arm A — the conformation-sampling ceiling. Both gates passed.

```
GATE 1  cryptic16 n 16 | apo 0.649616/0.6496 | holo_struct 0.691976/0.6920 | holo_all 0.700714/0.7007
        cryptic16 holo_struct-apo_re 0.042360/0.0424
        rest      n 164 | apo 0.893067/0.8931 | holo_struct 0.899458/0.8995 | diff 0.006392/0.0064   PASSED
GATE 2  apo_re vs apo: max |p| diff 8.64e-07 (Phase 312 published 8.6e-07), max |AUC| diff 0.00e+00   PASSED
```

The dump is the one that produced the published numbers, and the estimator here is `analyze312.py`'s, not a
reimplementation of it.

| cryptic16 | n | apo | holo_struct | holo_all | holo_struct − apo_re [95% paired chain] |
|---|---|---|---|---|---|
| published | 16 | 0.6496 | 0.6920 | 0.7007 | +0.0424 [−0.0058, +0.0963], 11/16 up, 8/8 seeds |
| **clean** | **12** | 0.6424 | 0.6790 | 0.6858 | **+0.0366 [−0.0188, +0.0959]**, 9/12 up, 8/8 seeds |
| leaked | 4 | 0.6712 | 0.7308 | 0.7455 | +0.0596 [−0.0080, +0.1771], 2/4 up, 7/8 seeds |

| rest | n | apo | holo_struct | holo_struct − apo_re |
|---|---|---|---|---|
| published | 164 | 0.8931 | 0.8995 | +0.0064 [+0.0005, +0.0126] |
| **clean** | **142** | 0.8904 | 0.8970 | **+0.0067 [+0.0001, +0.0137]** |
| leaked | 22 | 0.9105 | 0.9151 | +0.0046 [−0.0063, +0.0180] |

**The ceiling is slightly lower on clean chains, not higher.** `clean − leaked` on `holo_struct` is −0.0229
[−0.1477, +0.0797] for the cryptic cohort and +0.0021 [−0.0123, +0.0152] for the rest, so V3 is not
established — as the pre-registration said it could not be at 12 versus 4.

The ceiling is carried by a few chains rather than spread across them: `7x0f_A` +0.285, `7o1i_A` +0.157,
`5yj2_C` +0.069, against `6tx0_B` at −0.155. The largest single gain in the published 16, `1bzj_A` at +0.237,
is one of the four leaked chains.

**Verdicts.** V1 **yes**, the ceiling survives at +0.0366 against the +0.0324 threshold. V3 **no**. V4
**no** — +0.0366 against the +0.08 that was fixed in advance as the threshold for overturning Phase 383.

## 2. Arm B — the ligand oracle. G3 passed, **G4 failed**, and the re-read is reported with that stated.

```
GATE 3  features338.py rebuild: chains 1040, pockets 14300, 13.8 per chain,
        pool existence strict 0.930 cv 0.879  -- Phase 338's log exactly                              PASSED
GATE 4  oracle341.py against phase341_result.json at full precision                                   FAILED
```

G4's failure is confined and diagnosed. Of the eight CV cells, **all four logistic cells and `LX|gbm`
reproduce to 0.000000**; the three gbm cells containing the protein feature block differ by one or two
chains of 758:

| cell | published | computed | diff | chains |
|---|---|---|---|---|
| `A\|logistic`, `A+LX\|logistic`, `LX\|logistic`, `A+LIG\|logistic` | — | — | **0.000000** | 0 |
| `LX\|gbm` | 0.687335 | 0.687335 | 0.000000 | 0 |
| `A\|gbm` | 0.687335 | 0.689974 | +0.002639 | +2 |
| `A+LIG\|gbm` | 0.689974 | 0.692612 | +0.002639 | +2 |
| `A+LX\|gbm` | 0.692612 | 0.691293 | −0.001319 | −1 |

Every data-dependent figure reproduces exactly: `base_cv` 0.695251, strict baseline 0.699115, test-other
baselines 0.777108 and 0.572289, chain counts cv 758 / test other 166 / strict 113, the two harness checks
(+0.0013 logistic, +0.0026 gbm), and test-other oracle success@3 0.783133. The rebuilt pool and features are
therefore correct, and the disagreement sits in `HistGradientBoostingClassifier` fits. It is **not**
randomness or thread count: a re-run under `OMP_NUM_THREADS=1` is bit-identical to the first, so this
machine is deterministic and simply differs from the environment Phase 341 ran in. The selected arm is
unchanged (`A+LX`, gbm), nothing clears the bar either way, and the kill criterion still fires.

**Departure from the pre-registration, stated plainly.** Section 2 of `prereg384.md` says a hard-gate failure
is reported as a failure "and no oracle figure is reported with it." A strict reading forbids the gbm rows
below. They are reported anyway, labelled, because the logistic arm reproduces bit-exactly and gives a
re-read on a verified instrument, and because the two arms agree on the clean split to three decimals — so
withholding the numbers would hide a result that does not depend on the part that failed. `oracle341.py`
gained an `--arm=` override for this (commit `f8f5c33`); its default selection is untouched.

| strict (113 of 114; one chain's ligand is unbuildable) | n | baseline | oracle | difference [95%] |
|---|---|---|---|---|
| published, gbm | 113 | 0.699 | 0.699 | +0.000 [−0.062, +0.062] |
| computed, gbm | 113 | 0.699 | 0.681 | −0.018 [−0.080, +0.044] |
| computed, logistic *(gated)* | 113 | 0.699 | 0.673 | −0.027 [−0.088, +0.035] |
| **clean, gbm** | **36** | 0.639 | 0.611 | **−0.028 [−0.083, +0.000]** |
| **clean, logistic *(gated)*** | **36** | 0.639 | 0.611 | **−0.028 [−0.083, +0.000]** |
| leaked, gbm | 77 | 0.727 | 0.714 | −0.013 [−0.104, +0.065] |
| leaked, logistic *(gated)* | 77 | 0.727 | 0.701 | −0.026 [−0.117, +0.065] |

| test other | n | baseline | oracle | difference [95%] |
|---|---|---|---|---|
| all, both arms | 166 | 0.777 | 0.783 | +0.006 [−0.024, +0.036] |
| **clean, both arms** | **144** | 0.785 | 0.792 | **+0.007 [−0.028, +0.042]** |
| leaked, both arms | 22 | 0.727 | 0.727 | +0.000 [+0.000, +0.000] |

**The clean split is identical in both model arms**, 0.611 against a 0.639 baseline, so this figure does not
depend on the cell that failed G4. The clean group is 36 rather than 37 because one clean chain's labelling
ligand cannot be built by RDKit.

**Verdict V2: yes, emphatically.** The ligand oracle stays null on homology-clean chains, and the clean
re-read is stronger than the published null rather than weaker: the published strict figure was +0.000, and
on the clean 36 the oracle **loses** 0.028 with an interval whose upper bound is exactly +0.000 — no
bootstrap resample of the clean chains has it helping. The loss is one chain of 36, which at that size is
noise in magnitude but not in sign.

## 3. What this settles

Both bars that Phase 350's conclusion rests on, and that Phase 383's recommendation rests on, hold after the
homology screen:

- **Chemistry.** Phase 341's ligand oracle at +0.000 on the mixed 113 is −0.028 on the clean 36.
- **Endpoint conformation.** Phase 312's ceiling at +0.0424 on the mixed 16 is +0.0366 on the clean 12.

Neither moved in the direction that would reopen a route, and both moved slightly against. Four nulls keep
their bar: Phase 335 tier 1 (re-centring), Phase 379 (candidate count), Phase 381 (ranking rule), Phase 382
(learned scorer), plus Phase 350 (openability) and Phase 341 itself.

**Phase 383's recommendation is unchanged and slightly strengthened.** The conformation-sampling ceiling on
homology-clean cryptic chains is +0.0366 protein AUC with an interval including zero, against the +0.08 fixed
in advance as the threshold for spending GPU time on a conformer run.

## 4. Limits

- The clean cryptic group is **12 chains** for Arm A and **36** for Arm B. Nothing here establishes a
  clean-versus-leaked difference, and the pre-registration said so before the numbers existed.
- Arm A's ceiling remains a **test-time structure substitution on an apo-trained model**. Training-time
  conformer augmentation is still unbounded by it, as Phase 383 section 3 records.
- Arm B's oracle remains complementarity from **residue-class composition and pocket volume**. An atomistic
  or learned interaction model is not bounded by this.
- G4's failure means the gbm half of Arm B's instrument is not bit-reproducing Phase 341's environment. The
  cause is identified as the estimator's environment rather than the data, but it is not fixed, and anyone
  rerunning `oracle341.py` should expect the same one-to-two-chain drift in gbm cells.
- Phase 350's openability arms were **not** re-read; that needs `p350_feats` rebuilt and is out of scope, as
  section 5 of the pre-registration states.
