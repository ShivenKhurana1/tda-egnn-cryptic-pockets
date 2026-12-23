# Phase 398 — the pocket stage is closed: geometry is guard-bound, ranking is pool-exhausted

Answers `prereg398.md`. All five gates passed. **No configuration improves the cryptic instrument.** Two
independent reasons, each measured on more than one training run for the first time:

1. **Geometry is guard-bound.** Of 168 cells, 84 pass the Phase 327 guard on both CV runs. Of those 84,
   **exactly one** has a positive mean Delta success@3, at **+0.0053** — half the adopted cell's own
   reseed net (0.0105) and a quarter of the bar. Every cell that beats the adopted cell by a real margin
   does so by showing more residues, which is what the guard exists to catch.
2. **Ranking is pool-exhausted.** On the clean-pool runs B and C the candidate pool's reach **equals**
   success@3 exactly (gap +0.0000): every pocket that is a hit is already inside the top 3. No
   re-ranking rule can recover anything on those runs. The ceiling on re-ranking is +0.0000 on B,
   +0.0000 on C, +0.0263 on D, +0.0088 on A.

## Gates

```
GATE 4 PASSED -- every run carries the seeds it claims
reconstructed vs the pickle's own p: strict max |dp| 0 | cv max |dp| 0
GATE 1 PASSED -- reconstructing p from the dump reproduces records327 exactly
  cryptic run A  success@3 0.6929824561404 (published 0.6929824561404) | success@1 0.5 (0.5)
  cv run P       success@3 0.6947368421053 (published 0.6947368421053) | success@1 0.5223684210526
  cv run Q       success@3 0.6842105263158 (Phase 397c 0.6842105263158) | net -0.0105263157895
GATE 2 PASSED -- reproduces the published cryptic figures
GATE 3 PASSED -- reproduces the published CV figures
GATE 5 PASSED -- reproduces Phase 397c's reseeded CV figure and its net
```

So every difference below is a configuration difference or a seed difference, never a code difference.

## Stage 1 — selection on the CV 760, both runs

**Zero survivors. And zero cells clear the bar on a single run either: N1 = 0 on P and on Q.**

The binding constraint is the guard, not the bar. Of the 84 cells that fail it, **69 fail the precision
limb and 48 fail the size limb** (33 fail both). For the top cells it is precision alone:

| cell | s3 on P | s3 on Q | mean Delta | size | precision vs threshold | verdict |
|---|---|---|---|---|---|---|
| `grow_K60_d16_m2` | 0.7184 | 0.7132 | **+0.0263** | 19.4 (ok) | **0.2081 vs 0.3037** | guard FAIL |
| `grow_K60_d16_m3` | 0.7158 | 0.7105 | +0.0237 | 20.5 (ok) | 0.2086 vs 0.3037 | guard FAIL |
| `grow_K40_d12_m2` | 0.7118 | 0.7039 | +0.0184 | 11.5 (ok) | 0.2865 vs 0.3037 | guard FAIL |
| `grow_K30_d12_m2` | 0.6987 | 0.6908 | +0.0053 | 9.4 (ok) | 0.3284 vs 0.3037 | guard ok, below bar |
| **`grow_K30_d12_m3`** (adopted) | 0.6947 | 0.6842 | — | 10.1 | 0.3299 | — |

**`grow_K60_d16_m2` clears R1, R2 and R3**: +0.0237 and +0.0289, improving on both runs, above the bar
and above the reseed net. It is rejected by the guard alone — and not narrowly. Precision falls from
0.3284 to 0.2081, a **37% relative drop**, while mean pocket size doubles from 9.4 to 19.4. Pool reach
rises only from 0.7118 to 0.7382, so the extra hits come from showing more residues, not from finding
sites the pool was missing. **The guard is right to reject it, and the size limb alone would not have:
rejection comes entirely from the precision limb.**

Guard thresholds were computed **per run** from that run's own pooled top-20 precision (P 0.3037,
Q 0.3045, and on the cryptic runs A 0.3165, B 0.3109, C 0.3060, D 0.3095), not fixed across runs.

## Stage 2 — the cryptic 114, runs B, C, D

No survivor to confirm. The best guard-passing CV cell was carried for reporting only:

| | A | B | C | D | mean(B,C,D) | sign replicates |
|---|---|---|---|---|---|---|
| `grow_K30_d12_m2` | +0.0000 | +0.0088 | +0.0000 | +0.0000 | +0.0029 | **no** |

One chain on one run. The adopted cell's own spread over B, C, D is **0.6491–0.6754, range 0.0263,
sd 0.0134** — five times the candidate's mean effect.

**The pool-exhaustion finding, which is the structural one:**

| run | success@3 | pool reach | gap |
|---|---|---|---|
| A (published, 7,004 pool) | 0.6930 | 0.7018 | +0.0088 |
| B (clean pool) | 0.6491 | 0.6491 | **+0.0000** |
| C (clean, reseeded finetune) | 0.6754 | 0.6754 | **+0.0000** |
| D (clean, fresh pretrain) | 0.6579 | 0.6842 | +0.0263 |

Phase 379 found this on one run at the adopted geometry. It now holds on two of three clean-pool runs
**exactly**, and the largest gap on any run is 3 chains. Phase 381's ranking sweep and Phase 382's
learned scorer were both working inside a pool with nothing left in it.

## Stage 3 — NSE is MORE run-variable than top-3, not less

| run | NSE | censored | top-3 |
|---|---|---|---|
| B | 0.2371 | 0.149 | 0.6491 |
| C | 0.2583 | 0.175 | 0.6754 |
| D | 0.2643 | 0.184 | 0.6579 |

Relative spread across runs: **NSE 0.0564 vs top-3 0.0203** — NSE is nearly **three times** more
run-variable.

## My predictions: one held, two refuted, one vacuous

- **Held.** "Zero or one cell passes stage 1." Zero did.
- **Refuted, and it was the premise of the phase.** I predicted **N1/N2 >= 5** — that single-run
  selection admits at least five times as many cells as replication does. The truth is **0/0**: the
  guard blocks everything on *both* runs, so **the single-run protocol of Phases 379-382 would have
  reached exactly the same conclusion on this grid.** Section 0 of the pre-registration said this phase
  existed because single-run sweeping admitted selection noise. On the geometry grid it did not, and
  replication changed no decision here. What replication did add is smaller and worth stating honestly:
  it established that the one positive guard-passing cell is positive on *both* runs (+0.0039, +0.0066),
  which one run could not show — but at +0.0053 that changes nothing either way.
- **Refuted.** I predicted NSE would be less run-variable than top-3, reasoning from Phase 397c V4 that
  the instability lives in the distance threshold. That inference was wrong, and the error is now clear:
  V4 showed residue-level PR-AUC is stable while *thresholded* success churns, and I read "threshold-free
  is more stable" out of it. NSE is not threshold-free in the relevant sense — it is a continuous
  function of pocket membership and union size, so it inherits probability noise on every chain, whereas
  success@3 is a step function that most chains sit far from the edge of. Discretisation **stabilises**
  the population mean here. NSE's censoring rate also moves with the run (0.149 to 0.184), which feeds
  its spread directly. Phase 395 recommended lift for cross-population work; nothing here recommends NSE
  for cross-*run* work, and `phase395/RESULTS395.md` should be read with that added.
- **Vacuous.** "The cryptic 114 will disagree with CV on at least one survivor." There were no
  survivors, so this was never tested. Not held and not refuted.

## What this means for improving the cryptic system

**The pocket stage is closed as a source of improvement.** Geometry: the adopted cell is effectively at
the optimum of the admissible region, and the one admissible cell above it gains half a reseed. Ranking:
the pool is exhausted on two of three clean runs, so re-ranking has a ceiling of zero there. Together
these account for Phases 379, 380, 381 and 382 all landing just short — they were all searching a stage
with nothing in it.

Any real improvement to the cryptic figure therefore has to come from **earlier**: from the
probabilities, not from how they are grouped and ordered. The candidate pool must contain a hit before
any readout can show one, and on runs B and C it does not for 35 and 37 of the 114 chains.

## Limits

- **No model was trained.** This can only evaluate readouts of probabilities that already exist.
- **Two CV runs, three cryptic finetunes, two pretrainings, one training set, one split.** B and C share
  pretrain checkpoints under `seed % 8`, so only D is fully independent of B. Seed replication only.
- **168 cells x 2 runs is a large search.** No cell is called significant and no p-value is reported;
  R1-R3 exist to make a pass hard, not to make a p-value small.
- **Nothing is adopted or un-adopted by this phase.** It recommends no change to the deployed
  configuration, and the guard is left exactly as Phase 327 set it.
- The external-pretraining limit stands: ESM2-3B, ProtT5 and SaProt saw homologs of every chain here.
