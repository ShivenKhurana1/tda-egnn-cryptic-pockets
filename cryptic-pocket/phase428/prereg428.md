# Phase 428 pre-registration — re-rank fpocket's pockets with the residue probabilities

Written before any arm is computed. No GPU: `phase423/out/phase423a_fpocket.json` and
`p327_records.pkl` are both on disk.

## 0. The gap this closes, and how I know it is a gap

Phase 423 ran six fpocket arms and **every one of them keeps fpocket's own rank order** —
`score423.py`'s `fp_pockets` sorts by `z["rank"]`. The `_wctr` variants change only the pocket
*centre* to a probability-weighted one; they do not reorder. P2Rank got a rescored arm in Phase 395
(`p2rank_rescored`, clean-37 s3 0.4865 against raw 0.4324, a gain of +0.054). **fpocket never did.**

## 1. Why it is worth a phase

On the clean 37 the adopted pipeline's **success@3 equals its pool reach** (0.6216 = 0.6216), so the
ranking is saturated and only the candidate pool limits it. fpocket's pool is strictly larger:

| | clean 37 reach | CV reach | strict 114 reach | test-other reach |
|---|---|---|---|---|
| adopted stack | 0.6216 | 0.7118 | 0.7018 | 0.7831 |
| **FP-chain** | **0.6757** | **0.8342** | **0.7895** | **0.8494** |

Phase 423 also measured why fpocket does not convert it: its empirical druggability Score is built to
rank *apparent* pockets, and `cavity416.py` ranked by raw sphere count beat it by 0.153. The ranking
rule that does work on this problem is summed residue probability (Phases 381, 409, 410, 413, 414,
419 all failed to beat it).

## 2. Arms

All use fpocket's pockets from the `chain` arm, mapped to record residues by `score423.py`'s
coordinate join (0.2 A, unique), and differ only in ordering and membership.

- **F0** — fpocket's own rank order. *Reproduction of Phase 423's FP-chain; must match it exactly.*
- **F1** — ranked by **summed residue probability**, probability-weighted centre, untruncated.
- **F2** — F1, **truncated to the 9 highest-probability residues** per pocket. Phase 421's `L_trunc9`
  is the only arm in this project ever to pass both guard limbs, and fpocket's pockets are large
  (`shown3` 38.35 against the 25 cap), so truncation is the only route to a guard-legal arm.
- **F3** — F1 truncated to 12, to bracket F2 rather than tune on one value.
- **F4** — the **union** of fpocket's pockets and the adopted generator's, deduped, ranked by summed
  probability, truncated to 9, **at the adopted budget of 3 shown**. Phase 415's lesson applies: this
  arm is reported only beside its count- and size-matched random control.
- **R4** — the matched random control for F4, same candidate count and residue-set sizes, ranked at
  random. Fixed here, before F4 is computed, because Phase 414 reported a pooled gain without one and
  Phase 415 refuted it.

## 3. Gates

- **GATE A** — F0 reproduces `phase423_scored.json`'s `FP-chain` s1/s3/reach/prec3/size3/shown3 on all
  four populations, to 1e-12. Without this the join is not the published one and no arm means anything.
- **GATE B** — F1's pocket *membership* is identical to F0's on every chain; only the order and the
  centre may differ. Asserted by comparing sorted residue-index tuples.
- **GATE C** — every truncated arm's pockets are subsets of the untruncated ones.
- **GATE D** — the adopted reference reproduces the four published figures, as in Phases 419–423.
- **GATE E** — F4's random control draws the same number of candidates with the same size multiset.

## 4. The bar

An arm is adoptable only if it clears **both** guard limbs (mean top-3 size <= 25 **and** pooled top-3
precision >= the stored `guard_prec_threshold`) **and** beats the adopted configuration by **+0.02 on
the CV** **and** is not worse on any cryptic instrument, judged by exact McNemar from integer counts
(cv 528/760, strict114 79/114, clean37 23/37, testother166 129/166) — never from a stored float
literal, per the Phase 421 defect.

## 5. Predictions, stated before anything runs

- **F1 > F0** on every population. Summed probability is a better ranker than fpocket's Score; Phase
  423 showed even raw sphere count is.
- **F1 will not reach fpocket's reach.** Ranking cannot recover a pocket whose residues the
  probability map scores low, and that is the same failure the adopted pipeline has.
- **F1 and F3 fail the guard; F2 is the only arm with a chance at it.**
- **F4 will not beat the adopted configuration at a matched budget.** Phases 415 and 417 both found
  pooled generators tie or lose once the budget and the candidate count are controlled.
- **Nothing is adoptable.** Stated so that the opposite, if it happens, is a result and not a tuning
  artefact.
