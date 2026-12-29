# Phase 411 results — the guard limb is recoverable, and it was never the binding constraint

Pre-registered in `prereg411.md` (`874f623`, corrected before any code at `ed550c3`); script
`sweep411.py` committed at `ea815c6` before any result existed. Artifact:
`out/phase411_truncate.json`. No GPU, no training; 280 cells, under a minute.

## 1. Gates

| gate | state |
|---|---|
| G1 — `m = none`, mode `after`, reproduces Phase 408's depth-3 at every K and population to 1e-12 | **PASSED** |
| G2 — truncation is a subset, sizes are `min(m, full)`, mode `after` preserves the selection order (0 violations) | **PASSED** |
| G3 — `0.8 * p20` equals Phase 408's stored guard threshold at every population, to 1e-12 | **PASSED (version 2)** |

**G3 version 1 failed, and the fault was a fabrication of mine.** I hardcoded four reference
thresholds and compared them against the **raw** `p20`, when Phase 408 stores `0.8 * p20`. Worse, two of
the four constants — `strict114 0.3165204678362573` and `testother166 0.3466867469879518` — were
**full-precision digits I invented** for values I only knew to four decimal places. The true stored
values are `0.3164912280701755` and `0.3467469879518073`. The guard applied inside the sweep was always
correct (it computes `0.8 * p20` itself, and that matches Phase 408 exactly at all four populations),
so no result moved: the 280 cells are **bit-identical** between version 1 and version 2. Version 2 reads
the thresholds out of Phase 408's artifact instead of retyping any constant, which removes the error
class rather than patching the instance. The invented constants appeared nowhere else in the repository;
the four-decimal forms in the write-ups are correct roundings.

## 2. The result, CV 760, depth 3, mode `after`

`grow`, `d = 12`, `min_size = 3`, ranked by summed probability as shipped. Baseline **0.6947**,
precision threshold **0.3037**.

| K | m | success@3 | delta | precision | size | shown | guard |
|---|---|---|---|---|---|---|---|
| 30 | none (shipped) | 0.6947 | — | 0.3299 | 10.1 | 26.7 | PASS |
| 30 | 15 | 0.6961 | +0.0013 | 0.3403 | 9.3 | 24.9 | PASS |
| 40 | none | 0.7105 | +0.0158 | 0.2867 | 11.6 | 34.0 | prec |
| **40** | **15** | **0.7118** | **+0.0171** | **0.3041** | 10.3 | 30.2 | **PASS** |
| 40 | 12 | 0.7053 | +0.0105 | 0.3143 | 9.2 | 27.2 | PASS |
| 60 | 15 | 0.7145 | +0.0197 | 0.2618 | 12.3 | 36.8 | prec |
| 60 | 8 | 0.7092 | +0.0145 | 0.3044 | 7.8 | 23.3 | PASS |
| 120 | 8 | 0.7066 | +0.0118 | 0.2943 | 8.0 | 23.9 | prec |

**No cell clears the +0.02 bar.** The best guard-passing cell is `K=40, m=15` at **+0.0171**; the cell
that would clear it, `K=60, m=15` at +0.0197, fails precision by 0.042 and is not recoverable.

## 3. Verdicts

**V1 — HELD.** The precision limb *is* recoverable at K = 40, at `m = 15`. My pre-run correction
predicted `m` near 10-12 and over-corrected: m = 15 suffices, cutting residues shown from 34.0 to 30.2
and precision from a 0.0170 deficit to a 0.0004 surplus.

**V2 — HELD, almost exactly.** I predicted the best guard-passing cell would land at 0.700-0.712,
+0.005 to +0.017. It landed at **0.7118, +0.0171** — the top edge of the predicted interval.

**V3 — REFUTED by one chain.** I predicted truncation cannot improve the shipped K = 30 cell. It gains
**+0.0013** at `m = 20` and `m = 15` (0.6961). One chain in 760, so the substance of the prediction held
and its absolute form did not.

**V4 — REFUTED, and this is the finding I did not expect.** I predicted success@3 would decay
monotonically in `m`. It **rises** before it falls, at *every* K >= 40: K=40 0.7105 -> 0.7118,
K=80 0.7053 -> 0.7092, K=120 0.6921 -> **0.7066**. Truncation does not merely trade accuracy for
precision — it *adds* DCC hits. The mechanism is in Phase 327's own code: the pocket centre is the
**probability-weighted** mean, so discarding a pocket's lowest-probability members pulls its centroid
toward the high-probability core, which sits nearer the site. At K = 120 truncation to 8 residues
recovers +0.0145 of success@3 over the untruncated pocket.

## 4. The decision, and the standing item it closes

**No cell is adoptable** under the rule fixed in Section 4 of the pre-registration: +0.02 on CV with
the guard. The shipped configuration stands.

The second branch of that rule fires. The limb is recoverable, so **the precision limb was never the
binding constraint — the ranking was**, exactly as Phase 409 concluded. The standing "audit the guard's
precision limb" item, open since Phase 408, is **closed as answered**: the limb is a residues-shown cap,
it can be satisfied at larger K by capping what is displayed, and satisfying it does not produce an
adoptable gain. Phase 337's P2Rank union, Phase 408's budget and Phase 409's high-K ranking were not
rejected by an unjust guard.

## 5. Three things worth keeping, none of them adoptable

**The winning cell's guard margin is 0.0004.** Precision 0.3041 against a 0.3037 threshold. Phase 397
measured reseed variance of up to 0.0263 in success@3 on this model; a guard verdict resting on four
ten-thousandths is not robust to a reseed, and the same cell **fails** the guard on strict114
(0.3139 vs 0.3165) and test-other (0.3441 vs 0.3467) while passing on CV and the clean 37. I am not
presenting +0.0171 as a banked gain.

**The cell that passes everywhere is worse on the cryptic sets.** `K=40, m=12` passes both limbs on all
four populations with room to spare, gains +0.0105 on CV, and *loses* -0.0175 on strict114 and -0.0270
on the clean 37. The comfortable cell and the good cell are different cells.

**Truncation at the shipped K is a free cost reduction.** `K=30, m=15` shows **24.9** residues instead
of 26.7 — 7% less to inspect — at success@3 equal or better on all four populations (+0.0013 CV, +0.0000
strict114, +0.0000 clean 37, +0.0000 test-other) and higher precision everywhere. It is not an
improvement in the metric and it is not adoptable under the bar, but it is a strict Pareto improvement
in what the user reads.

## 6. Context this phase does not change

Phase 380 already found guard-passing cells far better than anything here — candidate A,
`grow_K30_d6_m2`, reaches CV **0.7803**, strict114 0.7544 and clean 37 **0.7027**, while showing 24.0
residues, *fewer* than the shipped 26.7. It is not adopted because it is measured at **depth 12**, a
twelve-pocket shortlist rather than a three-pocket answer, and its success@1 falls from 0.572 to 0.361
on test-other. Everything in this phase is at **depth 3**, like for like with the shipped configuration.
The comparison is worth keeping visible: at a twelve-pocket budget the project already reaches 0.70 on
the clean cryptic chains, and the gap to 0.80 at depth 3 is a ranking gap, not a detection gap.

As stated in Section 5 of the pre-registration before running: truncation cannot touch coverage. The 14
of 37 clean cryptic chains whose site is not in the candidate pool at K = 30 remain misses at every m.
Those chains need better residue probabilities, which is the encoder.
