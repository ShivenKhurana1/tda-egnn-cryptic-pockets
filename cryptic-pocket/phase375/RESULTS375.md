# Phase 375 — the rest of the repository re-read. Phase 370's headline coefficient does not survive.

Pre-registered in `prereg375.md`. Re-read only: every number comes from per-chain artifacts already on
disk, nothing was fitted and no kernel was run. Each site reproduced its published figure with the old
flags before the corrected split was reported; **all four gates passed.**

## 1. What was found, and what could be re-read

Searching the repository for `phase277c_homology`, `csb_leak` and `cbtest_leak` turned up eight downstream
sites beyond the four phases Phase 374 already corrected. Five are re-read here; three cannot be.

Of the 98 benchmark chains, **9 flipped clean**: `1AZ5_A`, `1E4D_A`, `1GOU_A`, `1I9I_H`, `1J31_A`,
`1LKF_A`, `1U73_A`, `1WUV_A`, `3OQ7_A`. Clean group 16 → **25**.

## 2. A1 — Phase 277d, protein-level csb98 (8 seeds)

| | all 98 | clean, old flags (16) | **clean, corrected (25)** | leaked (73) |
|---|---|---|---|---|
| protein ROC-AUC | 0.8249 | 0.7403 | **0.7777** | 0.8411 |
| protein PR-AUC | 0.4763 | 0.3744 | **0.3989** | 0.5028 |

Chain bootstrap on the 8-seed mean: ROC difference **−0.063 [−0.134, +0.006]**, PR difference −0.104
[−0.214, +0.009]. Neither clears zero. On the published flags this contrast was the basis for reading the
external-benchmark number as homology-inflated; **it no longer is, at this instrument's power.**

## 3. A2 — Phase 369's residue predictions, re-split

| | all 98 | clean, old (16) | **clean, corrected (25)** | leaked (73) |
|---|---|---|---|---|
| pooled ROC | 0.8669 | 0.7823 | **0.8127** | 0.8829 |
| pooled PR | 0.4123 | 0.3554 | 0.3516 | 0.4316 |
| per-protein ROC | 0.8487 | 0.7376 | **0.7898** [0.722, 0.854] | 0.8689 |

Gate: reproduced Phase 369's stored `pooled_roc` 0.8669 and `per_protein_roc` 0.8487 to four decimals.

The per-protein clean-minus-leaked difference is **−0.079 [−0.156, −0.004]**, MW p=0.015 — still clear of
zero, and still the strongest direct evidence that homology helps. Phase 374 reported the same figure;
this adds the pooled view, which moves the same way.

## 4. A3 — Phase 326's failure analysis

| flags | clean | leaked | difference | MW p |
|---|---|---|---|---|
| old (16 vs 82) | 0.7600 | 0.8747 | −0.1147 [−0.2028, −0.0305] | 0.0062 |
| **corrected (25 vs 73)** | **0.8030** | 0.8741 | **−0.0711 [−0.1446, +0.0001]** | 0.026 |

Worth stating rather than rounding past: the bootstrap interval's upper bound is **+0.0001** while
Mann-Whitney gives p=0.026. The two tests disagree about whether this clears zero, which is what a result
sitting exactly on the boundary looks like. By this repository's own rule — the bootstrap interval — it
does not.

## 5. A4 — Phase 370's adjusted coefficient does not survive. This is the phase's headline claim.

Phase 370 §1 reports that the homology effect "survives adjustment for everything else measurable" with
a coefficient of **+0.1312 [+0.0357, +0.2296]**, and concludes "a training homolog is worth about +0.13
ROC-AUC on a cryptic chain". That sentence has been quoted forward through Phases 371–373.

| | coefficient on "has training homolog" | |
|---|---|---|
| old flags, 82 with a homolog | +0.1312 [+0.0357, +0.2296] | survives |
| **corrected flags, 73 with a homolog** | **+0.0711 [−0.0140, +0.1560]** | **does NOT survive** |

Same model, same covariates, same 98 chains, same seed, same 20,000 resamples — only the flags differ.
**The adjusted effect is halved and no longer clears zero.** So the correct statement is now: the
*unadjusted* within-cohort homology effect survives at −0.079 [−0.156, −0.004] (§3), and once label
density, chain length and crypticity severity are controlled for, **it is no longer demonstrable**. Not
that it is zero — at 25 against 73 the adjusted interval is ±0.085 wide — but "worth about +0.13" is not
supportable and should not be quoted again.

Crypticity severity remains worth nothing: `apo_voxels` +0.0002 under either flag set. That part stands.

## 6. A5 — a stale flag inside a published data file

`phase326/p326_rows.json` stores a `clean` field on its 98 benchmark rows. It is the Phase 277c value and
**9 of the 98 are now wrong**. `phase327/p327b.json` stores `clean: null` everywhere, so it carries no
stale flag but also no usable one.

Rather than rewrite published records, this phase adds **`phase375/corrected_clean_flags.json`**: the
Phase 374 value for all 280 chains of both instruments, keyed exactly as those two files key their rows,
including the CryptoBench chains whose field was left null. Anything reading `clean` from
`p326_rows.json` should read this instead.

## 7. What could not be re-read, and one real gap

> **B1 and B2 closed, Phase 377.** The scoring run was done against both dumps. Phase 277d's pooled csb
> `[clean]` is **0.7844 on 25 chains** (was 0.7573 on 16) and its protein ROC is **0.7777**, reproducing
> this section's csv-derived value exactly from an independent route. Phase 311's `csb_cryptic_clean` is
> **0.8011** (was 0.7730) and its `pocketminer_clean` **falls to 0.8772** (was 0.9469), below its own
> all-chain 0.9261. See `phase377/RESULTS377.md`.

- **B1, Phase 277d's pooled residue metrics on the clean subset** (`phase277_csb_pooled_per_seed.csv`,
  pooled ROC 0.7573 on 16 chains). Needs Phase 277d's residue predictions, which are off this machine.
  Its protein-level counterpart is §2 above, and it moved from 0.7403 to 0.7777, so the pooled figure
  will move similarly.
- **B2, `phase311_summary.json`** stores `csb_cryptic_clean` and `pocketminer_clean` as aggregates only.
> **B3 closed, Phase 376.** The re-screen ran: **26 of 35 leaked, not 29**, and the clean group is **9
> chains, not 6** — `2zkuB`, `4ape` and `4v38A` flip, each leaked solely on a witness among the 335
> removed chains. All three gates passed, including a cross-kernel check that reproduced Phase 374's
> 73/98 exactly. The corrected *metrics* are still not available: Phase 277d's and Phase 311's residue
> predictions are off this machine and were not estimated. See `phase376/RESULTS376.md`.

- **B3, `pm_leak` — the PocketMiner flags, and this is the one real gap.** 35 chains, 29 leaked, 6 clean,
  produced by the same Phase 277c screen against the same 7,339-chain pool, and **never re-screened**:
  those queries were not in the Phase 374 run. Phase 277d reports `[clean] 6 proteins, pooled ROC 0.9198`
  and Phase 311 reports `pocketminer_clean` on the same 6. The direction is known — the training side only
  shrinks, so the clean group can only grow from 6 and `pm_leak` can only fall from 29 — but the size is
  not, and this phase does not guess it. Settling it needs one kernel run with those 35 sequences as
  queries, which is the same shape as the Phase 374 run.

## 8. Where the project stands after four corrections

| claim | as published | now |
|---|---|---|
| cryptic top-3 success, homolog-free | 0.693 → 0.531 → 0.500 | **0.622 [0.459, 0.784]**, n=37 |
| cryptic residue AUC, homolog-free | 0.828 → 0.709 → 0.700 | **0.753**, n=37; pooled across cohorts **0.740** |
| homology's worth on a cryptic chain | **+0.13 adjusted** | **+0.071 [−0.014, +0.156], not demonstrable** |
| homology's share of the cohort gap | 52% | 28% |
| csb98 homology-clean per-protein AUC | 0.738 (n=16) | **0.790 (n=25)** |
| general (test-other) top-3, homolog-free | 0.777 | 0.785, n=144 — unmoved by any correction |

The pattern across Phases 374 and 375 is consistent: **every homology effect in this repository is real
but roughly half the size it was reported at**, and two of them have stopped clearing zero. The 335-chain
pool error inflated all of them in the same direction.

## Files

`prereg375.md`, `audit375.py`, `p375_audit.json`, `corrected_clean_flags.json`. Amended in place:
`phase277/results/phase277_analysis.txt`, `phase369/RESULTS369.md`, `phase370/RESULTS370.md`.
