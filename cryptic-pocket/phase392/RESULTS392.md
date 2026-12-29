# Phase 392 — Phases 246 and 247 rescored exactly, from their own checkpoints

**All eight gates passed, both kernels.** No retraining: `GATE 1 PASSED -- these ARE the published
checkpoints`, 100 checks at 1e-9 each (32 per-seed pooled DCC + 4 ensemble rates + 64
per-benchmark per-seed values), for both scales. Inference 5.7 and 6.0 minutes.

## 0. The error this phase corrects

I reported that neither phase saved a checkpoint, and a 3.7-GPU-hour retrain was authorised on that
basis. **The claim was false.** `build_nb_loc_scale.py` splices Phase 236's training cell and
rewrites only the filename, so the generated notebooks each carry
`torch.save(m.state_dict(), WORK/f"cache/loc24N_{arm}_seed{seed}.pt")` in cell 12. My
`grep torch.save phase246/build_nb_loc_scale.py` found nothing because the line is never a literal
in the builder. All 64 checkpoints exist; the rescore is six minutes and is **gateable**, which the
retrain could not have been. Corrected in `prereg391.md`, `RESULTS391.md`, both
`PHASE391_NOTE.txt` files and `NULLS.md` (commit `5fec516`).

Two safeguards followed from it. The arm definitions are **lifted out of each phase's own training
cell** (its preamble, cut at `ORIG_X`, asserted to contain `WORK`/`ARMS`/`TOPO_COLS`/`GEOM_COLS`/
`KEEP` and not the training loop) rather than retyped, so `KEEP` cannot drift from what trained the
checkpoints. And this run **saves the per-structure hit vectors** — per arm, per seed and
ensembled, 1,142 structures — the artifact whose absence made these two look unrecoverable.

## 1. V1/V2 — removing the residuals changes nothing

8-seed ensemble pooled DCC:

| | n | no-topo | full | geom | geom+topo |
|---|---|---|---|---|---|
| **246 published** | 1,142 | 0.5245 | 0.5394 | 0.5884 | 0.5937 |
| **246 residual-free** | 1,136 | 0.5238 | 0.5387 | 0.5880 | 0.5942 |
| **247 published** | 1,142 | 0.5166 | 0.5622 | 0.5630 | 0.5814 |
| **247 residual-free** | 1,136 | 0.5158 | 0.5607 | 0.5607 | 0.5801 |

Shifts: 246 −0.0008 / −0.0007 / −0.0004 / +0.0005; 247 −0.0008 / −0.0014 / **−0.0023** / −0.0013.
**My pre-registered expectation was "well under 0.002"; the largest is 0.0023**, marginally over.
The arithmetic bound is 6/1136 = 0.0053. No contrast changes sign, though at 3B `geom − full` moves
from +0.0009 to exactly +0.0000.

So, as at 35M: **the Phase 246/247 figures were already on a clean benchmark, and that is now
verified at all three scales rather than assumed.**

## 2. V3 — the cross-scale picture, which is the actual result

Residual-free, ensemble delta with the 5,000-draw structure bootstrap. `*` = excludes zero.

**`geom − full` — does geometry beat topology?**

| scale | pooled (1,136) | COACH420 (173) | HOLO4K (963) |
|---|---|---|---|
| 35M | +0.0220 [−0.0009, +0.0440] | **+0.0694 [+0.0116, +0.1272]** | +0.0135 [−0.0114, +0.0374] |
| 650M | **+0.0493 [+0.0264, +0.0722]** | +0.0347 [−0.0173, +0.0867] | **+0.0519 [+0.0260, +0.0768]** |
| 3B | **+0.0000** [−0.0211, +0.0203] | +0.0462 [−0.0173, +0.1040] | −0.0083 [−0.0301, +0.0145] |

**`geom+topo − geom` — the primary pre-registered comparison of Phases 246/247, the localization
residual:**

| scale | pooled (1,136) | COACH420 (173) | HOLO4K (963) |
|---|---|---|---|
| 35M | **+0.0255 [+0.0053, +0.0467]** | −0.0289 [−0.0867, +0.0289] | **+0.0353 [+0.0135, +0.0571]** |
| 650M | +0.0062 [−0.0132, +0.0264] | +0.0462 [−0.0058, +0.0925] | −0.0010 [−0.0218, +0.0208] |
| 3B | **+0.0194 [+0.0009, +0.0379]** | −0.0347 [−0.0925, +0.0231] | **+0.0291 [+0.0093, +0.0488]** |

> **CORRECTION (Phase 393).** The non-monotonicity below is **within training-run noise and is not
> established.** Retraining 650M and 3B with seeds 8–15 moves pooled `geom+topo − geom` by −0.0106
> and **+0.0220**; the pre-registered threshold was the cross-scale range itself, 0.0193. Over all
> 30 contrasts the median |new − old| is 0.0185. The claim that the effect is "carried entirely by
> HOLO4K" also rests on COACH420 signs that flip on retraining at 3B. See `phase393/RESULTS393.md`.

**Neither effect is monotone in scale, and both are carried entirely by HOLO4K.** Phases 246/247
were built to ask whether the localization residual becomes confirmed at scale the way the
classification residual did. On the structure bootstrap the answer is **no, not consistently**: it
clears zero pooled at 35M and 3B but not at 650M, and on COACH420 it is *negative* at 35M and 3B.
Geometry's advantage over topology likewise peaks at 650M and is **exactly zero at 3B** (also a one-run coincidence: the fresh run gives −0.0352, all 16 seeds −0.0220).

HOLO4K is 85% of the pooled set, so every pooled conclusion in this line is HOLO4K's conclusion.

**Arms by benchmark, residual-free:**

| scale | benchmark | no-topo | full | geom | geom+topo |
|---|---|---|---|---|---|
| 35M | COACH420 | 0.3931 | 0.4971 | **0.5665** | 0.5376 |
| 35M | HOLO4K | 0.5265 | 0.5379 | 0.5514 | **0.5867** |
| 650M | COACH420 | 0.5202 | 0.5318 | 0.5665 | **0.6127** |
| 650M | HOLO4K | 0.5244 | 0.5400 | **0.5919** | 0.5909 |
| 3B | COACH420 | 0.5145 | 0.5087 | **0.5549** | 0.5202 |
| 3B | HOLO4K | 0.5161 | 0.5701 | 0.5618 | **0.5909** |

One clean cross-scale fact: **the sequence-only arm on COACH420 jumps from 0.3931 at 35M to 0.5202
and 0.5145** at the larger embeddings. That is where 35M's large `full − no-topo` (+0.1040) and
`geom − no-topo` (+0.1734) on COACH420 came from, and why they shrink to +0.0116/−0.0058 and
+0.0462/+0.0405 at 650M and 3B: the baseline rose, not the side channels' value.

~~At 3B on COACH420, `full` (0.5087) sits **below** `no-topo` (0.5145) — topology costs a little
there, though the interval (−0.0058 [−0.0694, +0.0578]) does not establish it.~~

> **CORRECTION (Phase 393).** Retrained with fresh seeds, `full − no-topo` on COACH420 at 3B is
> **+0.0694**, not −0.0058. The sign is not reproducible across training runs, so this was a
> single-run artifact. Saying the interval did not establish it understated the problem.

## 3. V4 — underpowered, and one interval that must not be read

Six residual-leaked structures. They score above the clean set at every scale, as at 35M, and
nothing is established. **One interval is a degenerate artifact and is not evidence:** at 3B the
`geom` arm hits all six, so its bootstrap of a constant 1.0 has zero variance and reports
−0.4393 [−0.4683, −0.4102], P(>0) = 0.000. A zero-variance resample is not a significant
difference. `read392.py` prints a standing warning to check for `leaked == 1.0000`.

## 4. What the pre-registration got right and wrong

**Right:** I predicted the COACH420 `geom+topo − geom` sign pattern across scales — negative at
35M, positive at 650M, negative at 3B — from the published seed-paired deltas (−0.0194, +0.0237,
−0.0409), and the structure bootstrap gives −0.0289, +0.0462, −0.0347. The disagreement between
benchmarks persists at all three scales and flips at 650M.

**Wrong:** "well under 0.002" for the arm shifts; the largest is 0.0023.

## 5. Limits

- Gated reproduction proves these are the published checkpoints. It says nothing about how much of
  any contrast is training-run variance — that needs a retrain with fresh seeds, which this phase
  deliberately does not do.
- 25 contrasts per kernel, 50 across the two, 75 counting Phase 391, with no multiplicity
  correction. The pooled `geom+topo − geom` at 3B (+0.0194 [+0.0009, +0.0379]) clears zero by
  0.0009 and is the weakest of the starred results.
- Phase 24's objection is untouched: 174 of 420 and 968 of 4,009, the benchmark-side-filtered
  subset its own header calls "easier, non-comparable".
- DCC is 4 Å to a ligand centre of mass, not the cryptic instrument's 8 Å top-3.
