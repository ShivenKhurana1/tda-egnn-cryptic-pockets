# Phase 406 — the hit criterion audited: it moves the all-114 headline and leaves the clean 37 untouched

Pre-registered in `prereg406.md` (`b195cb2`), script committed before any result (`e332d06`), results (`f24de3e`).
Both gates passed. No model was run, no label changed and no probability recomputed: only the function that turns a
pocket into a hit varies.

## 1. The gates

```
GATE R PASSED -- strict114 success@3 0.6929824561404 (published 0.6929824561404) | success@1 0.5000000000000
                 cv        success@3 0.6947368421053 (published 0.6947368421053) | success@1 0.5223684210526
GATE L PASSED -- single-lobe chains 580 | max |dcc_A - dcc_D| 0.000e+00 | verdicts differing 0
```

GATE L is the one that matters for trusting the rest: on a single-lobe site the lobe centroid *is* the mean
centroid, so criterion D must equal criterion A exactly. Across 580 such chains the two distances agree to the last
bit, which is what says the lobe clustering is not inventing the differences reported below.

## 2. V1 — the defect is real but the extreme form is rare, and my prediction was wrong

| population | n | multi-lobe sites (8 Å) | **unhittable** | displacement median | max |
|---|---|---|---|---|---|
| cv | 760 | 348 (45.8%) | **0 (0.0%)** | 3.68 Å | 7.29 Å |
| strict114 | 114 | 34 (29.8%) | **2 (1.8%)** | 3.60 Å | 10.89 Å |
| strict_clean | 37 | 11 (29.7%) | **0 (0.0%)** | 3.42 Å | 5.60 Å |
| testother166 | 166 | 78 (47.0%) | 1 (0.6%) | 3.88 Å | 8.34 Å |
| testother_clean | 144 | 69 (47.9%) | 1 (0.7%) | 3.88 Å | 8.34 Å |

**I predicted 2–8% unhittable chains; the answer is 0–1.8%.** Only three chains in the whole project have a scoring
centroid more than 8 Å from every residue of their own site, and none of them is in the homology-clean 37. The
catastrophic form of the defect — a chain that cannot be hit at all — is essentially absent.

Multi-lobe sites, on the other hand, are common: nearly half the CV and test-other chains. One thing I did predict
correctly is that the cryptic set is no worse than the others; in fact it is markedly **better**, 29.8% against 46–48%.

**The lobe count is strongly threshold-dependent**, which is the main caveat on everything below:

| multi-lobe share | 6 Å | 8 Å | 10 Å |
|---|---|---|---|
| cv | 0.934 | 0.458 | 0.186 |
| strict114 | 0.877 | 0.298 | 0.167 |
| strict_clean | 0.811 | 0.297 | 0.135 |

## 3. V2 — the criterion moves the all-114 figure and not the clean one

success@3 at the adopted configuration, same pocket lists for every criterion, 10,000-draw paired protein bootstrap
of each criterion minus A (`*` = interval excludes zero):

| population | **A** published | **B** overlap | **C** overlap-3 | **D** nearest-lobe | D − A | 95% CI |
|---|---|---|---|---|---|---|
| cv | 0.6947 | 0.8368 | 0.7329 | 0.7303 | **+0.0355** | [+0.0224, +0.0500] `*` |
| strict114 | 0.6930 | 0.8509 | 0.7895 | 0.7544 | **+0.0614** | [+0.0088, +0.1140] `*` |
| **strict_clean** | **0.6216** | 0.7297 | 0.7027 | **0.6216** | **+0.0000** | [−0.0811, +0.0811] |
| testother166 | 0.7771 | 0.8675 | 0.7831 | 0.7952 | +0.0181 | [+0.0000, +0.0422] |
| testother_clean | 0.7847 | 0.8819 | 0.7847 | 0.8056 | +0.0208 | [+0.0000, +0.0486] |

My prediction was **+0.01 to +0.05 on the cryptic 114**; the answer is **+0.0614**, just outside it, and it clears
the +0.02 adopt bar with an interval excluding zero. So under the pre-registered decision rule the published
**0.693 on all 114 is understated by a measurement artefact**, and that is now annotated in place.

But the published **0.622 on the homology-clean 37 is not understated at all** — D − A is exactly zero there. The
figure this project actually relies on, the leak-free one, survives the audit unchanged. The sign of D − A holds at
all three lobe thresholds on the cryptic 114 (+0.114 / +0.061 / +0.044) but its size varies 2.6-fold, so the
magnitude is threshold-dependent and only the direction is a result.

## 4. The finding I did not pre-register: D is not a relaxation of A

A net difference of zero on the clean 37 could mean "nothing changed". It does not. Counting flips in both
directions (`flips406.py`):

| population | depth | A | D | A→D gained | A→D **lost** |
|---|---|---|---|---|---|
| cv | 3 | 528 | 555 | 28 | 1 |
| strict114 | 3 | 79 | 86 | 9 | **2** |
| strict_clean | 3 | 23 | 23 | 1 | **1** |
| strict_clean | 1 | 17 | **16** | 0 | **1** |

**Criterion D can fail a chain that A passes**, and on the clean 37 at rank 1 it is strictly worse. The mechanism is
not a bug, it is the point: for a two-lobe site the mean centroid sits *between* the lobes, so a pocket parked in
the middle — touching neither lobe — passes A and fails D. One can argue D is the more honest verdict there. Either
way, "the repaired criterion is more generous" is false, and the clean 37's net zero is one gain cancelling one loss,
not an absence of change.

The nine chains criterion D recovers on the cryptic 114 are `1BSR_A`, `1EAM_A`, `1JPC_A`, `1RQP_A`, `2ASF_A`,
`2XCD_A`, `3JXG_A`, `3MOK_A`, `4GGA_A` — all of them in the leaked 77.

## 5. V3 — the selection is unchanged

Re-running Phase 327's 18-cell CV grid and its guard under criterion D: 12 of 18 configurations pass the guard
(threshold 0.3037), and the selected cell is `("grow", 30, 12.0)` under **both** A and D. **Prediction held** — the
criterion does not reselect the geometry, consistent with Phase 398 finding the grid flat and guard-bound.

## 6. V4 — Phase 398's pool exhaustion survives, and survives completely on the clean subset

Chains for which **no** pocket in the candidate pool is a hit at any depth:

| population | n | under A | under D | recovered |
|---|---|---|---|---|
| cv | 760 | 219 | 194 | 25 |
| strict114 | 114 | 34 | 27 | 7 |
| **strict_clean** | 37 | **14** | **14** | **0** |
| testother166 | 166 | 36 | 33 | 3 |

**Prediction held for the full 114** (34 → 27, falling but staying large) **and the clean 37 did not move at all.**
This is the verdict that bears on why the audit was run. Phase 398 closed the pocket stage on the finding that the
pool contains no hit for a third of the cryptic chains; on the homology-clean subset that is **not** a scoring
artefact — 14 of 37 chains have no hit under either criterion. The conclusion that cryptic improvement must come
from the probabilities rather than from grouping or ranking stands, unqualified, where it matters.

## 7. V5 and what is being changed

**No conclusion in `NULLS.md` reverses**, as predicted. What changes is one annotation: the all-114 success@3 of
0.693 is understated relative to a multi-site-aware rule by +0.061 [+0.009, +0.114], while the clean-37 0.622 is
not. Both criteria are reported side by side and the headline is **not** restated under D, because no published work
reports criterion D and a figure under it would not be comparable to anything — the same constraint Phase 395
recorded for NSE.

Criterion D is adopted as a **reported companion**, not a replacement, per section 4 of the pre-registration.

## 8. Limits

- The lobe threshold is a free parameter and D is monotone in it: finer clustering means more lobe centroids and
  therefore more chances to be within 8 Å of one. At the limit D degenerates towards "within 8 Å of any site
  residue". The 6/8/10 Å sweep is the whole defence, and it shows the direction is robust and the size is not.
- This audits the scoring rule, not the labels. A CryptoBench site stays one site; lobe decomposition is a geometric
  statement about where the labelled residues sit, not a claim that they are two sites.
- B (overlap) and C (overlap-3) are membership rules, immune to centroid geometry but blind to pocket size: a large
  pocket grazing one site residue counts. B's +0.09 to +0.16 across every population should be read as an upper
  bound on criterion generosity, not as a better measurement.
- On the clean 37 the 95% half-width is about 0.08 and the cryptic instrument's own reseed spread at rank 1 is
  0.0263 (Phase 397). The D − A differences on the clean subsets sit inside both, and are reported as inconclusive.
- COACH420 and HOLO4K are out of scope: their DCC is a different rule (4 Å to a ligand centre of mass).
