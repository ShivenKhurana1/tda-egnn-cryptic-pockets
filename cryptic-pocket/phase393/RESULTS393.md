# Phase 393 — training-run variance: the cross-scale localization pattern is noise

All gates passed, both scales. **The pre-registered verdict is reached: the non-monotonicity is
within training-run noise and is not established.**

## 1. Gates

```
OLD seeds 0-7, 100 checks against the published figures: all match
GATE 1 PASSED -- this kernel's scoring IS the published one
GATE 2 PASSED {'no-topo': 16, 'full': 16, 'geom': 16, 'geom+topo': 16}
GATE 3 PASSED
fast path vs the verbatim scorer, 12 checks: max |difference| 0.00e+00
```

G1 is the gate a retrain is normally thought not to have: the published seeds 0–7 were **loaded into
this kernel and re-scored**, reproducing all 100 published figures at 1e-9, so old and new differ
only in the training run, not in the scoring code or environment. The vectorised subset path for V2
matched the verbatim `hits_for` **bit-exactly** (0.00e+00) on 12 checks.

Also gated structurally: pool 2,055, benchmark 2,082, 1,149 grouped / 1,142 scored, 174 + 968, the
same seven no-rate structures and the same six Phase 391 residual-leaked structures.

The diagnostic non-gate came back quiet: the new 8-seed arm means sit within **0.39–0.82 old
per-seed SDs** of the old means at 650M, so nothing suggests a code difference rather than run
variance.

## 2. The verdict

Pooled `geom+topo − geom`, residual-free 1,136, 8-seed ensembles:

| scale | old (seeds 0–7) | new (seeds 8–15) | **new − old** | rule |
|---|---|---|---|---|
| 650M (246) | +0.0062 | **−0.0044** | **−0.0106** | indeterminate |
| 3B (247) | +0.0194 | **+0.0414** | **+0.0220** | **≥ 0.0193 → within run noise** |

The rule fixed in `prereg393.md` §4 was: |new − old| ≥ 0.0193 at **either** scale means the
cross-scale pattern lies inside run noise. 3B gives 0.0220. **The non-monotonicity of the
localization residual across embedding scale is not established.**

For scale: the published cross-scale spread this phase was testing is 0.0193, and the **median
|new − old| over all 30 contrasts is 0.0185, the mean 0.0249, the maximum 0.0925**. Retraining the
same configuration moves a typical contrast about as far as the entire effect the project was
reading across three embedding scales.

**My pre-registered expectation was that the pattern would fall within run noise. It did.**

## 3. Five contrasts change sign between runs

| scale | subset | contrast | old → new |
|---|---|---|---|
| 650M | pooled | `geom+topo − geom` | +0.0062 → **−0.0044** |
| 3B | pooled | `geom − full` | +0.0000 → **−0.0352** |
| 3B | COACH420 | `geom+topo − geom` | −0.0347 → **+0.0462** |
| 3B | COACH420 | `geom − full` | +0.0462 → **−0.0462** |
| 3B | COACH420 | `full − no-topo` | −0.0058 → **+0.0694** |

**COACH420 is the worst affected.** On 173 structures the run-to-run swing reaches **0.0925**
(`geom − full` at 3B, an exact mirror: +0.0462 → −0.0462), larger than any effect this project
claims on that benchmark.

## 4. Corrections to what I reported from Phase 392

**Two of the observations I highlighted do not survive a retrain, and one was wrong to highlight.**

- I wrote: *"At 3B on COACH420, `full` (0.5087) sits below `no-topo` (0.5145) — topology costs a
  little there."* On the fresh run `full − no-topo` on COACH420 at 3B is **+0.0694**. That was a
  single-run artifact. I did say the interval did not establish it; it is worse than that — the
  sign itself is not reproducible.
- I wrote that `geom+topo − geom` is *"negative on COACH420 at 35M and 3B"* and treated the
  COACH420-versus-HOLO4K disagreement as a finding. The 3B half **flips to +0.0462** on retraining,
  so that disagreement is not stable at 3B. (At 35M it is unmeasured — Phase 236 was not retrained.)
- The pooled `geom − full` at 3B of **exactly +0.0000** that I quoted is likewise a coincidence of
  one run; the fresh run gives −0.0352 and all 16 seeds give −0.0220.

## 5. What survives the retrain

Seven contrasts keep their sign across **both runs at both scales**:

| subset | contrast | 650M old/new, 3B old/new |
|---|---|---|
| pooled | `full − no-topo` | +0.0150 +0.0123 +0.0449 +0.0643 |
| pooled | `geom − no-topo` | +0.0643 +0.0440 +0.0449 +0.0290 |
| pooled | `geom+topo − full` | +0.0555 +0.0273 +0.0194 +0.0062 |
| COACH420 | `geom − no-topo` | +0.0462 +0.0520 +0.0405 +0.0231 |
| HOLO4K | `full − no-topo` | +0.0156 +0.0073 +0.0540 +0.0633 |
| HOLO4K | `geom − no-topo` | +0.0675 +0.0426 +0.0457 +0.0301 |
| HOLO4K | `geom+topo − full` | +0.0509 +0.0260 +0.0208 +0.0073 |

Every one is a side channel beating **sequence alone**. **Nothing comparing geometry against
topology, or geometry+topology against geometry, is stable.** So the robust claim in this line is
that a structural side channel helps localization; *which* side channel, and whether they combine,
is not resolvable at this level of run variance.

## 6. Best available point estimates — the 16-seed ensembles

| scale | no-topo | full | geom | geom+topo |
|---|---|---|---|---|
| 650M | 0.5440 | 0.5519 | 0.5845 | **0.5915** |
| 3B | 0.5220 | 0.5836 | 0.5616 | **0.5889** |

These use twice the models of any published figure and are the best estimates now available. They
are **not** a correction to the published numbers, which stand as what seeds 0–7 give.

## 7. V2 — the subset sweep, and why its spread is not the right number

All 12,870 eight-of-sixteen subsets, `geom+topo − geom` on the residual-free 1,136:

| scale | mean | sd | min | max | fraction positive |
|---|---|---|---|---|---|
| 650M | +0.0054 | 0.0080 | −0.0220 | +0.0343 | 0.735 |
| 3B | +0.0265 | 0.0104 | −0.0053 | +0.0625 | 0.998 |

Those SDs (0.008, 0.010) are **smaller** than the disjoint-halves differences (0.0106, 0.0220),
exactly as pre-registered: subsets share trained models, so their spread understates true run
variance. The disjoint halves are the honest comparison and they are the ones the verdict uses.

**A small correction to my own pre-registration:** §4 says "all 6,435 8-of-16 subsets". C(16,8) is
**12,870**; 6,435 is half of it. The kernel enumerated all 12,870.

## 8. Limits

- **One paired difference per scale.** This is a point estimate of run variance, not an interval.
  Two retrains cannot say whether 0.0220 is typical or unlucky.
- **Phase 236 at 35M was not retrained**, so its +0.0255 has no measured run variance. The decision
  rule was written not to need it, but the 35M-specific claims in Phase 392 §2 are untested the same
  way the 3B ones now are, and three of those were the COACH420 negatives.
- Only initialization and batch order vary; the 92/8 split, hyperparameters, data and benchmark are
  fixed. Variance across reasonable protocol choices is larger than this.
- The structure bootstrap and run variance are **independent** sources of roughly equal size
  (±0.02 each on the pooled rate). Nothing in Phases 391–392 combined them, so every interval there
  is narrower than the true uncertainty.
- Phase 24's objection is untouched: 174 of 420 and 968 of 4,009.

---

# Phase 393c — 35M (Phase 236), and the three-scale picture

All gates passed: `GATE 1 PASSED -- this kernel's scoring IS the published one` (100 figures at
1e-9), 16 seeds per arm, protocol identical, fast path 0.00e+00 on 12 checks.

## V3 — the sharpest test, and I was wrong about it

COACH420 `no-topo` arm rate at 35M: **0.3931 → 0.4393**, difference **+0.0462**. I pre-registered
"0.3931 ± ~0.03". It moved further than that, so **the expectation I set is not met.**

But it did *not* rise to the ~0.52 of the larger scales, so the two readings split:

| COACH420 `no-topo` | old | new | 16-seed |
|---|---|---|---|
| 35M | 0.3931 | **0.4393** | 0.4277 |
| 650M | 0.5202 | 0.5087 | 0.5260 |
| 3B | 0.5145 | 0.5029 | 0.5434 |

**The low 35M sequence-only baseline on COACH420 is real** — it stays 0.06–0.10 below both larger
scales on an independent run — so the explanation I gave for 35M's large side-channel gains stands
in kind. **It is less extreme than published**, and the gains shrink with it: COACH420
`geom − no-topo` goes **+0.1734 → +0.0867** (16 seeds: +0.1329).

**A claim of mine that this refutes directly.** I wrote that "arm rates have been the most stable
quantity measured — |new − old| maxed at 0.0202". That figure was for the **pooled 1,136**, and I
generalised it to arm rates as such. On COACH420's 173 structures, arm rates move up to **0.0636**
(3B `full`). Per-benchmark arm rates are about three times as volatile as pooled ones, and the
inference I drew from the pooled number was not valid for them.

## V2 — the only starred COACH420 contrast

`geom − full` on COACH420 at 35M: **+0.0694 → +0.0116**, sign held, magnitude down 83%. Across all
six cells: +0.0694 +0.0116 | +0.0347 +0.0116 | +0.0462 −0.0462. Five positive, one negative, two
near zero. **Not stable.** This matters beyond this line: Phase 390 found the same contrast becoming
established on clean COACH420 at the 7,178-pool scale (+0.0443*), and that figure has had no run
variance measured either.

## V1 — pooled `geom+topo − geom`, three scales

| scale | old | new | new − old | 16-seed |
|---|---|---|---|---|
| 35M | +0.0255 | +0.0414 | +0.0158 | **+0.0317** |
| 650M | +0.0062 | −0.0044 | −0.0106 | **+0.0070** |
| 3B | +0.0194 | +0.0414 | +0.0220 | **+0.0273** |

Only 3B crosses the 0.0193 threshold, so the verdict from Phase 393a/b is unchanged: **the
non-monotonicity is within run noise.** But the fuller picture is now slightly kinder to the effect
than "noise" alone suggests — with 16 seeds it is **positive at all three scales**, and positive in
5 of 6 individual runs. The honest summary is: *a small positive localization residual, present at
every scale, weak at 650M, with no established ordering across scales.*

## V4 — what survives all six cells (3 scales × 2 runs)

| subset | contrast | six values | smallest |
|---|---|---|---|
| pooled | `geom − no-topo` | +0.0475 +0.0616 +0.0643 +0.0440 +0.0449 +0.0290 | 0.0290 |
| pooled | `full − no-topo` | +0.0255 +0.0581 +0.0150 +0.0123 +0.0449 +0.0643 | 0.0123 |
| pooled | `geom+topo − full` | +0.0475 +0.0449 +0.0555 +0.0273 +0.0194 +0.0062 | 0.0062 |
| COACH420 | `geom − no-topo` | +0.1734 +0.0867 +0.0462 +0.0520 +0.0405 +0.0231 | 0.0231 |
| HOLO4K | `geom − no-topo` | +0.0249 +0.0571 +0.0675 +0.0426 +0.0457 +0.0301 | 0.0249 |
| HOLO4K | `full − no-topo` | +0.0114 +0.0550 +0.0156 +0.0073 +0.0540 +0.0633 | 0.0073 |
| HOLO4K | `geom+topo − full` | +0.0488 +0.0436 +0.0509 +0.0260 +0.0208 +0.0073 | 0.0073 |

**Eight of fifteen contrasts fail**, every one of them a comparison *between* side channels. The
seven that survive are all a side channel beating **sequence alone**, and the only one that is both
stable and never small is **`geom − no-topo`** — geometry over sequence-only, ≥ +0.0231 in every
cell on every subset.

Run variance across all 45 contrasts at three scales: **median |new − old| 0.0185, mean 0.0263,
max 0.0925.**

## The claim this line can actually support

> A structural side channel improves pocket localization over sequence embeddings alone, by roughly
> 0.03–0.06 pooled DCC, at every embedding scale from 35M to 3B and in every training run. Which
> side channel — topology, plain geometry, or both — is not resolvable at this level of
> training-run variance, and no ordering across embedding scale is established.

Everything finer than that in Phases 236/246/247 is within the noise this phase measured.
