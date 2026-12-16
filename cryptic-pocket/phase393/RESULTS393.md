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
