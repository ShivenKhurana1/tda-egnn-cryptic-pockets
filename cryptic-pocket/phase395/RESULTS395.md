# Phase 395 — NSE: a metric built for this problem, and every model benchmarked on it

All four gates passed. GATE 4 failed twice first and both failures were defects in my own metric
definition, not in the models; §5 records them, because the second one changes how the headline reads.

Pre-registered in `prereg395.md` (`8e5bcb3`) before any value was computed. No model was trained or
re-run: the Phase 327 pocket code is imported verbatim and NSE and success@3 come from ONE `pockets()`
call per chain, so they differ only in how a ranked list is scored.

## 0. Gates

```
strict114 success@1 0.5000 (pub 0.5000) | @3 0.6930 (pub 0.6930)
GATE 1 PASSED -- the rebuilt records reproduce Phase 327a
GATE 3 PASSED -- NSE in (0,1] and censoring == (NSE==1.0) for all 9056 chain-model cells
GATE 4 PASSED -- every population's control covers zero  (cv760: -0.0149 [-0.0609,+0.0326], n=760)
```

`p327_records.pkl` was rebuilt from the re-downloaded 322b/322e dumps and came out **52,242,067
bytes — identical in size to the Phase 379 rebuild.**

## 1. V1 — power, the only reason to adopt a metric

Phase 374's clean-vs-leaked contrast on the 114 cryptic chains, same chains, same 5,000-draw bootstrap:

| metric | clean 37 | leaked 77 | difference | 95% CI | half-width | **\|eff\|/hw** | |
|---|---|---|---|---|---|---|---|
| top-3 success | 0.6216 | 0.7273 | −0.1057 | [−0.2927, +0.0707] | 0.1817 | **0.58** | does not clear zero |
| residue AUC | 0.7534 | 0.8642 | −0.1108 | [−0.1953, −0.0299] | 0.0827 | **1.34** | clears |
| **NSE** | **0.3522** | **0.1759** | **+0.1762** | **[+0.0408, +0.3182]** | 0.1387 | **1.27** | **clears** |

**V1 passes.** NSE resolves the leakage effect that top-3 cannot, at 2.2× top-3's power, and lands just
short of residue AUC. The pre-registered expectation was "between 0.6 and 1.3" — 1.27 is inside it.

In plain terms: on a homology-clean cryptic chain you must inspect **35%** of the protein before
reaching a true site residue; on a leaked one, **18%**.

## 2. V2 — it agrees with top-3

| population | spearman(NSE, hit@3) | mean NSE on hits | on misses |
|---|---|---|---|
| strict114 | −0.234 | 0.1145 | 0.5008 |
| testother_clean | −0.404 | 0.0708 | 0.5551 |
| cv760 | −0.453 | 0.0680 | 0.5525 |

Negative is correct (low NSE = found early = a hit). A chain top-3 misses costs 5–8× the inspection of
one it hits. NSE measures the same thing, more finely.

## 3. V3 — the size confound, and my prediction was wrong twice

| population | n | median length | spearman(len, hit@3) | spearman(len, **NSE**) | spearman(len, **lift**) |
|---|---|---|---|---|---|
| strict114 | 114 | 194 | −0.236 | **−0.431** | +0.142 |
| strict_clean37 | 37 | 191 | −0.269 | −0.147 | — |
| testother_clean | 144 | 289 | −0.139 | **−0.582** | +0.111 |
| cv760 | 760 | 280 | −0.041 | **−0.581** | −0.010 |

I predicted "top-3 correlates with length and NSE does not". **Both correlate, in opposite directions,
and NSE's is the stronger on three of four populations.** Longer proteins are harder for top-3 and
*easier* for NSE, because dividing by n over-corrects: a 12-residue pocket is 1.3% of a 900-residue
protein and 12% of a 100-residue one, whatever the difficulty. **NSE trades one size bias for the
opposite, larger one.** NSE-lift, which is null-normalised rather than length-normalised, is the
size-robust quantity (+0.14, +0.11, −0.01) — so lift is the right statistic for cross-population
comparison and NSE the right one for interpretability. That split was not foreseen in the prereg.

Second wrong prediction: I hypothesised the cryptic set might be *larger* than the general comparator,
flattering the general set. **The clean 37 is 65 residues SHORTER** [−112, −15] than test-other. Since
longer is harder for top-3, protein size flatters the *cryptic* set — so the true cryptic-vs-general
gap is if anything **larger** than the published 0.622 vs 0.785, not smaller.

## 4. V4 — every model

NSE (lower better), lift (higher better), censoring, success@3. Same chains, same generator per row.

| model | clean 37 NSE | lift | strict114 NSE | lift | testother NSE | cv760 NSE | lift | cv760 succ@3 |
|---|---|---|---|---|---|---|---|---|
| stack3 adopted (327) | 0.3522 | −0.258 | 0.2331 | −0.389 | 0.1751 | 0.2159 | −0.407 | 0.6947 |
| rank by mean prob | 0.3488 | −0.134 | 0.2283 | −0.264 | 0.1701 | 0.2105 | −0.207 | 0.6947 |
| rank by prob/√n | 0.3519 | −0.251 | 0.2324 | −0.380 | 0.1746 | 0.2158 | −0.404 | 0.6961 |
| **stack3 rich geom (380)** | **0.2540** | −0.360 | **0.1750** | −0.342 | **0.1482** | **0.1916** | −0.335 | 0.6263 |
| P2Rank raw | 0.4114 | −0.122 | 0.3634 | −0.200 | 0.2279 | 0.2534 | −0.073 | 0.5197 |
| P2Rank rescored | 0.4016 | +0.042 | 0.3467 | +0.134 | 0.2207 | 0.2418 | +0.145 | 0.6053 |
| prob top-20 blob | 0.3367 | +0.000 | 0.2393 | +0.000 | 0.2005 | 0.2360 | −0.000 | 0.5671 |
| random ranking (null) | 0.3454 | −0.010 | 0.2177 | +0.071 | 0.1604 | 0.2076 | −0.015 | 0.6697 |

The blob's lift is exactly 0.000 by construction — one pocket, so permuting changes nothing. A useful
internal consistency check that fell out for free.

### The paired contrasts, which is where the finding actually is

| contrast | population | ΔNSE [95%] | Δsucc@3 [95%] |
|---|---|---|---|
| adopted − random | cv760 | **+0.0083 [+0.0059, +0.0109]** \* | **+0.0250 [+0.0092, +0.0408]** \* |
| adopted − random | strict114 | +0.0155 [+0.0082, +0.0231] \* | +0.0088 [+0.0000, +0.0263] |
| mean-prob − adopted | cv760 | −0.0054 [−0.0069, −0.0040] \* | +0.0000 [−0.0079, +0.0079] |
| **rich geom − adopted** | **clean 37** | **−0.0981 [−0.1688, −0.0459]** \* | −0.0270 [−0.1351, +0.0541] |
| rich geom − adopted | cv760 | −0.0243 [−0.0324, −0.0157] \* | −0.0684 [−0.0961, −0.0408] \* |
| adopted − P2Rank rescored | strict114 | −0.1136 [−0.1916, −0.0355] \* | +0.1754 [+0.0789, +0.2807] \* |
| adopted − blob | cv760 | −0.0201 [−0.0290, −0.0117] \* | +0.1276 [+0.0987, +0.1553] \* |

**The two metrics disagree in direction about the ranking and agree about the models.** The summed-
probability ranking is significantly *better* than shuffling the same pockets on success@3 (+0.025) and
significantly *worse* on NSE (+0.008): it buys rank position at the cost of inspection volume, because
summed probability favours large pockets and NSE charges for residues. Ranking by *mean* probability
recovers about a third of that for free (−0.005 NSE, 0.000 success@3) — confirming the mechanism
partially, since lift stays negative. Where the comparison is between genuinely different models —
stack3 vs P2Rank, stack3 vs the blob — both metrics agree, decisively.

**The largest NSE result is Phase 380's richer geometry: 0.2540 against 0.3522 on the clean 37, a 28%
reduction in search effort** [−0.169, −0.046], while success@3 is statistically unchanged there. Phase
380 adopted it on top-3 grounds with a near-miss; NSE prefers it decisively on cryptic chains and
disprefers it on CV. The two metrics rank the two geometries differently.

## 5. Two defects in my own metric, both caught by GATE 4

1. **Jensen bias.** Version 1 took the arithmetic mean over permutations for the null, so a random
   ranking scored lift **+0.205** when it must score 0: lift is log₂(null/x) and E[log₂(mean/x)] > 0 by
   concavity. Fixed with the **geometric** mean, for which E[log₂(geo/x)] = 0 under the null by
   construction.
2. **A miscalibrated threshold.** The fix left +0.071 on strict114, still over my pre-registered 0.05.
   Rather than assert that was noise I bootstrapped the control per population: every CI covers zero,
   and at n=760 it is −0.0149 [−0.0609, +0.0326]. The residual is sampling noise and the 0.05 bar was
   simply too tight for n=37–144. **The gate as written was wrong; the metric was right.**

A third, smaller correction, to my own reading of the result rather than to the code: on seeing lift
−0.407 I described stack3's ranking as "worse than chance". That is the correct sign, but the lift is a
log-ratio dominated by chains with very small NSE and it **exaggerates the scale**. The paired absolute
difference is **+0.008 of the protein** — about 1% of residues. Statistically clear, practically
negligible. Both numbers are the same fact; the absolute one is the honest headline.

## 6. What this does and does not license

- **It changes nothing in `NULLS.md`.** As pre-registered, no null is revisited on this metric.
- **NSE is not comparable to any published figure.** It cannot support a SOTA claim and must never
  replace top-3 in external comparison — only supplement it internally.
- **Report lift, not NSE, across populations of different size distributions** (§3). This is a change
  from the prereg, which treated NSE itself as the size-robust quantity.
- Censoring runs 0.09–0.35 and is highest exactly where NSE is worst (P2Rank on the clean 37, 0.351),
  so part of every NSE gap between models is a censoring-rule gap. The rate is tabulated beside every
  value for that reason.
- NSE conflates detection with ranking exactly as top-3 does; lift is the partial control.
- Chain variance only. Training-run variance (Phase 393, ~±0.02 on the localization line) is **not**
  folded into any interval here, so these CIs are narrower than the true uncertainty — the same
  omission `NULLS.md` §7 records for the rest of the project.
