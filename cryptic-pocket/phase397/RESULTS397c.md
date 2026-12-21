# Phase 397c — run variance on the CV 760: the +0.02 adopt bar survives on its own instrument

Answers `prereg397c.md`. One sentence: **reseeding the finetune moves CV success@3 by 0.0105, half the
+0.02 adopt bar, so the bar survives where it is actually applied** — and Phase 397's concern does not
transfer from the eval sets to the selection instrument.

My §4 prediction was "between 0.01 and 0.04, and **I lean to it being at or just above the bar rather
than far below it**". The net is 0.0105 — inside the predicted range, but at its very bottom and
**below** the bar. The range held; the lean was wrong, and §4 said I would say so plainly rather than
reaching for the churn figure to keep the concern alive. This file does that.

## Gates

```
scaffold: cv 760 chains
GATE 2 PASSED -- the reseed really ran 8-15, disjoint from the published 0-7
reconstructed published cv p vs the pickle's own: 760 chains, max |dp| 0
GATE 5 PASSED -- the shortcut reproduces records327's cv block exactly
published run through THIS code path: success@3 0.6947368421053 (expected 0.6947368421053)
                                      success@1 0.5223684210526 (0.5223684210526)
GATE 4 PASSED -- reproduces Phase 380 and Phase 395 exactly; differences are seeds not code
```

Kernel side, before any training: `GATE 1 PASSED -- all 8 published Phase 266b pretrain checkpoints
resolve`, `GATE 2 PASSED -- finetune seeds 8-15, disjoint from the published 0-7`, `GATE 3 PASSED --
CV is 760 chains in 4 folds, unchanged`. 32 trainings, 25.1 min.

So the two sides differ in seeds and in nothing else: same pretrain checkpoints, same 760 chains, same
4 folds, same `RandomState(1000 * seed + f)` rule, same scoring code, same pocket stage.

## V1 — the primary verdict

One chain = 0.001316.

| metric | seeds 0-7 | seeds 8-15 | difference | 95% CI |
|---|---|---|---|---|
| success@3 | 0.6947 | 0.6842 | **−0.0105** | [−0.0303, +0.0092] |
| success@1 | 0.5224 | 0.5092 | −0.0132 | [−0.0355, +0.0092] |

**|net| on success@3 = 0.0105 = 8.0 chains, against a bar of +0.02 = 15.2 chains. The bar survives.**

**The one qualification, and it is not small.** The pre-registered rule is on the point estimate, and
the point estimate says survive. But the bootstrap interval runs to **−0.0303**, so this measurement
is *consistent with* run variance of 0.02–0.03 in magnitude. Two runs give one paired difference, not
an interval on the spread. "The bar survives" is therefore a point-estimate verdict with uncertainty
that reaches past the bar — not a demonstration that run variance is below it.

## Why this differs from Phase 397, in one table

The churn rate is roughly the same everywhere. What changes is how many chains the bar is worth.

| population | n | +0.02 in chains | reseed net, chains | ratio | reading |
|---|---|---|---|---|---|
| **CV 760** (the bar's own instrument) | 760 | 15.2 | 8 | **1.90** | bar above noise |
| cryptic 114, arm A | 114 | 2.3 | 3 | 0.76 | bar inside noise |
| cryptic 114, arm B | 114 | 2.3 | 1 | 2.28 | bar above noise |
| test-other 166, arm A | 166 | 3.3 | 9 | 0.37 | bar inside noise |
| test-other 166, arm B | 166 | 3.3 | 8 | 0.42 | bar inside noise |

This is the n-scaling argument confirmed rather than assumed. Phase 397 measured run variance on
populations 4.6-6.7× smaller than the one the bar is applied to, where +0.02 is worth 2-3 chains and
ordinary churn swamps it. On the CV 760 the same churn is worth 8 chains against a 15.2-chain bar.

**So the twenty arms refuted in Phases 331-358 are not shown to be underpowered by run variance**, and
neither are Phase 379's +0.017 and Phase 381's +0.0040 near-misses. The worry Phase 397 raised was a
real worry about a real quantity; it just does not survive being measured on the right population.

## V2 — churn

| metric | gained | lost | net | churn |
|---|---|---|---|---|
| success@3 | +24 | −32 | −8 (−0.0105) | **56 of 760 = 7.4%** |
| success@1 | +33 | −43 | −10 (−0.0132) | 76 of 760 = 10.0% |

7.4% at rank 3 sits between the cryptic 114's 6.1% and test-other 166's 11.4% at rank 1 — the same
order of magnitude on every population measured. **Reseeding moves 6-11% of chains, everywhere.** That
is the one claim common to Phase 397 and Phase 397c, and it is the project's most reproducible fact
about run variance.

## V3 — the flips are balanced

24 up vs 32 down, skew 0.14 on a 0-1 scale where 0 is perfect cancellation. **Balanced**, as the
n-scaling argument predicts: the churn is near-symmetric noise, so a large churn can coexist with a
small net. This is the mechanism behind the table above, not a separate finding.

## V4 — the instability is in the pocket readout, not the model

| | published 0-7 | reseeded 8-15 | difference of means |
|---|---|---|---|
| pooled held-out PR-AUC, apo | 0.3460-0.3978 (mean 0.3822) | 0.3565-0.3905 (mean 0.3771) | −0.0051 |
| pooled held-out PR-AUC, +siblings+AlphaFold | 0.3856-0.4243 (mean 0.4081) | 0.3845-0.4237 (mean 0.4085) | **+0.0004** |

The residue-level figure the protocol actually optimises is reproducible to **+0.0004 in the mean** and
its per-seed range is, if anything, *narrower* on the reseed. Yet the pocket-level success@3 built on
top of it churns 56 of 760 chains.

**That locates the instability: it is the thresholded pocket readout, not the trained model.** A chain
flips because its rank-3 pocket crosses an 8 A DCC boundary, not because the network learned something
different. This is consistent with Phase 395's finding that top-3 success is the coarsest of the
available instruments, and it is an argument for reporting a threshold-free statistic beside it.

## Limits

- **Two runs give one paired difference per population.** The bootstrap quantifies chain sampling, not
  how typical this seed pair is. The interval above reaches past the bar; see V1.
- **Finetune-only.** Seeds 8-15 reuse the published Phase 266b pretrain checkpoints under `seed % 8`.
  Pretraining variance on CV is not measured and would need fresh 266b checkpoints.
- **This is the variance of an absolute rate, not of a contrast.** The bar is applied to an arm-vs-arm
  difference at shared seeds, which is partly correlated and may be more stable than either rate. The
  absolute-rate spread is a proxy for it, not a measurement of it. Measuring contrast variance needs a
  second arm reseeded.
- **No refuted arm was re-tested.** This measures the bar, not the arms judged against it.
- Within one protocol: the 92/8 outer split, the fold map and the pocket stage are all held fixed, so
  variance across reasonable protocol choices is larger.
- The external-pretraining limit stands: ESM2-3B, ProtT5 and SaProt saw homologs of everything here.
