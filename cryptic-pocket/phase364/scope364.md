# Phase 364 — can a learned re-ranker convert the ranking headroom?

Pre-registered 2026-12-08, before any test number was computed. Last planned improvement attempt.

## Why, and why expectations are low

Phase 363 found the bottleneck is **ranking**, not candidate generation: ECLIPSE's own candidate set
contains the site on 0.901 of chains (DCC) and its ranking converts that to 0.577 at k=1 — conversion
0.64. The union with lacuna raises the ceiling to **0.956 DCC / 0.868 Jaccard**.

But the val diagnostic (`feat364.py`, 1688 candidates over 60 chains) says the signal available to
close that gap is largely spent:

| | AUC within ECLIPSE cands | AUC within lacuna cands |
|---|--:|--:|
| `mean_p` | **0.921** | 0.631 |
| `max_p` | 0.912 | 0.638 |
| `sum_p` | 0.924 | 0.600 |

ECLIPSE's field is already near its per-candidate discriminative limit on its own pool. It converts
poorly at k=1 not because the scorer is weak per candidate but because ~18 candidates per chain means
several score well at once.

**lacuna's own descriptors are chance-level** for predicting a DCC hit: druggability 0.471,
max_druggability 0.498, crypticity 0.497, cryptic 0.497, volume 0.518, apo_volume 0.537,
persistence 0.562, n_conformers_seen 0.562. They are therefore excluded. Its *rank* is the one
informative output it has: raw AUC 0.390, i.e. **0.609 negated** (hits mean rank 4.83 vs misses 5.91).

Hit rates differ sharply by source — ECLIPSE 5.5%, lacuna 38.4% — because ECLIPSE emits ~18
candidates per chain and lacuna a curated 10. A source indicator therefore scores AUC 0.742 while
mostly encoding that base-rate gap, and Phase 363 showed that preferring lacuna candidates *hurts*
DCC at k=3 and k=5. The model may well learn a harmful preference.

**Stated prior: a few points at best, plausibly nothing.** Three of five features are near-collinear.
This is one pre-registered shot, not a search.

## Features — five, all defined for both sources, nothing imputed

`mean_p`, `max_p`, `log(n_members)`, `source_is_lacuna`, and `within_source_rank`: the candidate's
rank inside its own source's list for that chain. The last generalises lacuna's informative rank to
ECLIPSE's own sum-probability ordering symmetrically, which is what avoids a NaN column and a
source-specific model.

## Model

Logistic regression, L2, `class_weight="balanced"`, features standardised on val. Target: is this
candidate a DCC hit (<= 8 A). Candidates ranked by predicted probability.

## Arms

| arm | candidates | ranking |
|---|---|---|
| A | ECLIPSE | summed probability (Phase 361; DCC 0.577/0.764/0.819/0.852) |
| B | ECLIPSE | mean probability (Phase 363 control) |
| C | ECLIPSE u lacuna | mean probability (Phase 363 hybrid; 0.555/0.692/0.758/0.830) |
| RRF | ECLIPSE u lacuna | reciprocal rank fusion of the two source rankings, k=60, no fitting |
| **D1** | **ECLIPSE only** | **learned** |
| **D2** | ECLIPSE u lacuna | learned |

**D1 matters more than D2.** It needs no second tool at inference, so a D1 win is deployable as
ECLIPSE; a D2-only win costs ~130 s per chain of lacuna NMA and is a different kind of claim.
RRF is included because it is parameter-light and often beats learned fusion when the fit set is this
small; if RRF wins, the learned model is not the story.

## Protocol

- Fit on val only (60 chains). **Test scored once**, for every arm, no iteration.
- Before touching test: 5-fold **grouped-by-chain** CV on val, to get an honest generalisation
  estimate. Candidates within a chain are correlated, so ungrouped CV would be optimistic.
- Paired bootstrap over chains, 5000 draws, under seeds 364, 1364, 2364. Significant only if all
  three agree (Phase 362 showed single-seed calls flip near zero).

## Pre-registered success criterion

**D1 beats A at both k=1 and k=3, all three seeds excluding zero.** Anything less is reported as a
null, including a win at a single k or in D2 only.

## What must not follow a failure

No second model, no feature search, no threshold tuning on test. If D1 and D2 both fail, the
conclusion is that this feature set cannot convert the ranking headroom, and the next real step is
candidate-level supervision — training a model to score pockets rather than residues — which is a new
training run, not a scoring change.
