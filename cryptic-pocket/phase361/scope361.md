# Phase 361 — pocket extraction, tuned on val and scored once on test

## Why

Phase 360 (revised) found that ECLIPSE's **localization head** beats lacuna-surface-fusion at k=1
(DCC 0.610 vs 0.495, −0.115 [−0.187, −0.038]) while ECLIPSE's **greedy-grow pipeline** only ties it
(0.500 vs 0.495) and loses the Jaccard tail. Two measurements say the loss is in the extraction step,
not the network:

- loc head 0.610 @1 vs grow 0.500 @1 — **11 points of the model's own signal discarded by grouping**.
- size-matching grow's pockets moved Jaccard@1 from 0.269 to 0.505 — **+0.236 from extent alone**.

Both of those were measured on test, so neither is a reportable gain. This phase re-derives them
honestly.

## Protocol, fixed before any test number is computed

- **Tune on val only.** The dumps carry a 60-chain val split, disjoint from the 182 test chains
  (verified: intersection 0, identical across all 3 arms x 8 seeds).
- **Selection objective, single scalar, pre-registered:** mean of val DCC@1, DCC@3, Jaccard@1,
  Jaccard@3. Low k, both criteria, because that is where the lacuna comparison is tight. Argmax over
  the grid picks exactly one configuration.
- **Test is scored once**, for the baseline and the selected configuration only. No grid on test.
- Baseline = the Phase 360 grow: r=12 A, 30 candidates, no trim, ranked by summed probability.

## Grid

| knob | values | what it does |
|---|---|---|
| `r` | 8, 10, 12, 14 | grow radius |
| `N` | none, 8, 10, 12, 14, 16, 20 | trim each pocket to its N highest-probability residues |
| `w` | 0, 0.05, 0.1, 0.2, 0.4 | re-rank by `prob_sum * exp(-w * dist(centre, loc_head_centre))` |

`w=0` is pure summed probability (the baseline ranking). The loc head enters only as a **ranking
prior** over candidates the probability field already produced; it never creates or moves a pocket.

Order of operations: grow -> trim to N -> recompute the probability-weighted centre -> re-rank.
Trimming therefore affects DCC as well as Jaccard, since it concentrates the centre on the core.

## Frames

The dumps' `c` (loc head) and `tc` (true centre) are in the model's CA-centroid-centred frame; grown
pockets are in the file frame. Conversion is `+ ca.mean(0)`, asserted per chain via the exact
identity `tc == centroid(labelled CA) - centroid(all CA)` established in Phase 360. The run asserts
loc@1 on test reproduces Phase 360's 0.610 before anything else is reported.

## Honest expectations

Tuning 140 configurations on 60 chains will overfit val. The val optimum will be optimistic and the
test number is the only one that counts. If the selected configuration does not beat the baseline on
test, that is the result and it gets written down.
