# Phase 377 — pre-registration

Rescore every published `[clean]` figure on corrected homology membership. Phases 374–376 corrected the
flags; four published figures were selected by the old ones and could not be recomputed locally because
the residue predictions live on Kaggle. This fetches those two prediction dumps and rescores.

No model is run and nothing is refitted: both dumps are frozen 8-seed prediction sets already on Kaggle.

## The figures being rescored

From `phase277/results/phase277_analysis.txt`, dump `phase277d_full_preds.pt`
(`blackpearls1/phase277d-external-validation`):

| | as published | selected by |
|---|---|---|
| `pocketminer [clean]` | 6 proteins, 365 res, 104 pos, pooled PR 0.8870 ± 0.0528, ROC 0.9198 ± 0.0254; ensemble PR 0.9093 ROC 0.9367 | `pm_leak`, now 9 clean (Phase 376) |
| `csb_cryptic [clean]` | 16 proteins, 3143 res, 270 pos, pooled PR 0.3105 ± 0.0216, ROC 0.7573 ± 0.0244; protein-level PR 0.3744 ROC 0.7403; ensemble PR 0.3391 ROC 0.7813 | `csb_leak`, now 25 clean (Phase 374) |

From `phase311/phase311_summary.json`, dump `phase311_ext_preds.pt`
(`blackpearls1/phase311-stack3-external`) — the final stack3 model:

| | as published | selected by |
|---|---|---|
| `pocketminer_clean` | 6 proteins, `roc_seed_mean` 0.9469, `pr_seed_mean` 0.9143, `roc_ens` 0.9692 | `pm_leak`, now 9 clean |
| `csb_cryptic_clean` | 16 proteins, `roc_seed_mean` 0.7730, `pr_seed_mean` 0.3246, `roc_ens` 0.7898, `protein_roc_ens` 0.7529 | `csb_leak`, now 25 clean |

## Two figures that have never had a clean split, and will get one

`phase311_summary.json` also stores `cryptobench_strict` (16 chains, `roc_ens` 0.7489, `roc_seed_mean`
0.7405) and `cryptobench_test` (`roc_ens` 0.9079). Neither was ever split by homology. With corrected
`cbtest_leak` they can be: **12 clean / 4 leaked** on the strict cryptic chains and **156 clean / 26
leaked** on the full test set. Both splits are reported.

## Gates

For each dump, before any corrected figure is reported:

1. Every `[all]` figure must reproduce its published value to within 1e-3.
2. Every old-`[clean]` figure must reproduce its published value to within 1e-3 **using the old flags**.

Gate 2 is the one that matters: it proves the rescoring path is the same one that produced the published
numbers, so a difference afterwards is the flags and nothing else. A dump that fails either gate is
reported as a failed gate and not rescored.

Scoring mirrors `analyze277.py` and `analyze311.py` exactly: PocketMiner pooled over its evaluated
(non-masked) residues only; the benchmark set pooled and per protein; per-seed mean over 8 seeds and the
8-model mean-probability ensemble reported separately; per-protein figures over chains with both classes
present.

## Resolving the 34-of-35 ambiguity

Phase 376 §3 flagged that Phase 277d evaluated 34 usable PocketMiner chains of 35 and that it was not
determinable locally whether the unusable chain is among the 3 that flipped clean — so the corrected
clean population was 8 or 9. The dump's own key set settles it, and the answer is reported either way.

## Direction, and what would count against the project

Clean groups can only grow, and the chains joining them were wrongly excluded, so these figures can move
either way. The `[clean]` rows are the project's generalisation argument, so **a fall would weaken it and
a rise would strengthen it**; I have no prediction and am recording that I have none. Both are reported
in full, as are any figures whose relationship to their `[all]` counterpart changes sign.

A specific risk worth naming in advance: Phase 311's `pocketminer_clean` (0.9469) currently sits *above*
`pocketminer_all` (0.9261), which is the comfortable direction. On 9 chains it may fall below. That is
reported as plainly as the opposite result would be.
