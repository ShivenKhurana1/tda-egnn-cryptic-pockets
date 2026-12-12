# Phase 381 — the ranking rule is not the lever, and the headroom lives entirely at rank 1

Pre-registered in `prereg381.md` (`0b3f449`) before any ranking figure existed. 4 geometries x 18 rules x
4 depths x 5 populations. No model was run, no grouping changed: for each geometry the Phase 327 code
produced exactly the pockets it always does, and this phase only re-ordered them.

## 1. Gates — all six passed

```
G1 chain counts {'cv': 760, 'testother166': 166, 'strict114': 114}                        PASSED
G2 strict114 / testother166 reproduce p327a.log to the printed precision                  PASSED
G3 Phase 335 classes: strict (79,19,16), test-other (129,15,22)                           PASSED
G4 pool invariance across all 18 rules, 4 geometries, 5 populations                       PASSED
G5 oracle@1 == pool reach everywhere                                                      PASSED
G6 `sum` reproduces Phase 380's candidates A (0.7027 / 0.8403) and B (0.6757 / 0.8264)    PASSED
```

G4 is the one that makes the rest meaningful: reordering cannot change the pocket set, so `reach_dcc`,
`reach_overlap` and `n_pockets` had to be bit-identical across all 18 rules in all 20 geometry-population
combinations. They were. Any apparent "ranker improves the pool" would have been a re-sorting bug.

## 2. Verdicts

| verdict | outcome |
|---|---|
| V1 a label-free rule is a drop-in improvement at the adopted geometry | **no** — best `max`, +0.0040 against a +0.02 bar |
| V2 rule and geometry together beat the adopted cell | **YES** — 67 cells, best `grow_K30_d6_m2 \| sum \| k12` at 0.7803 |
| V3 the headroom is closable by a label-free rule | **no** — at `grow_K60_d6_m2`, reach 0.875, best label-free 0.754 |
| V4 P2Rank information adds beyond the model's own | **no** — `p2r_sum` ties the best label-free exactly |
| V5 the gain survives at equal output budget | **YES** — 35 cells under 26.7 residues shown |

**V2's winner carries the adopted rule.** At `grow_K30_d6_m2` with 8.05 pockets per chain, depth 12 shows
every pocket, so the order is irrelevant and **all 16 label-free rules tie at exactly 0.7803**. A
256-cell search therefore reselects Phase 380's candidate A unchanged. The gain is geometry and depth; the
rule contributes nothing to it.

## 3. The rule does not matter where it is currently applied

At the adopted geometry, depth 3, on CV, all 16 label-free candidates fall between 0.654 and 0.699 — the
adopted `sum` is 0.6947 and the best is 0.6987. Reported once on the held-out populations, the best rule
(`max`) is indistinguishable from `sum`:

| population | n | `sum` | `max` | paired `max` − `sum` [95%] | oracle |
|---|---|---|---|---|---|
| strict114 | 114 | 0.6930 | 0.6930 | +0.0000 [+0.0000, +0.0000] | 0.7018 |
| strict_clean | 37 | 0.6216 | 0.6216 | +0.0000 [+0.0000, +0.0000] | 0.6216 |
| testother166 | 166 | 0.7771 | 0.7831 | +0.0060 [+0.0000, +0.0181] | 0.7831 |
| testother_clean | 144 | 0.7847 | 0.7917 | +0.0069 [+0.0000, +0.0208] | 0.7917 |

The reason is structural: the adopted geometry generates 3.03 pockets per chain, so depth 3 shows almost
all of them and ordering has nothing to work with. On the two test-other populations `max` already
**equals the oracle** — at this geometry the ranking problem is solved, and it is worth 0.007.

## 4. Where the rule does matter, every simple rule fails

The fraction of the ranking gap closed by the best guard-passing label-free rule, CV, depth 3:

| geometry | pockets/chain | `sum` | best label-free | pool reach | gap | closed |
|---|---|---|---|---|---|---|
| `grow_K30_d12_m3` (adopted) | 3.03 | 0.6947 | `max` 0.6987 | 0.7118 | 0.0171 | **23.1%** |
| `grow_K30_d12_m2` | 3.68 | 0.6987 | `max` 0.7053 | 0.7368 | 0.0382 | **17.2%** |
| `grow_K30_d6_m2` | 8.22 | 0.6263 | `sum_burial` 0.6368 | 0.7803 | 0.1539 | **6.8%** |
| `grow_K60_d6_m2` | 15.95 | 0.6092 | `sum_n075` 0.6303 | 0.8750 | 0.2658 | **7.9%** |

The larger the headroom, the smaller the share a simple rule takes. The 16-rule family spans the
sum-to-mean exponent family (`sum`, `n^0.25`, `n^0.5`, `n^0.75`, `mean`), order statistics (`max`,
`median`, `top3sum`, `top5sum`, `top3mean`), confidence weighting (`sumsq`), a threshold count
(`count_top20`), compactness (`rg`, `sum_rg`) and burial (`burial`, `sum_burial`) — and none of it
discriminates among many small candidate pockets. The two pure-geometry controls behave as controls
should: `rg` collapses to 0.271 and `burial` to 0.480 at the rich geometry, so the probabilities, not the
shape, carry what signal there is.

One real but useless trend: at the rich geometry the exponent family is monotone up to 0.75 — `sum`
0.6092, `n^0.25` 0.6122, `n^0.5` 0.6250, `n^0.75` 0.6303 — then `mean` falls back to 0.5947. An interior
optimum exists near `n^0.75`; it is worth +0.021 at a geometry that is 0.065 *worse* than the adopted one.

## 5. The headroom is a rank-1 problem, not a depth problem

G5 required `oracle@1 == reach`. The table shows the stronger fact: the oracle is **flat in depth** at
every geometry, so `oracle@1 = oracle@3 = oracle@12 = reach`. One pocket suffices if it is the right one.

| population | adopted success@1 | adopted-geometry ceiling | rich-geometry ceiling |
|---|---|---|---|
| cv | 0.5224 | 0.7118 | **0.8750** |
| strict114 | 0.5000 | 0.7018 | 0.8509 |
| **strict_clean** | **0.4595** | 0.6216 | **0.7838** |
| testother166 | 0.5723 | 0.7831 | 0.8976 |
| testother_clean | 0.5764 | 0.7917 | 0.8958 |

So on the homology-clean 37 a perfect rank-1 scorer over a rich, guard-passing pool would give **0.784
against today's 0.459**. That reframes Phase 380: showing 6 or 12 pockets buys recall by enlarging the
answer, which is a substitute for ranking rather than ranking. The same recall is available at rank 1 to
anything that can tell the pockets apart.

> **Answered (Phase 382).** The learned pocket-level scorer this section pointed to was trained: 27
> label-free features, logistic regression and gradient-boosted trees, 12,119 training pockets, a clean
> shuffled-label control. It does **not** close the gap. Out-of-fold it takes 5.3% of the rank-1 headroom
> and +0.0132 at depth 3, it is slightly *worse* than `sum` at the adopted geometry, and it never changes
> which configuration CV selects. It lifts rank 1 by about +0.12 on general CryptoBench chains and by
> **+0.000 [-0.081, +0.081] on the homology-clean cryptic 37**. The ceiling quoted below therefore stands
> unreached, and the gap is not in the pocket representation. See `phase382/RESULTS382.md`.

## 6. What this closes and what it opens

Closed: the ranking **rule** as a cheap lever. Pocket-level features computable in closed form from the
residue probabilities and the coordinates do not separate these pockets, and neither do P2Rank's own
residue scores (V4). Phase 335's re-centring null, Phase 379's candidate-count null and this rule null now
cover every post-hoc transformation of a fixed set of residue probabilities.

Open, and now quantified: a **learned pocket-level scorer** — a model change, not a rule change, with a
measured ceiling of +0.32 at rank 1 on the clean 37 and +0.27 at rank 3 on CV. Phase 380's candidates A
and B remain the only adoptable gains found so far.

## 7. Limits

- Sixteen rules are a family, not a proof. "No label-free rule helps" means none of these, and they were
  chosen before seeing any result but by me, from one view of the problem.
- The CV argmax is **degenerate across all 16 rules**, so V2's "YES" carries no information about rules.
- The clean-37 column is n=37, MDE about +-0.19; every "no" there is underpowered as well as negative.
- Selection ran over 256 label-free cells, so the CV figure of any argmax is optimistically biased. The
  once-reported readouts in section 3 were not selected on.
- The hit criterion (8 A to the probability-weighted centre), the grouping, the guard and the residue
  probabilities themselves were all held fixed.
- `oracle_dcc` and `p2r_sum` are references, never adoptable: the first uses the labels, the second needs
  P2Rank, which cannot live in the public tool.
