# Phase 381 pre-registration — the pocket ranking rule

Committed before any ranking figure exists. The Phase 379 records pickle and the Phase 327 grouping code
are reused unchanged; only the rule that **orders** the pockets varies.

## 0. Why

Phase 380 measured, for the first time, a large gap between what the candidate pool contains and what the
top of the list shows — at geometries that pass the guard:

| CV, guard-passing at depth 3 | pockets/chain | success@3 | pool reach | gap |
|---|---|---|---|---|
| `grow_K30_d12_m3` (adopted) | 3.03 | 0.695 | 0.712 | +0.017 |
| `grow_K30_d6_m2` | 8.22 | 0.626 | 0.780 | +0.154 |
| `grow_K60_d6_m2` | 15.95 | 0.609 | **0.875** | **+0.266** |

On the clean 37 the best guard-passing reach is 0.811 against success@3 0.568 (+0.243). The pockets are
there; the ranking rule does not put them in front. That rule has never been varied: `pockets327.py` has
ranked by **summed residue probability** since Phase 327, which favours large pockets, while the pools
with headroom are made of many small ones.

This phase does not touch the model, the grouping, the hit criterion or the guard.

## 1. Axes

**Geometries** (4), from Phase 380: `grow_K30_d12_m3` (adopted), `grow_K30_d12_m2` (Phase 380 candidate
B), `grow_K30_d6_m2` (candidate A), `grow_K60_d6_m2` (the largest guard-passing headroom).

**Report depth** k in {1, 3, 6, 12}.

**Ranking rules.** For a pocket with residue probabilities `w = p[g]`, size `n = len(g)`, centroids
`cen[g]`, in a chain whose 20th largest probability is `t20`. Label-free candidates:

| rule | score | note |
|---|---|---|
| `sum` | `w.sum()` | **adopted** |
| `mean` | `w.mean()` | |
| `max` | `w.max()` | |
| `median` | `median(w)` | |
| `sum_n025` | `w.sum()/n**0.25` | the sum-to-mean family, continuous in the exponent |
| `sum_n050` | `w.sum()/n**0.5` | |
| `sum_n075` | `w.sum()/n**0.75` | |
| `top3sum` | sum of the 3 largest `w` | caps the size advantage |
| `top5sum` | sum of the 5 largest `w` | |
| `top3mean` | mean of the 3 largest `w` | |
| `sumsq` | `(w**2).sum()` | size-additive but confidence-weighted |
| `count_top20` | `#{i in g : w_i >= t20}` | size-aware count, no probability magnitude |
| `rg` | `-`radius of gyration of `cen[g]` | pure-geometry control, expected weak |
| `sum_rg` | `w.sum()/(1+rg)` | compactness-penalised sum |
| `burial` | mean count of chain residues within 10 A of the pocket centre | pure-geometry control |
| `sum_burial` | `w.sum() * burial/100` | |

Two **references, not candidates**: `p2r_sum`, the sum of P2Rank's own residue scores over the pocket
(needs P2Rank, so it cannot live in the public tool — the same exclusion Phase 327 applied to its
P2Rank-re-ranked baseline); and `oracle_dcc`, which ranks by the true distance to the site centre and is
a ceiling, never adoptable.

4 geometries x 18 rules x 4 depths per population.

## 2. Populations

`cv` 760 (**selection only**), `strict114`, **`strict_clean` 37 (primary)**, `testother166`,
`testother_clean` 144. Clean membership from the Phase 374/376 flag files through `phase377/homflags.py`,
never the `clean` field in the pickle.

## 3. Metrics and guard

Phase 327's `summarise` at each depth, Phase 335's hit/near/far classes, pool reach over all pockets, both
guard terms. Guard unchanged: mean shown pocket size <= 25 **and** pooled shown site precision >= 0.8 x
pooled top-20 residue precision, per population. Paired chain bootstrap, 10,000 draws, seed 0, one shared
resample index per population so cells are comparable.

Note that a ranker preferring small pockets lowers `size` and raises `precision`, so it passes the guard
more easily. The guard is therefore not the binding constraint on this axis, and the honest comparison is
at **equal output budget**: section 6's V5 fixes `shown` residues at or below the adopted cell's.

## 4. Gates

- **G1** chain counts 760 / 166 / 114.
- **G2 (hard)** `sum` at the adopted geometry reproduces `p327a.log`'s `strict` and `test other` rows to
  the precision they were printed at (per-field half-ulp, as Phases 379-380 established).
- **G3 (hard)** Phase 335's classes at the adopted geometry, `sum`, depth 3: strict (79, 19, 16) and
  test-other (129, 15, 22).
- **G4 (hard — pool invariance)** reordering cannot change the pocket set, so for every geometry and
  population, `reach_dcc`, `reach_overlap` and `n_pockets` must be **identical across all 18 rules**. Any
  difference is a bug in the re-sorting, not a result.
- **G5 (hard — oracle identity)** `oracle_dcc` ranks the closest pocket first, so its success@1 must equal
  `reach_dcc` **exactly**, for every geometry and population.
- **G6 (hard)** `sum` reproduces Phase 380's two candidates: `grow_K30_d6_m2` at depth 12 gives clean-37
  0.7027 and test-other-clean 0.8403; `grow_K30_d12_m2` at depth 6 gives 0.6757 and 0.8264.

If any hard gate fails, the failure is reported and no ranking figure is.

## 5. Oracle accounting, fixed in advance

`oracle_dcc` at depth 1 equals the pool reach by construction (G5), so it measures nothing new; it is
included only to make the ceiling visible in the same table as the candidates. The quantity of interest is
**how much of the gap a label-free rule closes**: `(best label-free success@k) - (sum success@k)` as a
fraction of `(reach - sum success@k)` at the same geometry and depth.

## 6. Verdicts, fixed before the sweep runs

- **V1** *a label-free rule is a drop-in improvement* — yes iff some rule beats `sum` on CV at the
  **adopted geometry**, depth 3, under the guard, by >= +0.02 (the project's adopt bar).
- **V2** *ranker and geometry together beat the adopted cell* — yes iff some (rule, geometry, depth) that
  passes the guard beats the adopted cell's CV 0.6947 by >= +0.02.
- **V3** *the headroom is closable by a label-free rule* — yes iff at `grow_K60_d6_m2` some label-free rule
  reaches within 0.05 of that geometry's own pool reach at some depth passing the guard.
- **V4** *P2Rank information adds beyond the model's own* — yes iff `p2r_sum` beats the best label-free
  rule on CV by >= +0.02 at the same geometry and depth.
- **V5** *the gain survives at equal output budget* — yes iff some guard-passing (rule, geometry, depth)
  with CV `shown` <= 26.7 residues (the adopted cell's budget) beats CV 0.6947 by >= +0.02.

## 7. Adoption

Nothing is adopted in this phase. A candidate must be selected **on CV under the guard** and then reported
once on `strict114`, `strict_clean`, `testother166` and `testother_clean`, as Phase 327 did. Selection
runs over a large grid, so the CV figure of the argmax is optimistically biased and the once-reported
readout is the honest number. At n=37 the minimum detectable difference is about +-0.19, so a clean-37
"no" means underpowered, not refuted.
