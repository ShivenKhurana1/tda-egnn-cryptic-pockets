# Phase 382 pre-registration — a learned pocket-level scorer

Committed before any model is fitted. Reuses the Phase 379 records pickle and the Phase 327 grouping code
unchanged. No EGNN is retrained; the residue probabilities are inputs, fixed.

## 0. Why, and what would count as an answer

Phase 381 showed the ranking **rule** is a null: 16 closed-form label-free rules close 7.9% of the gap at
the richest guard-passing geometry, and nothing beats `sum` at the adopted one. It also showed the gap is
a **rank-1** problem — the oracle is flat in depth, so one pocket suffices if it is the right one:

| population | adopted success@1 | adopted-geometry ceiling | `grow_K60_d6_m2` ceiling |
|---|---|---|---|
| cv | 0.5224 | 0.7118 | **0.8750** |
| strict_clean | 0.4595 | 0.6216 | **0.7838** |

This phase asks whether anything *learnable* from label-free pocket features closes it. The answer is
informative either way:

* **If a learned scorer closes a useful part of the gap**, a reranker is the next deliverable.
* **If it does not**, the gap is not in the pocket representation — it is in the residue probabilities,
  and the next move is the ENM-conformer work, not a reranker. A null here is the result that redirects
  the project, so it is worth the same care as a positive.

## 1. Task, data and the homology caveat

One row per pocket. Binary target `hit` = pocket centre within 8 A of the site centre — the project's own
criterion. Pockets are scored, then ranked within their chain by the predicted probability.

**Training data: the 760 CV chains only.** Their deployed probabilities are out-of-fold with respect to
the EGNN (they are held-out Phase 322b predictions), so training a reranker on them does not re-use the
EGNN's own fit. **But the CV chains are Phase 96 pool chains, so a reranker trained on them inherits
exactly the EGNN's homology exposure to the evaluation sets** — 73 of 98 benchmark cryptic chains and 26
of 182 CryptoBench test chains have a >=30% identity pool homolog (Phase 374/376). Gains on the leaked
subsets are therefore suspect by construction, and **`strict_clean` (37) and `testother_clean` (144) are
the honest readouts**, as in every phase since 371.

A second exposure I cannot remove: CV chains may be homologous to each other, and the flag files do not
cover CV. The within-CV estimate is therefore grouped by chain but **not** by sequence cluster, so it is
an upper bound on within-CV generalisation. The once-reported strict/test-other readout is not affected by
this, which is why selection is decided on CV and belief is placed on the once-report.

## 2. Features — label-free by construction

For a pocket with residue indices `g` in a chain with probabilities `p`, centroids `cen`, CA coords `ca`:

**Pocket-intrinsic (13).** `n`; `w.sum()`, `w.mean()`, `w.max()`, `w.min()`, `median(w)`, `w.std()`;
`top3sum`, `top5sum`, `top3mean`; `sumsq`; `count_top20`; radius of gyration of `cen[g]`.

**Chain context (9) — what a per-pocket rule cannot express.** rank of the pocket by `sum` within the
chain; `w.sum()` divided by the summed `sum` over all pockets of the chain; `w.max()` divided by the
chain's maximum probability; `n` divided by chain length; number of pockets in the chain; chain length;
chain mean probability; chain `p20`; the pocket's `sum` minus the chain's best pocket `sum`.

**Geometric context (5).** burial, the count of chain residues within 10 A of the pocket centre, and that
count divided by the chain's mean over its pockets; distance from the pocket centre to the chain centroid
divided by the chain's radius of gyration; distance to the nearest other pocket centre; distance to the
centre of the chain's highest-`sum` pocket.

27 features. **None reads `y`.** Gate G4 enforces this by recomputing every feature on records whose `y`
has been randomly permuted and requiring bit-identical features.

`p2r` (P2Rank's residue scores) is **excluded** from the model: it cannot live in the public tool. It is
reported separately as a reference arm, as Phases 327 and 381 did.

## 3. Models — fixed hyperparameters, no tuning

1. **`sum`** — the adopted rule, the baseline.
2. **`logreg`** — `LogisticRegression(penalty="l2", C=1.0, max_iter=2000)` on features standardised with
   the training fold's mean and standard deviation.
3. **`hgb`** — `HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
   min_samples_leaf=20, l2_regularization=1.0, random_state=0)`.
4. **`shuffled`** — `hgb` trained on labels permuted within the training fold. A pipeline-leakage control:
   its out-of-fold success must land at or below `sum`.
5. **`oracle_dcc`** — the ceiling, never adoptable.

No hyperparameter is tuned on any result. Within-CV estimates come from `GroupKFold(n_splits=5)` grouped
by chain, so every chain's pockets are scored by a model that never saw that chain; each chain appears in
exactly one held-out fold (gate G5). For the once-report, the model is refitted on **all 760 CV chains**
and applied unchanged to the evaluation populations.

## 4. Geometries and depths

Three, from Phases 380-381: `grow_K30_d12_m3` (adopted), `grow_K30_d6_m2` (Phase 380 candidate A),
`grow_K60_d6_m2` (the richest guard-passing pool). Depths k in {1, 3, 6, 12}. Guard unchanged: mean shown
pocket size <= 25 and pooled shown site precision >= 0.8 x pooled top-20 residue precision, per
population. Paired chain bootstrap, 10,000 draws, seed 0, one shared resample index per population.

## 5. Gates

- **G1** chain counts 760 / 166 / 114.
- **G2 (hard)** `sum` reproduces Phase 381 at all three geometries: CV success@3 0.6947 / 0.6263 / 0.6092,
  and `strict_clean` 0.6216 / 0.5946 / 0.5676.
- **G3 (hard)** pool reach is unchanged by any scorer, at every geometry and population — reordering
  cannot change the pocket set.
- **G4 (hard — no label leakage)** every feature is bit-identical when recomputed on records whose `y` is
  randomly permuted (seed 382).
- **G5 (hard)** the 5-fold grouped split assigns each of the 760 chains to exactly one held-out fold, and
  out-of-fold predictions exist for every pocket.
- **G6 (hard)** `oracle_dcc` success@1 equals pool reach at every geometry and population.

## 6. Verdicts, fixed before anything is fitted

- **V1** *a learned scorer beats `sum` within CV* — yes iff `logreg` or `hgb` beats `sum`'s out-of-fold
  success@3 by >= +0.02 at some geometry, under the guard.
- **V2** *it beats it at rank 1* — the same, on success@1.
- **V3** *the learned scorer closes a useful share of the rank-1 gap* — yes iff at `grow_K60_d6_m2` the
  best learned out-of-fold success@1 closes >= 25% of `reach - sum success@1`.
- **V4** *the control is clean* — yes iff `shuffled`'s out-of-fold success@3 is <= `sum`'s + 0.01 at every
  geometry. **A "no" here invalidates V1-V3**, which are then reported as void rather than as results.
- **V5** *the within-CV gain survives on held-out chains* — yes iff, for the CV-selected scorer and cell,
  the paired difference against the adopted cell excludes 0 on `testother_clean` (n=144, the largest clean
  population). Reported alongside `strict_clean`, which at n=37 cannot settle it.

## 7. Adoption

Nothing is adopted here. A scorer must win on CV under the guard and then be reported once on
`strict114`, `strict_clean`, `testother166`, `testother_clean`. A reranker is also a new artefact in the
public tool, not a parameter change, so adoption would need the tool-eligibility argument Phase 327
applied to P2Rank, and that is out of scope for this phase.
