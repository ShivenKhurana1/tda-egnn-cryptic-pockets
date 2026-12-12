# Phase 382 — a learned pocket scorer does not close the gap, and the cryptic chains get nothing

Pre-registered in `prereg382.md` (`088cff2`); script committed (`d8c1905`) before any fitted figure
existed. No EGNN retrained, no grouping changed: for each geometry the Phase 327 code produced exactly the
pockets it always does, and a model learned from 27 label-free features re-ordered them.

## 1. Gates — all six passed

```
G1 chain counts {'cv': 760, 'testother166': 166, 'strict114': 114}                        PASSED
G2 `sum` reproduces Phase 381 at all three geometries (cv 0.6947/0.6263/0.6092,
   strict_clean 0.6216/0.5946/0.5676)                                                     PASSED
G3 pool reach unchanged by any scorer, every geometry and population                      PASSED
G4 all 27 features bit-identical under permuted labels (0 mismatches)                     PASSED
G5 every cv chain in exactly one held-out fold (152 x 5)                                  PASSED
G6 oracle@1 == pool reach everywhere                                                      PASSED
```

Training sets: 2,301 pockets at the adopted geometry (hit rate 0.308), 6,245 at `grow_K30_d6_m2` (0.240),
12,119 at `grow_K60_d6_m2` (0.152).

**The shuffled-label control is clean**, which is what licenses reading anything else here. Out-of-fold
success@3 for a model trained on permuted labels: 0.678 / 0.526 / 0.400 against `sum`'s 0.695 / 0.626 /
0.609 — below the baseline at every geometry, and far below at rank 1 (0.324 / 0.233 / 0.182). The
pipeline does not leak.

## 2. Verdicts

| verdict | outcome |
|---|---|
| V1 a learned scorer beats `sum` within CV at depth 3 | **no** — best +0.0132, against a +0.02 bar |
| V2 it beats `sum` at rank 1 | **YES** — +0.0276 out-of-fold, but see below |
| V3 it closes >= 25% of the rank-1 gap | **no** — **5.3%** of a 0.493 gap |
| V4 the shuffled control is clean | **YES** |
| V5 the rank-1 gain survives on held-out clean chains | **YES on test-other, NO on the cryptic chains** |

**A correction to how I posed V1.** The script maximises the same-geometry gain over all depths, so its
argmax landed at depth 1 and V1 printed the rank-1 number. V1 is about depth 3, where the largest gain is
**+0.0132** at `grow_K60_d6_m2` — under the bar. The table in section 3 gives every cell.

## 3. Out-of-fold, learned minus `sum` at the same geometry and depth

This is the comparison that isolates the scorer; `vs_adopted` would mix in the geometry and depth change
Phase 380 already measured.

| geometry | k=1 | k=3 | k=6 | k=12 |
|---|---|---|---|---|
| `grow_K30_d12_m3` (adopted) | −0.0026 | −0.0026 | +0.0000 | +0.0000 |
| `grow_K30_d6_m2` | **+0.0276** | +0.0026 | −0.0039 | +0.0000 |
| `grow_K60_d6_m2` | **+0.0263** | +0.0132 | −0.0118 | — |

**At the adopted geometry a learned scorer is slightly worse than summed probability**, at every depth. It
helps only at rank 1 at the rich geometries, and the levels it reaches there (0.409, 0.408) remain far
below the adopted cell's own rank-1 of **0.522**. The CV argmax over every guard-passing cell is unchanged
at `grow_K30_d6_m2 | sum | k12` = 0.7803, with `logreg` and `hgb` tying it **exactly** — at full depth all
pockets are shown and the order is irrelevant.

So the learned scorer never changes which configuration CV selects, and the best learned cell on each
held-out population beats the adopted deliverable only through that degenerate depth-12 cell, whose
numbers are Phase 380 candidate A's verbatim (+0.0811 strict_clean, +0.0556 testother_clean).

## 4. The rank-1 gain is real on test-other and absent on the cryptic chains

`logreg` minus `sum` at rank 1, same geometry, paired chain bootstrap:

| population | n | `grow_K30_d6_m2` | `grow_K60_d6_m2` |
|---|---|---|---|
| testother_clean | 144 | **+0.1250 [+0.0764, +0.1806]** | **+0.1181 [+0.0625, +0.1806]** |
| testother166 | 166 | **+0.1145 [+0.0663, +0.1687]** | **+0.0964 [+0.0422, +0.1566]** |
| strict114 | 114 | +0.0175 [−0.0351, +0.0702] | +0.0263 [−0.0175, +0.0702] |
| **strict_clean** | **37** | **+0.0000 [−0.0811, +0.0811]** | **−0.0270 [−0.0811, +0.0000]** |

The dissociation is the result of this phase. On general-difficulty CryptoBench chains the learned scorer
lifts rank-1 by about 0.12, decisively. **On the cryptic chains — the project's target — it delivers
exactly nothing**, and at the richest geometry it is negative. At n=37 the clean cryptic estimate cannot
exclude a moderate effect, but it is not merely underpowered: the point estimate is 0.000 and the 114-chain
strict population, with three times the power, gives +0.018 with an interval straddling zero.

**One anomaly I cannot explain and am not going to paper over.** The out-of-fold CV estimate of the rank-1
gain is +0.028, and the held-out test-other readout is +0.125 — four times larger, in the direction that
should not happen for an honest estimator. Candidates: the once-report refits on 760 chains against the
folds' 608; the CV chains are Phase 96 pool proteins while test-other is CryptoBench, so the populations
differ; CV chains may be homologous to each other, which would make the out-of-fold estimate pessimistic
rather than optimistic. I have no way to separate these here. What it means practically: the *direction*
replicates, the *size* is not trustworthy, and the pre-registered decision rule selects on CV, where the
depth-3 gain is +0.013 and the scorer is not adoptable.

## 5. What the model learned

Standardised `logreg` coefficients at `grow_K60_d6_m2`, largest first: `sum` **−1.073**, `sumsq` **+1.014**,
`mean` +0.648, `n` +0.348, `std` +0.312, `chain_p20` −0.293, `burial_rel` +0.264, `count_top20` +0.226,
`dist_best` −0.223, `min` +0.197.

A negative weight on summed probability beside a positive weight on summed *squared* probability is a
preference for **concentrated** pockets over merely large ones — a non-monotone combination that none of
Phase 381's 16 rules could express, since every one of them was monotone in a single direction. So the
learned scorer does find signal the rule family could not. It is worth 0.12 at rank 1 on general chains
and 0.00 on cryptic ones.

## 6. What this closes, and where the project goes

The pre-registration said a null here redirects the project, so: **the rank-1 gap on cryptic chains is not
in the pocket representation.** Twenty-seven label-free features, two model families, 12,119 training
pockets and a clean leakage control do not move the clean cryptic 37 off 0.405 at rank 1 or 0.595 at depth
3. Together with Phase 335's re-centring null, Phase 379's candidate-count null and Phase 381's rule null,
every post-hoc transformation of a fixed set of residue probabilities is now measured and exhausted.

What remains is the residue probabilities themselves. **Correction (Phase 383): the sentence that stood
here called the ENM-conformer work "the one live hypothesis" on the strength of Phase 350's openness
anti-correlation. That figure is Phase 350's gate 0a — a check that the Hessian is correct, not the
hypothesis — and Phase 350's kill criterion fired, closing mechanics as a ranking feature.** An
ENM-*conformer* run is a different experiment (it changes the model's input rather than re-ranking fixed
pockets, so Phase 350 does not refute it), but it is bounded by Phase 312, the ceiling for any
conformation-sampling approach: the true ligand-bound backbone is worth +0.042 protein AUC on 16 cryptic
chains, with a 95% interval of [−0.005, +0.099]. Phase 380's candidates A and B remain the only adoptable gains
found in this line of work.

## 7. Limits

- Twenty-seven features and two model families, both fixed before fitting but chosen by me from one view
  of the problem. "Nothing learnable helps" means nothing in this space.
- No hyperparameter was tuned — honest, and also a cap on capability. A larger model class on 12,119
  pockets with a 0.152 hit rate would mostly overfit, but that is an argument, not a measurement.
- The within-CV split is grouped by chain, **not** by sequence cluster; the flag files do not cover CV. The
  out-of-fold estimate is therefore not homology-controlled within CV.
- A reranker trained on pool chains inherits the EGNN's homology exposure, which is why only the clean
  populations are read as held-out. Those are n=37 and n=144.
- `oracle_dcc` and the ceilings are label-using references, never adoptable. A reranker would also be a new
  artefact in the public tool rather than a parameter change, which Phase 327's tool-eligibility argument
  would have to cover — moot, since nothing here is adoptable.
