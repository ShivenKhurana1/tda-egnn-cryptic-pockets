# Phase 380 pre-registration — grouping geometry on homology-clean chains

Committed before any sweep figure exists. The records pickle was rebuilt in Phase 379 and is reused
unchanged; `pockets327.py` is imported, not reimplemented.

## 0. What this adds to Phase 379

Phase 379 swept the **candidate count** `K` and the **report depth** at the adopted geometry
(`grow`, d=12) and found, on the homology-clean 37: pool reach equals success@3 exactly (0.622) because
only 2.89 pockets are generated per chain; the guard fails from K=40 on; no guard-passing cell beats
0.622. It held `method` and `d` fixed and says nothing about them.

The geometry was swept once, in Phase 327a: 18 configurations, `link` × K∈{20,30,40} × d∈{6,8,10} and
`grow` × K∈{20,30,40} × d∈{8,10,12}, selected on CV under the guard, giving (`grow`, 30, 12.0). Two
things make it worth re-opening:

1. **The selected `d`=12 is the maximum of `grow`'s pre-registered range.** The grid boundary and the
   optimum coincide, so d>12 has never been tested; a boundary optimum is the signature of a range set
   too narrow, not of an interior best.
2. **The homology-clean 37 have never seen the grid.** Phase 327 selected and reported on populations
   that are 77/114 leaked.

**H1 (the reason to look).** Geometry trades pocket *count* against pocket *size* at **fixed candidate
count**. Unlike K it adds no low-probability residues, so it could raise depth-limited reach without
diluting precision — the exact failure mode that killed the K axis in Phase 379.

**H2 (the competing mechanism).** `min_size=3` deletes groups below three residues. A finer geometry
produces many such groups, so it may *lower* pocket count and reach. H2 is why `min_size` is in the grid:
sweeping `d` alone would strangle small `d` and wrongly acquit fine geometry.

## 1. Axes

| axis | values | adopted |
|---|---|---|
| `method` | link, grow | grow |
| `d` (A) | 4, 6, 8, 10, 12, 14, 16 | 12 |
| `K` | 20, 30, 40, 60 | 30 |
| `min_size` | 2, 3, 4 | 3 |
| report depth `k` | 1, 3, 6, 12 | 3 |

168 geometry cells; depths and populations are derived from each cell at no extra cost.

## 2. Populations

`cv` 760 (**selection only**), `strict114`, **`strict_clean` 37 (primary)**, `testother166`,
`testother_clean` 144. Clean membership comes from `phase374/out/phase374_homology.json` and
`phase376/out/phase376_homology.json` through `phase377/homflags.py`, never from the `clean` field
inside the records pickle.

## 3. Metrics

Phase 327's `summarise` at each depth (success@1/@3-equivalent, 6 A variant, overlap, precision, size,
shown, pockets); Phase 335's hit/near/far classes; **pool reach** (`reach_dcc`, `reach_overlap`) over
every pocket regardless of rank; both guard terms. Paired chain bootstrap, 10,000 draws, seed 0, paired
within chain because every cell scores the same chains.

## 4. Guard (unchanged)

Mean top-3 pocket size <= 25 **and** pooled top-3 site precision >= 0.8 x pooled top-20 residue
precision, with `p20` computed per population.

## 5. Gates

- **G1** chain counts 760 / 166 / 114.
- **G2 (hard)** the adopted cell reproduces `p327a.log`'s `strict` and `test other` rows to the
  precision those rows were printed at (per-field half-ulp, as Phase 379 established: 5.1e-4 for rates,
  5.1e-2 for `size`/`shown`).
- **G3 (hard)** Phase 335's classes on strict (79/19/16) and test-other (129/15/22).
- **G4 (hard — the selection gate)** the guard-constrained argmax of CV success@3 over Phase 327a's own
  18 configurations is (`grow`, 30, 12.0). This tests the geometry axis end to end: if the rebuilt
  instrument reselects the adopted configuration from the published grid, the axis is being measured the
  way Phase 327 measured it.
- **G5 (diagnostic, not pass/fail)** all 18 published CV cells reported against the computed value with
  the signed difference.

**G5 is a diagnostic because CV is already known not to reproduce exactly, and the disagreement is
between two published artifacts, not between them and the rebuild.** `p327a.log` prints CV success@3
**0.699** for (`grow`,30,12); `p335_precheck.log` prints `cv: n 760 | hit 528 (0.695)` for the same
configuration and the same 760 chains. 528/760 = 0.6947, so the two differ by about 3 chains. The
rebuilt instrument gives 0.6947 and so agrees with the later artifact. Strict (79, 0.693) and test-other
(129, 0.777) agree across both artifacts and in the rebuild. G5 therefore records the size and the
*pattern* of the disagreement: if `precision`, `shown` and `size` match while `s1`/`s3` differ, it is a
few chains sitting on the 8 A hit boundary — a prediction difference, not a grouping-code difference —
and the selection decision (G4) is what has to survive.

## 6. Verdicts, fixed before the sweep runs

- **V1** *a different geometry beats the adopted one on the clean 37 under the guard* — yes iff some
  guard-passing cell's paired difference against the adopted cell excludes 0 on `strict_clean`.
- **V2** *the adopted d=12 is a grid-boundary artifact* — yes iff a guard-passing cell with d>12 beats
  d=12 on CV by >= +0.02 (the project's adopt bar).
- **V3** *`min_size` is a live lever* — yes iff some guard-passing cell with min_size != 3 beats the
  adopted cell on CV by >= +0.02.
- **V4** *geometry raises the pool ceiling at fixed K* — yes iff some geometry at K=30 exceeds the
  adopted cell's `strict_clean` reach of 0.622 with the paired difference CI excluding 0.
- **V5** *the guard binds the geometry axis too* — yes iff the best `strict_clean` cell in the whole
  sweep fails the guard.

## 7. Adoption

Nothing is adopted in this phase. Any change must be selected **on CV under the guard** and then
reported once, as Phase 327 did. A cell that wins on the clean 37 is selection on the evaluation set and
is reported as exploratory only. At n=37 the minimum detectable difference is about +-0.19, so a "no"
verdict means underpowered, not refuted.
