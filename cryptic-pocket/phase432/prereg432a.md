# Phase 432a pre-registration — where the predictions actually land, and why

Written before any figure in this phase. Zero GPU, zero network. Stage (a) of Phase 432; the
reweighted training kernel is pre-registered separately in `prereg432b.md`, **after** this
stage reports, because what this finds is allowed to change the kernel's design.

## 0. The question

Phase 431 established that all 14 clean-37 misses are reach failures: no candidate pocket
covers the site at any rank, and at 2.89 pockets per chain the top-3 cut never binds. It did
not ask the next question — **if the pockets are not at the site, where are they, and what put
them there?**

The hypothesis under test is the one Phase 431 section 5 names: the model's node features
include Phase 227's 17 plain-geometry descriptors, which that notebook's own docstring
describes as "neighbour counts at 6 radii, relative SASA, half-sphere exposure, local shape
eigen-ratios, ray buriedness, convex-hull depth, residue depth" — an entirely burial-and-
openness family. A cryptic site in apo is *collapsed*: its residues are packed, with no cavity
between them. So the prediction should land on whatever **is** open, and the true site should
look packed.

## 1. Population and the prediction under test

The clean 37 (Phase 377's corrected flags), split 23 hit / 14 miss by the adopted
configuration, reproduced from integer counts against Phase 419's stored reference (GATE A,
as in Phase 431).

For each chain, two locations:
- **PRED** — the residues of the **rank-1 pocket** of the adopted configuration.
- **SITE** — the residues with `y > 0`.

and two descriptors of each, both computable locally from the records:
- **`pack`** — mean over the location's residues of the count of heavy atoms within 12 A of the
  residue's CA. This is Phase 164's own burial feature, the one that notebook found recovers
  most of the TDA gain, and a member of the Phase 227 family.
- **`sph`** — mean over the location's residues of the number of `cavity416.py` alpha-sphere
  centres within 5 A, with `cavity416.py`'s published window (`R_MIN, R_MAX = 3.4, 6.2`,
  `BURY_RADIUS = 8.0`) untouched. This is apo cavity volume, measured where the location is.

## 2. Tests, fixed here

Paired over chains, Wilcoxon signed-rank, two-sided, on the 14 misses as the primary family
and the 23 hits as a control:

- **T1** `sph(PRED) - sph(SITE)` on the misses.
- **T2** `pack(PRED) - pack(SITE)` on the misses.
- **T3, T4** the same two on the 23 hits, as the control. On a hit chain PRED and SITE largely
  coincide, so a large signed difference there would mean the descriptors, not the model, are
  doing the separating.

Four tests, **Bonferroni 0.05/4 = 0.0125**, fixed here. Effect sizes are reported as the median
paired difference beside each p, because n = 14 makes a p-value a weak summary.

## 3. Predictions, recorded before computing

- **B1** T1 is positive and clears 0.0125: on the chains we miss, the rank-1 pocket sits where
  there is **more** apo cavity than at the true site.
- **B2** T2 is negative and clears 0.0125: the rank-1 pocket sits where the structure is **less**
  packed than at the true site.
- **B3** Neither control (T3, T4) clears 0.0125.
- **B4** On at least 8 of the 14 misses, the rank-1 pocket is the chain's **largest** cavity by
  alpha-sphere count among the generated pockets.
- **B5** The site-mean `pack` of the 14 misses is **higher** than that of the 23 hits
  (unpaired, reported but not one of the four corrected tests): the sites we miss are the
  packed ones.

## 4. Gates

- **GATE A** — the hit/miss split reproduces Phase 419's stored reference from integer counts
  (23/37), and the population is built from Phase 377's corrected flags, never the records'
  superseded `r["clean"]` field (Phase 431's own defect, asserted against).
- **GATE B** — `cavity416.py`'s constants are its published ones, asserted by reading three
  literal strings out of that file, so the cavity measurement cannot drift.
- **GATE C** — `pack` and `sph` recomputed for two named chains by an independent path, to 1e-9.
- **GATE D** — on hit chains, the rank-1 pocket must be within 8 A of the site centroid for at
  least 20 of 23 (a hit can be scored by rank 2 or 3), as a check that PRED is the pocket the
  table thinks it is.

## 5. What each outcome licenses

- **B1 and B2 held** — the misses are explained by the model following apo openness, and the
  reweighted kernel in `prereg432b.md` should weight examples by **site packing**, which is
  measurable at training time, rather than by Phase 300's voxel count, which covers only 12 of
  the 37 and is unavailable for most of the pool.
- **B1 or B2 refuted** — the openness story is wrong and the kernel's weighting must be chosen
  on something else; `prereg432b.md` will say what, and why, before it is built.

Nothing is adopted in this stage. It produces no candidate configuration.
