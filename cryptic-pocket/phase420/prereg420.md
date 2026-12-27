# Phase 420 pre-registration — the alpha-sphere radius window

Written before any sweep runs. `cavity416.py` fixes the window at fpocket's published `R_MIN, R_MAX = 3.4, 6.2`
with the comment "not swept", and Phases 416, 417 and 419 all inherited it unchanged. `RESULTS419.md` §"what
this does not close" named it as the first of three things left open. This phase sweeps it.

## 0. Why the window is worth a phase, and the specific sub-question

Everything downstream of the window has now been measured and closed: the grouping (380), the ranking rule
(381, 409, 413), the ranking signal (414), a learned scalar scorer (382, 419), a structural set encoder over
residues (410) and over spheres (419), the budget (408), truncation (411, 417), and the generator pool (415).
The window is the one knob that changes **what a cavity is** rather than how it is scored or ordered.

The sub-question worth naming in advance: **every cell of Phase 416 (24 of 24) and every arm-cell of Phase 419
(10 of 10) failed the guard's precision limb.** A narrower or higher window produces fewer and more tightly
packed cavities, so it is the one change that could plausibly raise `prec3`. Whether it can do that without
losing success@3 is the question; `prereg419.md`'s rule requires both.

## 1. The unfiltered circumradius distribution, measured first

Over 40 chains, 612,064 finite circumradii:

| p1 | p10 | p25 | p50 | p75 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| 1.40 | 1.65 | 2.01 | 2.42 | 3.01 | 5.01 | 8.39 | 37.91 |

fpocket's `[3.4, 6.2]` keeps **11.9%**, about 1,815 spheres a chain, which matches the 1,845 Phase 416
reported. The heavy upper tail is the outer-surface tetrahedra, so an unbounded `R_MAX` is not a candidate.
The grid is set from this distribution, not from round numbers:

- `R_MIN ∈ {2.8, 3.0, 3.2, 3.4, 3.8, 4.2}` — below 2.8 the bulk-packing spheres flood in (p50 is 2.42)
- `R_MAX ∈ {5.0, 5.6, 6.2, 7.0, 8.0, 10.0}`

**36 windows**, with `[3.4, 6.2]` among them as the anchor. All other cavity parameters are held at the Phase
419 primary cell: `bury=55, link=3.0, minsph=4`, and `m=9`, the cell whose 27 residues shown is matched by
construction to the adopted configuration's 26.698684. `m=10` is run at the anchor window only, to tie the
sweep to Phase 416's stored figures.

Ranking is **G0, summed residue probability**, and only G0: Phase 419 established that every learned
alternative is worse, three of the four catastrophically, and that G3 is significantly worse than G0 itself
(p = 0.0086, 0.0414). Re-sweeping rankers here would re-ask a settled question.

## 2. How the sweep is made cheap, and the gate that makes it sound

Buriedness is computed on a sphere's **centre** — atoms within 8.0 Å — and is therefore independent of the
radius window. So the spheres are computed **once** with a wide window `[2.6, 12.0]` and every swept window is
a subset of that cache, which makes 36 windows cost about what one costs.

- **GATE W** is the load-bearing check: filtering the wide cache to `[3.4, 6.2]` must reproduce
  `cavity416.spheres()`'s centres, radii and buriedness **bit-identically**, on a sample of chains. If
  subsetting were not equivalent to recomputing, every figure in this phase would be wrong.

## 3. Gates

- **W** the wide cache, filtered to the published window, equals `cavity416.spheres()` exactly.
- **A** cavities from the anchor window reproduce Phase 416's stored `cv|b55_l3_m10_s4|geom|stack` and the
  other three populations, across six statistics, with an assertion that the comparisons happened.
- **A2** the adopted configuration reproduces the four published success@3 figures.
- **B** no probability enters the generator: recompute a sample with every probability vector reversed and
  require bit-identical cavity sets, as Phase 416's GATE D did.
- **C** every cavity has exactly `m` residues.
- **F** a count- and size-matched random control for every window, because pool reach rises with candidate
  count whatever built the candidates (Phase 415), and the window changes candidate count directly.

## 4. Decision rule — the same four-part rule as Phase 419 §3

Adoption requires **all four** of: CV success@3 at least +0.02 over 0.694737; exact two-sided McNemar against
the adopted configuration with p < 0.05 in the winning direction; both Phase 327 guard limbs; and no cryptic
instrument below its published figure. A window that clears the margin alone is a null, as Phase 417's three
cells were.

Every window is additionally tested paired against the **anchor window**, to separate "this window is better
than fpocket's" from "this window is better than the shipped pipeline".

## 5. Verdicts, each with a prediction

- **Z1 — fpocket's window is near-optimal on this task.** Predict **HELD**: the best swept window beats the
  anchor by less than +0.02 on CV. Its authors tuned it on ligand-bound structures, and nothing about cryptic
  apo chains obviously shifts the optimum.
- **Z2 — widening raises candidate count and pool reach without raising success@3.** Predict **HELD**, and
  the matched control is what will show it; this is Phase 415's lesson applied to a parameter that changes
  count directly.
- **Z3 — the precision limb cannot be bought.** Predict a higher `R_MIN` does raise `prec3` while lowering
  success@3, so that **no window passes both guard limbs together**. This is the phase's own sub-question and
  the prediction most worth being wrong about.
- **Z4 — no window lifts geometry's clean-37 figure above the stack's 0.621622.** Predict **HELD**. Geometry
  sits at 0.567568 there, and the apo premise says a cryptic site has less cavity to find.
- **Z5 — nothing is adoptable.** Predict **HELD**.

## 6. Limits stated before the result

This sweeps the window only. The buriedness threshold, the linkage distance and `minsph` were swept in Phase
416 and are held here at that phase's best cell, so an interaction between the window and those parameters
would not be seen. The residue assignment stays "the *m* nearest centroids", which `RESULTS419.md` also left
open. Nothing here changes a published figure: the adopted configuration remains
`("grow", K=30, d=12.0, min_size=3)` unless §4 is satisfied in full.
