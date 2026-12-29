# Phase 420 results — fpocket's window is the optimum, and its upper bound does nothing

Pre-registered in `prereg420.md` (`f562d32`); the sweep script committed before any window was measured
(`f1cdb70`). Artifact: `out/phase420_window.json`. 36 windows, 10.4 min.

## Gates

```
GATE W  PASSED -- wide cache filtered to [3.4, 6.2] equals cavity416.spheres() on 120 chains
GATE A2 PASSED -- the adopted configuration against the four published figures
GATE A  PASSED -- the anchor window against Phase 416's stored geom|stack, 24 cells
GATE B  PASSED -- cavity sets bit-identical under reversed probabilities, 150 chains
GATE C  PASSED -- every cavity has exactly m residues (checked per window)
GATES ALL PASSED
```

GATE W is what makes the whole design legitimate. Buriedness is computed on a sphere's **centre**, so it does
not depend on the radius filter; spheres were therefore computed once at `[2.6, 12.0]` (5,609 per chain, 89 s
for all 1,040) and every swept window is a subset of that cache. GATE W checks centres, radii **and**
buriedness bit-identically against `cavity416.spheres()`. Had it failed, every figure here would be wrong and
nothing downstream would have shown it. The anchor's CV figure, 0.701316, also equals Phase 419's G0 at m=9
exactly.

## `R_MAX` is inert — the clearest result in the phase

Across the six `R_MAX` values {5.0, 5.6, 6.2, 7.0, 8.0, 10.0}, at **every** `R_MIN`:

```
2 distinct CV success@3 values over all six;  1 distinct from 5.6 upward
```

So above 5.6 Å the upper bound changes **nothing at all**, and even 5.0 against 6.2 moves 7 chains of 760.
fpocket's `R_MAX = 6.2` does no work on this task. The reason is mechanical and worth stating: a large
circumradius means a large empty void, a large void means few atoms within 8 Å, and the LIGSITE-style
buriedness filter (`nb ≥ 55`) removes those spheres before they can cluster. The upper bound and the
buriedness filter are redundant with each other, and the buriedness filter is the one doing the work.

## `R_MIN` is a clean unimodal peak at exactly fpocket's published value

| `R_MIN` | CV success@3 | matched random | gap | `prec3` | cavities/chain | strict 114 | clean 37 |
|---|---|---|---|---|---|---|---|
| 2.8 | 0.589474 | 0.489035 | 0.100439 | 0.266179 | 68.4 | 0.605263 | 0.486486 |
| 3.0 | 0.630263 | 0.482456 | 0.147807 | 0.285526 | 61.1 | 0.657895 | 0.567568 |
| 3.2 | 0.672368 | 0.450877 | 0.221491 | 0.288499 | 47.1 | **0.675439** | **0.594595** |
| **3.4** | **0.701316** | 0.421053 | 0.280263 | **0.297807** | 36.7 | 0.640351 | 0.567568 |
| 3.8 | 0.675000 | 0.341667 | 0.333333 | 0.292261 | 20.3 | 0.543860 | 0.540541 |
| 4.2 | 0.557895 | 0.199561 | 0.358333 | 0.242774 | 9.1 | 0.350877 | 0.351351 |

```
best success@3  r3.4-5.0  cv 0.702632  (anchor 0.701316, delta +0.001316)
   vs anchor   +4/-3   n=7    p=1.0000
   vs adopted  +67/-61 n=128  p=0.6587
best prec3      r3.4-5.0  prec3 0.298879  (threshold 0.303684, still fails)
windows passing BOTH guard limbs: 0 of 36

DECISION (prereg420.md section 4): nothing adoptable -- NULL
```

## Verdicts

- **Z1 HELD, emphatically.** The best of 36 windows beats fpocket's by **+0.001316** on CV — four chains
  gained, three lost, p = 1.0000 — and that best window differs from the published one only in an `R_MAX`
  that the section above shows is inert. `R_MIN = 3.4` is the peak of a clean unimodal curve, and the
  published value sits exactly on it. Its authors tuned it on ligand-bound structures and it transfers to
  cryptic apo chains without adjustment.
- **Z2 HELD, and the gap column is the demonstration.** Lowering `R_MIN` from 3.4 to 2.8 nearly doubles the
  cavity count (36.7 → 68.4) and lifts the matched random control from 0.4211 to 0.4890 while success@3
  *falls* 0.7013 → 0.5895. The gap over matched noise rises monotonically with `R_MIN` all the way to 4.2,
  where success@3 has collapsed to 0.5579. Candidate count inflates what noise achieves, exactly as Phase 415
  established, and reading any of these windows by pool reach alone would invert the ranking.
- **Z3 — the verdict held and my stated mechanism was wrong.** `0 of 36` windows pass both guard limbs, as
  predicted. But I predicted *how*: that a higher `R_MIN` would buy `prec3` at the cost of success@3. It does
  not. `prec3` peaks at `R_MIN = 3.4` — the same place success@3 peaks — and **falls** at 3.8 (0.292261) and
  4.2 (0.242774). Precision and success@3 are not in tension across this parameter; they are optimised
  together, and the limb fails anyway, short by 0.004805. The precision limb cannot be bought with the window,
  but not for the reason I gave.
- **Z4 HELD.** The best clean-37 figure over all 36 windows is **0.594595** (`R_MIN = 3.2`), below the stack's
  0.621622. No window lifts geometry above it.
- **Z5 HELD.** Nothing adoptable: no window satisfies even one of the four conditions.

## The one window that is better on the cryptic instruments, and why it is not a result

`R_MIN = 3.2` gives the best strict 114 (0.675439) and clean 37 (0.594595) of any window. Paired, it is
**significantly worse than fpocket's window on CV** (+24/−46, p = 0.0115) and better than the adopted
configuration nowhere:

| population | vs adopted | vs anchor |
|---|---|---|
| cv 760 | +53/−70, p = 0.1488 | +24/−46, **p = 0.0115** |
| strict 114 | +6/−8, p = 0.7905 | +6/−2, p = 0.2891 |
| clean 37 | +1/−2, p = 1.0000 | +1/−0, p = 1.0000 |
| test-other 166 | +11/−17, p = 0.3449 | +4/−10, p = 0.1796 |

Its cryptic "advantage" is one chain on the clean 37 and four net on strict 114, neither significant, bought
with a significant loss on the selection instrument. This is the same shape as the G3 pattern Phase 419
retracted, and it is recorded here as a null rather than reported as a trade-off.

## What this closes

The window was the first of the three things `RESULTS419.md` left open, and it is now closed in the strongest
available sense: the published value is the optimum of a unimodal curve, the upper half of the window is
redundant with the buriedness filter, and no setting of either bound is adoptable. Two things remain open from
that list — lining-atom contact in place of the *m* nearest centroids, and G4's architecture at its
pre-registered capacity — and §6 notes that this phase held `bury`, `link` and `minsph` at Phase 416's best
cell, so a window × buriedness interaction would not have been seen.

The adopted configuration is unchanged: `("grow", K=30, d=12.0, min_size=3)`, depth 3, ranked by summed
residue probability, untruncated.

> **[Corrected by Phase 423]** This phase describes its generator as "fpocket-style alpha spheres".
> Phase 423 ran real fpocket 4.2.4 on all 1040 chains and measured the mean rank-1 Jaccard between it
> and `cavity416.py` at **0.1934 on CV** (median 0.0417; 48.7% of chains share no rank-1 residue),
> 0.2801 on strict 114 and 0.3349 on the clean 37. `cavity416.py` is therefore **not** a faithful
> reimplementation of fpocket. What this phase measured stands — a Delaunay alpha-sphere cavity family
> with a LIGSITE buriedness filter — but nothing here may be read as "fpocket was tried and failed".
> Separately, that family ranked by raw sphere count scores 0.5092 on CV against real fpocket's 0.3566.
