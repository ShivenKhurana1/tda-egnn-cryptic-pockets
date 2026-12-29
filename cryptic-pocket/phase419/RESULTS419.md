# Phase 419 results — the learned cavity scorer is a null, and learning makes the ranking worse

Pre-registered in `prereg419.md` (`991753d`), amended twice before the arms it affected ran (`6e77631`,
`aa6a4dc`); scripts committed before any figure existed (`43fe1ad`, `a8351a4`). Artifacts:
`out/phase419_cavity_scorer.json`, `out/phase419_paired_g3.json`. Total compute 114.4 min plus a 6 min
paired run.

## Gates

```
GATE C  PASSED -- every cavity has exactly m residues
GATE C2 PASSED -- build() reproduces cavity416.cavities() on 240 chain-cells
GATE A  PASSED -- G0 and G1 against Phase 416's stored geom|stack and geom|nsph, 48 cells
GATE B  PASSED -- geometric features and nsph bit-identical under reversed probabilities, 150 chains
GATE E  PASSED -- geometric and probability features unchanged under permuted y, 150 chains
GATE A2 PASSED -- the adopted configuration against the four published figures
GATE F  PASSED -- random control matched on count and size
GATE P  PASSED -- G3 CV success@3 0.6736842105263 against the sweep's 0.6736842105263
GATES ALL PASSED
```

GATE A is the load-bearing one: G0 and G1 reproduce Phase 416's stored `geom|stack` and `geom|nsph` across six
statistics and four populations, with an assertion that all 48 comparisons happened so a silent no-op cannot
pass. GATE P is independent: two separately launched processes agree on G3's CV figure to thirteen decimals.

## The result — success@3, adopted reference 0.694737 / 0.692982 / 0.621622 / 0.777108

| cell | arm | CV 760 | strict 114 | clean 37 | test-other 166 |
|---|---|---|---|---|---|
| **m=9** | G0 probability sum | **0.701316** | 0.640351 | 0.567568 | 0.777108 |
| | G1 `nsph` | 0.522368 | 0.482456 | 0.432432 | 0.578313 |
| | G2 learned, geometry only | 0.567105 | 0.561404 | 0.540541 | 0.626506 |
| | G3 learned, geometry + probability | 0.673684 | 0.675439 | 0.621622 | 0.740964 |
| | G4 learned, sphere set network | 0.557895 | 0.543860 | 0.567568 | 0.644578 |
| **m=10** | G0 | 0.696053 | 0.657895 | 0.567568 | 0.771084 |
| | G1 | 0.509211 | 0.482456 | 0.432432 | 0.572289 |
| | G2 | 0.559211 | 0.596491 | 0.540541 | 0.620482 |
| | G3 | 0.672368 | 0.640351 | 0.567568 | 0.734940 |
| | G4 | 0.551316 | 0.578947 | 0.594595 | 0.626506 |

Matched random control, five draws: 0.3961 / 0.4316 / 0.4263 / 0.4329 / 0.4066, mean **0.4187**.

```
DECISION (prereg419.md section 3): nothing adoptable -- NULL
```

**No arm satisfies even one of the four conditions on CV.** Not the +0.02 margin, not the paired test, not the
cryptic condition. And every arm — G0 included — fails the guard's precision limb (best `prec3` 0.2978 against
the threshold 0.303684), exactly as all 24 of Phase 416's cells did.

## Paired, exact two-sided McNemar against the adopted configuration (§3 condition 2, pre-registered)

| cell | arm | gained / lost | p |
|---|---|---|---|
| m=9 | **G0** | **+67 / −62** | **0.7249** |
| | G1 | +66 / −197 | 0.0000 |
| | G2 | +65 / −162 | 0.0000 |
| | G3 | +66 / −82 | 0.2174 |
| | G4 | +70 / −174 | 0.0000 |
| m=10 | **G0** | **+63 / −62** | **1.0000** |
| | G1 | +60 / −201 | 0.0000 |
| | G2 | +61 / −164 | 0.0000 |
| | G3 | +61 / −78 | 0.1745 |
| | G4 | +67 / −176 | 0.0000 |

**The one positive result, and it is not a learned one.** Phase 416 reported geometry-plus-probability as a
"dead heat" with the shipped pipeline on CV (0.6961 against 0.6947) and I called that a point-estimate tie.
Paired, it is a **genuine statistical tie**: +67/−62 at p = 0.7249 and +63/−62 at p = 1.0000. A purely
geometric enumerator — alpha spheres from a Delaunay tetrahedralization, buriedness-filtered, with the model
used only to order the result — is indistinguishable from the four-encoder stack on the selection instrument.
That is a fact about the generator, not about any scorer trained here.

## The post-hoc test: learning makes it significantly worse

G3 against G0 on the **same cavities** (labelled POST-HOC in the artifact's own `declared` field, because it
tests a pattern read off the point estimates after seeing them):

| cell | G0 | G3 | gained / lost | p |
|---|---|---|---|---|
| m=9 | 0.701316 | 0.673684 | +19 / −40 | **0.0086** |
| m=10 | 0.696053 | 0.672368 | +26 / −44 | **0.0414** |

A listwise scorer with the geometry **and** all 27 of Phase 382's probability scalars is significantly beaten,
on both cells independently, by the single scalar "sum the residue probabilities". This is the sharpest form
yet of what Phases 381, 409, 410, 413 and 414 each found separately: the sum rule is not a baseline that
learning improves on here, it is one that learning degrades.

## Verdicts

- **Y1 — converted to a reproduction target by the first amendment, and it reproduces.** `nsph` trails
  probability by 0.1789 (m=9) and 0.1868 (m=10), more than the 0.15 I predicted, and GATE A confirms G1 equals
  Phase 416's stored `geom|nsph` exactly on the cell Phase 416 swept.
- **Y2 HELD.** Learning on geometry beats the raw sphere count — 0.5224 → 0.5671 (m=9), 0.5092 → 0.5592
  (m=10) — and stays far below probability. Geometry carries orderable signal; it is weak signal.
- **Y3 HELD, and more strongly than predicted.** I predicted G3 would fail to clear +0.02. It does not merely
  fail: it lands **below** both G0 on the same cavities and the adopted figure, on every population except
  strict 114, and the paired test against the adopted configuration is p = 0.2174 / 0.1745 in the losing
  direction. This is the verdict the phase existed to settle.
- **Y4 HELD, with the limit the second amendment attached.** G4 is below G3 everywhere and below even G2 on
  CV (0.5579 against 0.5671). But G4 ran at cap 24 / h 32 / 12 epochs / one seed, not the pre-registered
  cap 64 / h 64 / 20 epochs / two seeds, because that grid measured **176 hours**. So the sphere set network
  has been shown to fail at a reduced budget, not at the pre-registered one, and this verdict is weaker than
  the others by exactly that much.
- **Y5 HELD.** The best clean-37 figure across all ten arm-cells is **0.6216216216216216** — G3 at m=9 —
  which *equals* the published stack figure and does not exceed it. That equality is 23 of 37 chains on both
  sides and is a coincidence of counts, not agreement: the paired test is +3/−3, p = 1.0000.

## Three things this phase had to correct about itself

1. **A withdrawn claim.** §0 said the generator's own geometry "has never been used to rank anything". Phase
   416 swept `geom|nsph`, `geom|stack` and `geom|oracle`. Withdrawn in the first amendment before training,
   and Y1 converted from a prediction into a 48-cell reproduction gate.
2. **An untrustworthy headroom figure.** `geom|oracle` reaches 0.9250 on CV against probability's 0.6961,
   which looks like +0.2289 of ranking headroom. Phase 416's GATE F established that oracle@1 equals pool
   reach, and Phase 415 established that pool reach rises with candidate count whatever built the candidates —
   these cells carry 36.7 cavities a chain against the adopted 3, and the matched random control reaches a
   great deal too. Recorded as a bound, never treated as headroom.
3. **A budget cut found by running, not by estimating.** G4's pre-registered grid was infeasible at 176 hours.
   I discovered it by the sweep sitting 21 minutes in that arm with no output. The timing table is in the
   second amendment and in `scorer419.py` itself. A later estimate from the run's own progress put the real
   per-step cost at ~89 ms against the probe's 45.3 ms, because cost scales as `P × S²` and the cavity count
   is right-skewed, so the cost at the mean `P` understates the mean cost.

## What this closes, and what it does not

`prereg416.md` §5 named this as the step to take while X3 held. It has now been taken, and the **scoring** of
this cavity family is closed: `nsph`, a learned scalar net on geometry, a learned scalar net on geometry plus
every probability feature, and a geometric set network all lose to summing probabilities, and three of the four
lose catastrophically. Together with Phases 381, 382, 409, 410, 413, 414, 415, 416 and 417, every axis of the
pocket stage that can be varied while a candidate is scored by a learned or hand-made function of its own
features has now been measured, and none of them moves the cryptic figure.

What is **not** closed is the cavity family itself: the alpha-sphere radius window [3.4, 6.2] Å is fpocket's
published one and was not swept, lining-atom contact was not tried in place of the *m* nearest centroids, and
G4's architecture was not tested at its pre-registered capacity. And the one genuinely interesting number here
points at the generator rather than any scorer — a geometric enumerator ties the shipped pipeline on the
selection instrument while losing 0.05 on the clean 37, which is the same apo-premise pattern Phase 383a
measured directly: a cryptic site is closed in the deposited structure, so there is less cavity there to find.

The adopted configuration is unchanged: `("grow", K=30, d=12.0, min_size=3)`, depth 3, ranked by summed
residue probability, untruncated.

> **[Corrected by Phase 423]** This phase describes its generator as "fpocket-style alpha spheres".
> Phase 423 ran real fpocket 4.2.4 on all 1040 chains and measured the mean rank-1 Jaccard between it
> and `cavity416.py` at **0.1934 on CV** (median 0.0417; 48.7% of chains share no rank-1 residue),
> 0.2801 on strict 114 and 0.3349 on the clean 37. `cavity416.py` is therefore **not** a faithful
> reimplementation of fpocket. What this phase measured stands — a Delaunay alpha-sphere cavity family
> with a LIGSITE buriedness filter — but nothing here may be read as "fpocket was tried and failed".
> Separately, that family ranked by raw sphere count scores 0.5092 on CV against real fpocket's 0.3566.
