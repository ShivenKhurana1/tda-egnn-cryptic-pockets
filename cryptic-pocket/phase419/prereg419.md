# Phase 419 pre-registration — the learned cavity scorer

Written before any model is trained. `prereg416.md` §5 names this as the next step when X3 holds, which it did
in both Phase 416 and Phase 417: "a learned cavity scorer on geometric features, which Phase 410's machinery can
score."

## 0. Why this is worth running, and why I expect it to fail

Four phases have found the ranking of probability-grown pockets near-saturated: a 21-rule family (381, 409,
413), a learned scalar scorer (382), a structural set encoder (410), and a cross-signal grid (414) in which a
linear probe on one encoder ordered the stack's pockets **as well as the stack did** (+0.0000 to +0.0055 at
K=30). That last result is the reason to predict failure here: if ordering three blobs is nearly insensitive to
*which* competent signal does it, a better ranker cannot be the missing piece.

The reason to run it anyway is that geometric cavities carry features that **do not exist** for probability-grown
pockets, and which `cavity416.py` currently throws away. `spheres()` computes every alpha sphere's radius and
buriedness; `cavities()` discards both, and `to_pockets()` scores a cavity by `len(g)` — the raw sphere count —
before `sweep416.py` re-ranks by summed probability. So the generator's own geometry has never been used to rank
anything. fpocket ranks on exactly these quantities. This phase asks whether they carry orderable signal.

## 1. What runs

Cavities from `cavity416.py`, imported unchanged. Spheres are recomputed rather than read from Phase 416's cache
because that cache stores `(centres, buriedness)` and omits the radii (measured: ~1.4 min for all 1,040 chains).

Two cells, both at `bury=55, link=3.0, minsph=4`:

- **m=9** — 27 residues shown at depth 3, against the adopted configuration's **26.698684** on CV. Phase 417
  found the output budget was the union's only remaining blocker, so this cell makes a budget-matched
  comparison possible *by construction* rather than by truncation.
- **m=10** — 30 residues shown; Phase 416's best CV cell (`b55_l3_m10_s4`, geom 0.6961).

Five arms over the same cavity sets, so representation and objective stay separable:

| arm | score | probability? |
|---|---|---|
| **G0** | summed residue probability (`by_stack`, lifted from `sweep416.py`) | yes — the reproduction baseline |
| **G1** | the cavity's own `nsph`, the generator's published score | **no** |
| **G2** | learned, listwise, **geometric features only** | **no** |
| **G3** | learned, listwise, geometric + Phase 382's 27 probability scalars | yes |
| **G4** | learned, listwise, message passing over the cavity's **alpha spheres** + geometric globals | **no** |

G4 is `prereg416.md` §5's "Phase 410's machinery" applied where the geometry actually lives. Phase 410's
`PocketNet` passes messages over a pocket's *residues*; for a cavity the distinguishing information is in its
*spheres*, so G4 passes messages over sphere centres carrying radius and buriedness. Spheres per cavity are
capped at the 64 most buried (median 10, p90 31, max 478) to bound compute; the cap is a recorded constant.

**Geometric features** (no probability, no `y`): `nsph`, `log1p(nsph)`, sphere radius mean / max / min / std,
buriedness mean / max, the sphere centres' radius of gyration, a volume proxy (summed sphere volume), the cavity
centre's distance to the chain centroid over the chain's radius of gyration, heavy atoms within 8 Å of the
cavity centre, the cavity's rank by `nsph` within its chain, the chain's cavity count, and chain length.

Training: 5-fold `GroupKFold` on the CV 760 grouped by chain, seeds (0, 1), the listwise softmax loss lifted
from `model410.py`. The cryptic instruments are scored by the fold ensemble trained on CV only, never refit.

## 2. Gates

- **A** G0 reproduces Phase 416's stored `b55_l3_m10_s4` geometry figures from `out/phase416_cavity.json`.
- **B** the geometry-only arms are probability-free: recompute G1, G2 and G4's features and scores with every
  probability vector reversed and require them bit-identical, as Phase 416's GATE D did for the generator.
- **C** every cavity has exactly `m` residues.
- **D** the out-of-fold predictions cover every CV chain exactly once.
- **E** no feature is a function of `y`. Asserted by recomputing every feature with `y` permuted.
- **F** a matched random control (Phase 415's lesson: a pooled or re-ranked generator must be compared against a
  count- and size-matched random one, because pool reach rises with candidate count whatever built them).

## 3. Decision rule, stated more strictly than Phase 416's

Phase 417 showed that an **unpaired** +0.02 bar is weaker than the paired test it should have been: three cells
cleared every pre-registered condition at +0.0237 and exact McNemar put that at p = 0.0662. So adoption here
requires **all four** of:

1. CV success@3 at least +0.02 over the adopted 0.694737;
2. exact two-sided McNemar against G0 on the same cavity set, p < 0.05;
3. both Phase 327 guard limbs passing;
4. no cryptic instrument moving down.

Anything less is a null, reported as one.

## 4. Verdicts, each with a prediction

- **Y1 — `nsph` alone is a poor ranker.** Predict **HELD**: G1 more than 0.15 below G0 on CV. If it is not, the
  generator's published score was leaving a usable ordering on the table and Phase 416 under-reported it.
- **Y2 — learned geometry beats raw `nsph` but stays below probability.** Predict **HELD**: G2 well above G1 and
  still below G0.
- **Y3 — the primary question. G3 does not clear +0.02 over the adopted figure on CV.** Predict **HELD**, on
  Phase 414's near-signal-independence. This is the verdict the phase exists to settle.
- **Y4 — the sphere set network does not beat the scalar one.** Predict **HELD**: G4 ≤ G3, as Phase 410 found
  for residues.
- **Y5 — no arm improves clean-37 success@3 over the stack's 0.621622.** Predict **HELD**. Every geometric
  result so far gains on CV and loses on the cryptic instruments, and the apo premise explains why: a cryptic
  site is closed in the deposited apo structure, so there is less cavity there to find.

## 5. Limits stated before the result

The cavity family is fixed at `cavity416.py`'s definition: the alpha-sphere radius window [3.4, 6.2] Å is
fpocket's published one and is not swept here, nor is lining-atom contact tried in place of the *m* nearest
centroids. A null here closes the *scoring* of this cavity family, not the family itself. Nothing in this phase
changes a published figure; the adopted configuration stays `("grow", K=30, d=12.0, min_size=3)` unless §3 is
satisfied in full.

---

## Amendment, written before any model was trained

**A claim in §0 is wrong and is withdrawn.** I wrote that the generator's own geometry "has never been used to
rank anything". It has. Phase 416's sweep carries **three** rankers over every cavity set — `geom|stack`,
`geom|nsph` and `geom|oracle` — and the stored figures for `b55_l3_m10_s4` are:

| population | `nsph` | `stack` | `oracle` |
|---|---|---|---|
| cv 760 | 0.509211 | 0.696053 | 0.925000 |
| strict 114 | 0.482456 | 0.657895 | 0.938596 |
| clean 37 | 0.432432 | 0.567568 | 0.918919 |
| test-other 166 | 0.572289 | 0.771084 | 0.915663 |

Two consequences, both applied to the script before it ran:

1. **Y1 is no longer a prediction; it is a reproduction target.** The stored figures already answer it — `nsph`
   trails probability by 0.1868 on CV, more than the 0.15 I predicted — so GATE A now checks **both** G0 and G1
   against the stored `geom|stack` and `geom|nsph` across six statistics and four populations (48 cells), with
   an assertion that the comparison actually happened so a silent no-op cannot pass. What this phase adds for
   G1 is the m=9 cell, which Phase 416 did not sweep (its cells are m ∈ {10, 12, 15}).
2. **The ranking ceiling is recorded, with the caveat that makes it readable.** `geom|oracle` reaches 0.9250 on
   CV against probability's 0.6961, which looks like +0.2289 of ranking headroom. Phase 416's GATE F established
   that oracle@1 equals pool reach, and Phase 415 established that pool reach rises with candidate count
   whatever built the candidates — and these cells carry roughly 34 cavities per chain against the adopted
   configuration's 3. So the 0.9250 bounds what a perfect ranker could do on this family; it is **not**
   trustworthy headroom, and this phase does not treat it as such.

The rest of §0's argument is unaffected: the alpha-sphere **radii** are computed by `spheres()` and discarded by
`cavities()`, and no scorer has ever seen them. That, not the sphere count, is what G2–G4 test.

---

## Second amendment — G4's budget, cut on a measurement

§1 fixed G4 at 64 spheres per cavity and the shared 20 epochs × 2 seeds. That grid was **infeasible, and I
found out by running it rather than by estimating**: the sweep sat in G4 for 21 minutes with no output, and a
timing probe then put one chain-step at 2.60 s — **176 hours** for the two cells. The dense `[P, S, S, H]`
message tensor scales as S²H², which the pre-registration did not account for.

| cap | h | epochs × seeds | ms / chain-step | grid |
|---|---|---|---|---|
| 64 | 64 | 20 × 2 | 2603.8 | 175.9 h |
| 32 | 64 | 20 × 2 | 629.4 | 42.5 h |
| 24 | 48 | 12 × 1 | 77.0 | 1.56 h |
| **24** | **32** | **12 × 1** | **45.3** | **0.92 h** |
| 16 | 32 | 12 × 1 | 23.3 | 0.47 h |

**G4 now runs at cap 24, h 32, 12 epochs, one seed.** The cap sits above the median cavity (10 spheres) and
truncates the top decile (p90 31); the discarded spheres still reach the head through the geometric globals,
which carry `nsph` and the radius and buriedness statistics in full. G0–G3 are untouched — same cap-independent
features, same 20 epochs, same two seeds — so the arm the phase exists to test is unchanged.

This weakens G4 and therefore weakens **Y4**: a G4 that fails to beat G3 at this budget has not been shown to
fail at the pre-registered one. The verdict will be reported with that limit attached rather than as a clean
refutation. Recorded here, before G4 ran, in the same spirit as Phase 410 recording that it dropped K=240 after
its own timing probe.
