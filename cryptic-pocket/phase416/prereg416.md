# Phase 416 pre-registration — a pocket family that is not a threshold on residue probability

Written before the experiment's code exists and before any figure on the real populations is
computed. §7 records the feasibility probe that fixed the parameter ranges, including a number that
argues against the idea.

## 0. Why

Nine phases have closed the pocket stage on every axis that can be varied while a pocket candidate
remains *a connected component of the model's top-K residues*: grouping (380), ranking rules (381,
409, 413), a learned scalar scorer (382), a structural set encoder (410), the budget (408), output
truncation (411), the ranking signal (414) and the generator pool (415). Phase 413's conclusion was
that such an object "cannot distinguish a cryptic site from any other compact high-probability blob."

This phase builds a candidate family with an independent mechanism: **geometry**. Cavities are found
from atomic coordinates alone, with no reference to the model's probabilities, and the model is then
used only to rank them. The records carry `per` — every residue's heavy-atom coordinates — so this
needs no new data and no new dependency.

## 1. The generator

Literature-grounded and implemented with `scipy.spatial` only — alpha spheres as in fpocket, plus a
LIGSITE-style buriedness filter:

1. **Alpha spheres.** Delaunay tetrahedralization of the chain's heavy atoms; for each tetrahedron
   the circumsphere centre and radius; keep radius in **[3.4, 6.2] Å** (fpocket's defaults). A sphere
   touches four atoms and no atom lies inside it, so it marks empty space enclosed by protein.
2. **Buriedness.** Count heavy atoms within 8 Å of each sphere centre; keep spheres with at least
   `bury` neighbours. This discards surface sprawl, which the probe showed is what otherwise fuses
   every cavity into a few giant blobs.
3. **Clustering.** Single linkage on the surviving centres at distance `link`; a cluster of at least
   `minsph` spheres is a cavity.
4. **Residues.** The cavity's centre is the mean of its sphere centres; its residues are the `m`
   residues whose Phase 327 centroid is nearest that centre. This makes the object the same *kind* as
   Phase 327's — a set of residue indices with a centroid — so `judge()` and the guard apply
   unchanged, and pocket size is bounded by construction.

**Sweep**: `bury` in {55, 65}, `link` in {3.0, 4.0} Å, `m` in {10, 12, 15}, `minsph` in {4, 8}.
Cavities are ordered by **sphere count** (pure geometry) or by the **stack's** summed probability over
the cavity's residues (the cross-signal rule). 24 parameter cells x 2 rankers.

**Generators compared**, each ranked by the stack unless stated:
- `stack` — the shipped configuration, `("grow", 30, 12.0, 3)`. The reference.
- `geom` — the cavity generator alone.
- `stack+geom` — the union, deduplicated by residue containment > 0.5 as in Phase 415.
- `geom_rand` — **the control Phase 415 taught me to build.** Cavities replaced by pockets seeded at
  uniformly random residues, with the **same count and the same `m`** as the geometric cells they
  replace, five draws (seeds 4160–4164). If a matched-count random pocket set scores as well, the
  geometric generator carries no usable signal.

## 2. Instruments and adoption

Because this generator does not depend on the Phase 412a probe arms, it runs on the **full** CV 760,
strict 114, clean 37 and test-other 166, and the reference figures are the project's published ones:
CV success@3 **0.6947368421052632**, strict 114 **0.6929824561404**, clean 37 **0.6216216216216216**,
test-other **0.7771084337349398**. Reproducing those is GATE A.

A cell is **adoptable** only if, against `stack` on the same population:

- CV success@3 rises by **>= +0.02**, and
- **both** Phase 327 guard limbs pass — mean top-3 size <= 25 and pooled top-3 precision
  >= 0.8 x p20, threshold read from Phase 408's artifact, and
- top-3 residues shown <= **26.7**, the adopted cell's CV budget.

CV is the selection instrument; the other three are for confirmation afterwards.

**The primary endpoint is success@3, not reach.** Phase 415 established that pool reach rises when
more pockets are scattered over a protein whatever built them, so reach is reported only beside its
matched random control and is never read on its own.

## 3. Hard gates

- **GATE A (reference).** `stack` must reproduce the four published success@3 figures above and
  Phase 409's `grow_K30_d12_m3` reach, to 1e-12, read from `phase409/out/phase409_rules.json`.
- **GATE B (spheres are empty).** For a 200-chain sample, no heavy atom may lie strictly inside a
  kept alpha sphere, beyond a 1e-6 tolerance — the defining property of an alpha sphere.
- **GATE C (size by construction).** Every geometric pocket has exactly `min(m, n_residues)` residues.
- **GATE D (geometry is model-free).** The cavity sets must be **bit-identical** when recomputed with
  every probability vector replaced by its reverse, proving no probability entered the generator.
- **GATE E (control is matched).** For each geometric cell, `geom_rand` has the same mean pocket count
  to within 1% and the identical `m`.
- **GATE F (oracle sanity).** Every generator's oracle success@1 equals its pool reach.

## 4. Verdicts, predicted before running

- **X1 — geometry alone is worse than the model.** `geom` ranked by the stack loses to `stack` on CV
  success@3 by **0.03 to 0.12**. The probe says so already (§7) and the mechanism is clear: a
  geometric cavity detector has no notion of which cavity binds a ligand.
- **X2 — the union does not clear the bar.** No `stack+geom` cell gains >= +0.02 on CV with both guard
  limbs passing and shown <= 26.7. This is Phase 415's result expected to repeat with a different
  second generator.
- **X3 — but geometry beats noise at depth 3, unlike Phase 415's union.** `geom` exceeds `geom_rand`
  on CV success@3 by **>= +0.05**, outside the five-draw spread. *This is the question the phase
  exists to answer*: whether an independent geometric mechanism carries rankable signal that a
  matched-count random pocket set does not. In Phase 415 the random control matched the real
  generator; if it matches again, the geometric route is dead too.
- **X4 — the size limb passes, precision is the risk.** Size is `m` by construction, so the size limb
  passes at every `m`. Precision at depth 3 falls below 0.3037 on CV for `geom` alone.
- **X5 — complementarity in the chains, not just the counts.** On the clean 37, `geom`'s pool contains
  a candidate within 8 Å for **at least 3** of the 14 chains the stack's K=30 pool misses, and that
  recovery exceeds `geom_rand`'s on the same chains.

## 5. Decision rule

If a cell satisfies §2 in full it is the project's first adoptable change since Phase 327, and the
next step is confirmation on the other three instruments plus a parameter-stability check.

If none does but **X3 holds** — geometry beats matched noise at depth 3 — the family is alive and the
next step is a learned cavity scorer on geometric features, which Phase 410's machinery can score.

If X3 fails, the geometric route is closed on the same evidence that closed the probability route,
and the only remaining axis is the input: test-time conformer generation (Phase 383, never run).

## 6. Limits stated before the result

- One random control with five draws; it bounds the matched-count artifact, it does not characterise
  it.
- The alpha-sphere radii are fpocket's published defaults and are **not** swept; a different radius
  window is a different generator and is not tested here.
- Heavy atoms only — no hydrogens, no waters, no ligands — which is correct for apo input but means
  the cavities are those of the deposited apo conformation, the very conformation Phase 383 argues is
  the wrong one for a cryptic site.
- `m` nearest residues by centroid is one of several ways to turn a cavity into a residue set;
  lining-atom contact is another and is not tested.

## 7. The feasibility probe that fixed these ranges — declared, not hidden

Before writing this document I ran the pipeline on the **first 60 records** of the pickle (57
test-other, 3 strict — the easy end of the distribution) to find parameter ranges that produce
objects of the right size. Raw alpha-sphere clusters gave top-3 residue counts of 66 to 110, far over
the guard's 25, which is why steps 2 and 4 above exist. With `bury 55, link 3.0, m 12, minsph 4` the
probe gave 32.4 pockets per chain, size 12.0, reach 0.950 and **stack-ranked success@3 0.800**.

**On those same 60 chains the shipped configuration scores 0.8500.** So the probe's headline number
is *worse* than the reference, not better, and X1 above is predicted from it. The probe sample is
test-other-heavy and is not representative; none of its figures is a result and none is reported as
one.
