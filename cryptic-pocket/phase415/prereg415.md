# Phase 415 pre-registration — does the two-generator union survive the guard at K = 30?

Written before any code for this phase exists and before any number is computed.

## 0. The question, stated exactly

Phase 414 found the first positive coverage number at the shipped budget. Pooling the pockets built
from the stack's top-30 residues with those built from arm T's top-30, **CV reach rises 0.7149 ->
0.7735** (+0.0586) and the clean 37 goes **23 -> 26 of 37**. It computed reach only, by design.

Four phases have died on the same thing: Phase 337's P2Rank union, Phase 408's budget ladder,
Phase 409's high-K ranking and Phase 411's truncation sweep each produced reach and each failed the
Phase 327 guard's **precision** limb. So the only question that matters is whether this union is the
fifth or the first exception.

## 1. What is computed

Nothing is trained and no model runs. The Phase 327 `pockets()` and `judge()` are used unmodified.

**Generators.** Each builds a pocket set from one or two probability signals at the adopted geometry
`("grow", K, 12.0, min_size 3)`:

- `stack` — the shipped signal alone, the reference.
- `stack+T_s0`, `stack+T_s1` — the union under test.
- `stack+F_s0`, `stack+F_s1` — **specificity control.** If the gain is generic to adding any second
  probability source rather than specific to the tuned encoder, these gain as much.
- `stack+rand` — **null control.** The second generator's residue ranking is a uniform random
  permutation of the chain's residues, seed 415, so it carries no signal at all. If this lifts
  success@3, the union's gain is an artifact of candidate count.

**Deduplication.** A raw concatenation double-counts cavities both generators find, spending a
top-three slot twice. Pockets are ranked first, then kept greedily: a pocket is dropped if its
containment `|A and B| / min(|A|, |B|)` with any already-kept pocket exceeds the threshold.
Thresholds: `raw` (no dedup), `0.8`, `0.5`.

**Ranker.** The stack's probability summed over each pocket's residues — the shipped rule. Phase 414
showed ranking is nearly signal-independent at K = 30, so no other ranker is swept. `oracle_dcc` is
scored as the per-generator ceiling and is not adoptable.

**Output-budget truncation.** Phase 411 established that a cell showing more residues than the
adopted one is not comparable to it. After ranking, each pocket is truncated to its `m`
highest-probability residues, `m` in {none, 15, 12, 10}, as Phase 411's `after` arm does.

**Grid.** 6 generators x 3 dedup x 4 truncation x K in {30, 40} x {CV 733, strict 114, clean 37},
depths {1, 3, 6, 12}, DCC cut 8 Å.

## 2. Adoption

A cell is **adoptable** only if, against `stack` alone at the same K, same dedup and same truncation:

- CV success@3 rises by **>= +0.02**, and
- **both** guard limbs pass — mean top-3 pocket size <= 25 **and** pooled top-3 site precision
  >= 0.8 x p20, the threshold read out of Phase 408's artifact rather than retyped, and
- top-3 residues shown does not exceed the adopted cell's CV budget of **26.7**.

CV is the selection instrument; the clean 37 and the test-other 166 are for confirmation afterwards.
The records' `r["p"]` comes from a stack trained before the Phase 386 exclusion and the arms from
after it, so the two signals do not share a training pool; every chain's probability from each signal
is still out of fold for that chain, so no cell leaks a label.

## 3. Hard gates — if any fails, no figure is reported

- **GATE A (reference path).** `stack` alone with `raw` dedup and no truncation must reproduce
  Phase 409's `grow_K30_d12_m3|sum` and `grow_K40`-free equivalents where published, and Phase 414's
  `cv|K30|stack->stack` success@3 0.6971350613915416 and reach 0.7149, to 1e-12, read from those
  artifacts rather than retyped.
- **GATE B (union reach).** The `raw` union's reach must reproduce Phase 414's union diagnostic
  exactly: CV K30 stack+T_s0 0.7667, stack+T_s1 0.7735, clean K30 both 0.7027, to 1e-12.
- **GATE C (dedup cannot add).** Dedup only removes pockets, so at every threshold the reach must be
  **<=** the raw reach, and the pocket count strictly <= raw.
- **GATE D (truncation cannot change ranking).** Truncating after ranking cannot change which pocket
  is first, so success@1 at `m = none` and any `m` must differ only through the recomputed centroid;
  the **pocket order** must be identical, asserted directly.
- **GATE E (oracle sanity).** Every generator's `oracle_dcc` success@1 equals its pool reach.
- **GATE F (join).** 733 CV, 114 strict, 37 clean; every probability in [0, 1].

## 4. Verdicts, predicted before running

- **V1 — the union converts part of its reach.** At K = 30, `stack+T` with dedup 0.8 and no
  truncation lifts CV success@3 over `stack` alone by **+0.010 to +0.040**. Less than the +0.0586 of
  reach, because the top three must now choose from ~6.5 candidates rather than ~3.
- **V2 — the precision limb fails.** Pooled top-3 precision falls below 0.3037 on CV. *This is the
  prediction I expect to be right and would most like to be wrong*; it is what killed Phases 337,
  408, 409 and 411.
- **V3 — the size limb passes.** Dedup does not merge pockets, so mean top-3 size stays between 9 and
  14, far under 25.
- **V4 — the gain is partly generic.** `stack+F` gains too, but less than `stack+T`; `stack+rand`
  gains **less than +0.005** at depth 3. If `stack+rand` gains as much as `stack+T`, the union result
  is an artifact of candidate count and nothing in Phase 414 survives.
- **V5 — equal output budget kills it.** No cell clears +0.02 on CV while also showing <= 26.7
  residues, i.e. the gain is bought with output size rather than with better candidates.

## 5. Decision rule

If any cell satisfies section 2 in full, it is the project's first adoptable change since Phase 327
and the next step is confirmation on the clean 37 and the test-other 166, then a seed-variance check.

If none does, the pocket stage is closed on every axis this project can vary without changing what a
pocket candidate *is*, and the remaining routes are test-time conformer generation (Phase 383, never
run) and a pocket family that is not a threshold on residue probability at all.

## 6. Limits stated before the result

- Two seeds per arm; a CV difference below 0.005 is not resolvable (Phase 413's floor).
- n = 37 on the clean instrument; one chain is 0.027.
- The random control uses one seed, 415. It bounds the candidate-count artifact roughly, not tightly.
- Merging overlapping pockets into one, rather than dropping the lower-ranked, is a third option this
  phase does not test; it would grow pockets and is expected to breach the size limb.
