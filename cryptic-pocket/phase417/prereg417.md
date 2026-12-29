# Phase 417 pre-registration — does the geometric union survive at equal output budget?

Written before any code for this phase exists. Commit this file first.

## 0. Why

Phase 416 (`c593a29`) found the first candidate family that beats its own matched-random
control: geometric alpha-sphere cavities, built with no probability input at all (GATE D
proved it by recomputing under reversed probability vectors), beat count- and size-matched
random pockets by **+0.2516** on CV success@3, in all 24 parameter cells, every one outside
the five-draw random spread.

Its union with the shipped generator then did something no previous expansion did: it
**cleared the +0.02 bar with both guard limbs passing**.

| CV 760 union cell | s3 | gain | guard | shown3 |
|---|---|---|---|---|
| `b55_l3_m15_s4` | 0.7237 | +0.0289 | FAIL (size 15.2) | 45.67 |
| `b65_l3_m10_s4` | 0.7224 | **+0.0276** | **ok** | 35.09 |
| `b55_l4_m10_s4` | 0.7211 | +0.0263 | FAIL | 35.11 |
| `b55_l3_m10_s4` | 0.7197 | **+0.0250** | **ok** | 35.34 |

The only thing blocking adoption is the **output budget**: the shipped configuration shows
26.70 residues at depth 3 on CV and these show 35.1–35.3. A method that is allowed to show
a third more residues is not competing on equal terms, which is exactly why Phase 327's
guard exists and why the budget column is in the table at all.

Phase 411 (`6f5cffa`) built the machinery to fix this — per-pocket truncation to the *m*
most probable residues, with Phase 327's probability-weighted centre recomputed. Leaving
truncation out of `prereg416.md` §1 was a mistake I recorded in `RESULTS416.md`. This phase
repairs it.

## 1. What runs

For every one of Phase 416's **24 parameter cells** (no cherry-picking: bury {55,65} ×
link {3,4} × m {10,12,15} × minsph {4,8}), on all four populations (CV 760, strict 114,
clean 37, test-other 166):

Pipeline, in this order and no other:

    rank by the stack's summed probability  ->  dedup (containment 0.5)  ->  truncate  ->  judge

This is Phase 415's order exactly. Truncation happens **after** ranking and the list is
**not** re-ranked afterwards, which is Phase 411's `after` mode; the `before` variant
(truncate, then re-rank on the truncated scores) is not tested here, as in Phase 415.

Truncation levels `m_t` ∈ **{None, 15, 12, 10, 9, 8}**. Five of the six have a published
Phase 411 reference for the stack-alone arm at the shipped K=30, which GATE D uses.

Four arms:

- **`stack`** — the shipped generator, truncated at `m_t`. This arm depends only on `m_t`,
  not on the cell. It is here because **truncation is itself a lever**: Phase 411 found
  `after|K30|m15` scores 0.6961 on CV, *above* the shipped 0.6947, while showing 24.90
  residues. Any union gain measured against the untruncated 0.6947 would silently include
  whatever truncation contributes on its own. This arm separates the two.
- **`stack+geom`** — the thing under test.
- **`stack+rand`** — the matched-random union control, **five draws**, seeds 4160–4164 as
  in Phase 416, `k` random pockets per chain where `k` is that chain's geometric cavity
  count for the cell, each of size `m`. This is the Phase 415 lesson applied: a gain that a
  random union of the same shape also produces is candidate count, not geometry.
- **`geom`** alone, truncated — reported for completeness, not adoptable (Phase 416 showed
  it loses on the cryptic instruments).

## 2. The budget, stated exactly

A cell meets budget iff its `shown3` is **at or below that population's own reference
`shown3`**: CV 26.6986842105263, strict 114 26.6491228070175, clean 37 25.7567567567568,
test-other 166 26.5783132530120. This is stricter than Phase 416's flat 26.7 and is the
honest form of "equal output budget" — three of the four populations show fewer than 26.7.

## 3. Gates (all must pass or no figure is reported)

- **GATE A** — the untruncated stack reference reproduces the four published success@3
  figures and Phase 409's four pool-reach figures, to 1e-12. Same gate as Phase 416.
- **GATE B** — at `m_t = None`, every `stack+geom` cell reproduces Phase 416's
  `stack+geom|stack` figure **bit-identically**, all 96 cells (24 × 4). If the pipeline has
  drifted, this fails.
- **GATE C** — truncation is a per-pocket subset with pocket order preserved: for every
  pocket, the truncated index set is a subset of the original and `len <= m_t`; the list
  length is unchanged.
- **GATE D** — the `stack` arm at `m_t` ∈ {None, 15, 12, 10, 8} reproduces Phase 411's
  `after|K30|m*|<pop>` success@3, precision, size and shown, to 1e-12, on all four
  populations. 20 cells.
- **GATE E** — each random draw's per-chain pocket count equals the geometric cavity count
  for the same chain and cell, exactly.
- **GATE F** — `shown3` is non-increasing as `m_t` decreases, for every arm, cell and
  population.

## 4. Predictions, written before the run

- **Y1 — the gain does not survive.** At the tightest `m_t` that meets budget on CV, the
  best `stack+geom` cell's gain over the **shipped 0.6947** falls below +0.02. Predicted
  range **−0.010 to +0.015**. Reasoning: the union's top-3 pockets average 11.7–11.8
  residues, so meeting a 26.70 budget needs mean size ≤ 8.9, which forces `m_t` of 9 or 8;
  Phase 411 showed the stack alone *loses* below `m=15` (0.6868 at 12, 0.6816 at 10,
  0.6855 at 8). Truncation buys precision and costs coverage, and the union's whole claim
  is coverage.
- **Y2 — the guard and budget both pass somewhere.** At least one cell meets both at
  `m_t` ≤ 10 on CV. Truncation strictly raises precision and strictly lowers size, so
  neither limb can be what blocks this phase. If Y1 and Y2 both hold, the bar is the sole
  remaining blocker and the conclusion is clean.
- **Y3 — geometry's margin over a random union shrinks hard.** At equal budget the
  `stack+geom` minus `stack+rand` gap on CV is **+0.000 to +0.040**, far below Phase 416's
  +0.2516. That figure compared geometry *alone* to random *alone*; unioning both with the
  stack dilutes the comparison, since the stack's own three pockets dominate the top of the
  ranked list either way. **If this gap is at or below zero, nothing geometric survives
  truncation and the family is closed on its own best cell.**
- **Y4 — the clean 37 does not move.** At every `m_t` meeting budget, the best CV cell's
  clean-37 gain is **≤ 0.000**. Phase 416's untruncated union gained exactly 0.0000 there
  on `b55_l3_m10_s4` and −0.0270 on `b65_l3_m10_s4`; truncation removes residues and cannot
  add coverage.

## 5. Decision rule

A cell is **adoptable** iff, on CV 760, all four hold:

1. gain over the shipped 0.6947368421052632 is **≥ +0.02**;
2. both guard limbs pass (size3 ≤ 25.0, prec3 ≥ 0.3036842105263158 from Phase 408);
3. `shown3` ≤ 26.6986842105263 (§2);
4. **the gain exceeds the matched-random union's gain at the same cell and `m_t` by at
   least +0.02.** Condition 4 is new to this phase and comes from Phase 415's refuted
   claim: a pooled generator must beat its own count-matched control, not just the
   baseline.

If no cell is adoptable, the geometric union is **closed at equal budget** and the only
remaining route is the one that changes the input — Phase 383's test-time conformers.

## 6. Limits

- The alpha-sphere radius window stays at fpocket's published [3.4, 6.2] Å and the
  buriedness radius at 8.0 Å, as in Phase 416 §6. Neither is swept here.
- Truncation keeps the *m* most probable residues, so it is the one place in this phase
  where the model's probabilities touch the geometric pockets. The generator stays
  model-free; the *presentation* does not. This is Phase 411's definition and is kept
  deliberately so the gates against it hold.
- Only the stack ranks. Phase 414 showed the ranking signal barely matters at the shipped
  budget (`stack→F_s1` differed by exactly 0.0000), so a ranker sweep would add cells
  without adding information.
- One seed. The stack's probabilities are the published 8-seed mean; nothing is retrained,
  so Phase 397's reseed variance of up to 0.0263 does not apply to the stack arm. It does
  bound how much a single-cell CV difference of ~0.02 should be trusted, which is why
  condition 4 exists.

## 7. Correction, before any code ran

The four budget constants in §2 were first typed from Phase 416's two-decimal printout. Two
were wrong: CV was written 26.6973684210526 (actual **26.6986842105263**) and test-other
26.5843373493976 (actual **26.5783132530120**); strict 114 and clean 37 were right. Corrected
here from the full-precision values stored in `phase416/out/phase416_cavity.json`, which agree
to 1e-13 with Phase 411's `after|K30|mnone|<pop>` `shown`. The script computes these from the
reference rather than trusting the literals, and GATE A asserts the agreement, so a third
transcription error cannot reach a result. Nothing had been computed when this was fixed.
