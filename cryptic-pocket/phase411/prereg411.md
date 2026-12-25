# Phase 411 pre-registration — the one limb that vetoes every coverage route

Written before any computation. No GPU, no training, no new model.

## 0. Why this, and not something else

Phase 410 closed the pocket representation. What it did not close is the reason every
coverage-expansion route in this project has been rejected. Three independent routes have now died on
the **same half of the Phase 327 guard**:

- **Phase 337 stage 1b** (the P2Rank union pool): all seven label-free rules fail, and the write-up
  names the cause — "the added P2Rank pockets are larger and dilute the top-3 residue list".
- **Phase 408** (the candidate budget): the precision limb fails from **K = 40** while the size limb
  passes to K = 320. At K = 40 the mean top-3 pocket is 11.6 residues, less than half the size cap.
- **Phase 409** (high-K ranking): every K >= 40 cell fails the same limb, so nothing was adoptable.

The guard is `mean top-3 pocket size <= 25` **and** `pooled top-3 site precision >= 0.8 * p20`.
The size limb caps how big a pocket may be. The precision limb, in practice, caps how many residues
are **shown in total**, because precision is site residues found divided by residues shown. Expanding
the candidate pool always shows more residues, so the limb always fires.

There is a free degree of freedom nobody has swept. Phase 380 swept the grouping method and linkage
distance; Phase 381 and 409 swept the ranking rule; Phase 408 swept the budget K. **No phase has
swept a cap on the displayed pocket.** `min_size` is a floor; there is no ceiling.

The mechanism that makes this worth a phase rather than a guess: `pockets()` builds each pocket's
centre as a **probability-weighted** mean, `(cen[g] * p[g]).sum(0) / p[g].sum()`. Dropping a pocket's
lowest-probability members therefore moves its centroid very little, while cutting the residues shown
a lot. Precision should rise close to mechanically; DCC should degrade slowly. Whether that trade is
favourable is the question.

## 1. Arms

The shipped `grow` method, `d = 12.0`, `min_size = 3` throughout, ranked by summed probability as
shipped. Two truncation modes:

- **after** — rank the pockets by their full summed probability exactly as shipped, then truncate each
  displayed pocket to its `m` most probable residues and recompute its weighted centroid. The pocket
  *selection* is bit-identical to the shipped pipeline; only what is displayed changes.
- **before** — truncate first, then rank by the truncated sum. This can reorder the pockets.

Grid: `K` in (30, 40, 60, 80, 120) x `m` in (none, 25, 20, 15, 12, 10, 8), both modes.
Populations: cv 760 (selection), strict 114, clean 37, test-other 166 (reported, never selected on).

## 2. Gates

- **G1** — `m = none`, mode `after`, reproduces Phase 408/409's depth-3 success at every K and every
  population to 1e-12. Without this the sweep is measuring a different pipeline.
- **G2** — truncation is a restriction: for every chain and pocket, the truncated index set is a subset
  of the full one, its size is `min(m, full)`, and in mode `after` the ordered list of full index sets
  is unchanged from `m = none`. Checked by set identity, not by count.
- **G3** — the `p20` guard thresholds recomputed here equal the recorded ones: cv 0.3037,
  strict114 0.3165, clean37 0.2335, testother166 0.3467 (to 1e-4). `p20` does not depend on K or m, so
  any drift means the guard is being applied differently than in Phases 327-409.

## 3. Verdicts, with predictions stated before running

- **V1 — can the precision limb be recovered at K = 40?** Expectation: **yes**, for `m <= 15`, because
  precision is nearly mechanical in residues shown.

  > **Pre-run correction, before `sweep411.py` was written.** The sentence above originally read "the
  > limb fails there by only 0.0105". That is the margin on the **clean 37** (0.2230 against 0.2335).
  > On **CV**, the selection instrument, the margin is **0.0170** (0.2867 against 0.3037) — 62% larger.
  > Read off `phase408/out/phase408_coverage.json`. Residues shown at K = 40 on CV is 3 x 11.6 = 34.8,
  > so recovering the limb needs roughly a 6% cut in residues shown if no site residues are lost, which
  > points at `m` near 10-12 rather than 15. The expectation stays "yes" but the predicted `m` is
  > looser than the original sentence implied, and I am recording that rather than quietly widening it.
- **V2 — does recovering it bank a gain?** Expectation: **no.** CV success@3 at the best
  guard-passing cell lands at **0.700-0.712**, i.e. +0.005 to +0.017 over the shipped 0.6947 — short of
  the +0.02 bar. Phase 408 measured CV success@3 **0.7105** at both K = 40 and K = 60 untruncated
  (against the shipped 0.6947), and truncation in mode `after` cannot add a DCC hit that the
  untruncated pocket did not already have except by moving a centroid closer, so the ceiling for this
  sweep is essentially that 0.7105.
- **V3 — is the shipped cell improvable by truncation?** Expectation: **no.** The shipped top-3 pocket
  already averages 10.1 residues, so `m >= 10` is nearly a no-op at K = 30.
- **V4 — how does success@3 decay in m?** Expectation: monotone decreasing, with the knee below
  `m = 12`.

## 4. Decision rule, fixed now

A cell is **adoptable** only if it clears **+0.02 on CV success@3** over 0.6947 **and** passes both
guard limbs. Reporting on the cryptic populations does not create adoptability; CV is the selection
instrument (`NULLS.md` Section 0).

If no cell is adoptable but the limb does become passable, then the limb was never the binding
constraint — the **ranking** was, as Phase 409 found — and the standing "audit the guard's precision
limb" item is closed as answered rather than left open.

If the limb cannot be recovered even at `m = 8`, then it is not a residues-shown cap at all and my
account of its mechanism above is wrong; I will say so.

## 5. What this phase cannot do

It cannot improve coverage. Truncation discards residues from pockets that were already selected; a
chain whose site is not in the candidate pool stays a miss at every m. On the clean 37 at K = 30 that
is 14 of 37 chains, and nothing here touches them. Improvement for those chains has to come from the
residue probabilities, which is the encoder, and that is the next phase regardless of this result.
