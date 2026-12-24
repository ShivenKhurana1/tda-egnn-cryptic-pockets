# Phase 409 pre-registration — can the high-K coverage be converted into rank?

Written before anything was computed. Every number in §4 is a prediction.

## 0. What Phase 408 left open

Phase 408 showed the cryptic deficit at the adopted configuration is a **thirty-residue candidate
budget**, not the learned probabilities: raising K alone lifts pool reach on the clean 37 from 0.6216
to 0.8378 and on strict 114 to 0.8860, while **hit@3 stays flat** (0.6216 -> 0.6486). The candidates
exist; summed residue probability cannot lift them into the top three.

Phases 381 (16 label-free rules) and 382 (a 27-feature learned scorer) both returned "no" — but both
swept ranking at K = 30, where the generator emits 2.9 pockets and `success@3` *is* pool reach, so
there was nothing to reorder. Their verdicts are sound at the adopted configuration and say nothing
about K = 120, where there are ~10 pockets and 0.78-0.84 reach. This phase re-runs both there.

## 1. Method: the published scripts, not reimplementations

`sweep381.py` and `scorer382.py` hardcode their geometry grid. Rewriting the 16 rules or the 27
features here would risk measuring a copy rather than the thing refuted. Instead each script gains one
optional override read from the environment variable `P409_GEOMS`; **unset, the published grid and
every published number are unchanged.** Nothing else in either script is touched.

New geometries, all `grow`, d = 12.0, min_size 3, varying only K, as in Phase 408:

    grow_K40_d12_m3, grow_K80_d12_m3, grow_K120_d12_m3, grow_K240_d12_m3

K = 120 is the primary: Phase 408 put reach there at 0.7838 (clean 37) and 0.8421 (strict 114) with
9.8 pockets, the first budget at which a depth-3 ranking problem genuinely exists.

## 2. Gates

- **GATE R1** — with `P409_GEOMS` unset, `sweep381.py` reproduces `phase381/out/phase381_sweep.json`
  exactly. **GATE R2** — likewise `scorer382.py` against `phase382/out/phase382_scorer.json`. If
  either fails, the override has changed the published result and the whole phase is rejected.
- **GATE K** — at the new geometries the `sum` rule's depth-3 success equals Phase 408's `hit3` at the
  same K, to 1e-12. The two phases must be grouping identically or the comparison is between scripts.
- **GATE O** — the `oracle_dcc` reference's success@1 equals pool reach at every geometry, as in Phase
  381's own G5. This is what makes "headroom" a measured quantity rather than an assumption.

## 3. The constraint that bounds what this phase can conclude

Phase 408 established that the guard's **precision limb fails from K = 40 on both populations**, while
the size limb passes until K = 320. So **no geometry in this phase is adoptable under the guard as it
stands, however well the ranking performs.** This is a headroom measurement, stated as such before any
result: a good number here licenses auditing the precision limb, not shipping a configuration. Writing
it up as an improvement would be selection on a constraint this project deliberately imposed.

## 4. Verdicts, with predictions

- **V1 — label-free rules at high K.** Best candidate rule's depth-3 gain over `sum`. Phase 381 closed
  6.8-7.9% of the reach gap at its richer geometries; the gap at K = 120 is 0.1352 on the clean 37 and
  about 0.14 on strict 114. Expectation: the best rule gains **+0.01 to +0.04** at depth 3 and **does
  not clear the +0.02 bar on CV**. Expectation on which rule: a concentration rule (`sumsq`, `max`, or
  `top3mean`), not `sum_n*`, because dividing by size is what Phase 395 showed over-corrects.
- **V2 — the learned scorer at high K.** Expectation: better than any closed-form rule, because Phase
  382's HGB expressed a concentration preference no monotone rule could — **+0.02 to +0.06** at depth 3
  on CV out-of-fold, still leaving over half the reach gap uncollected.
- **V3 — total headroom.** The oracle's depth-3 success minus `sum`'s, per population and K. This is
  the ceiling any ranker could reach. Expectation: **+0.13 to +0.14** at K = 120 on both cryptic
  populations — i.e. ranking is worth more than twice everything Phases 379-382 chased combined, *if*
  it can be collected.
- **V4 — does any high-K cell pass the guard?** Expectation: **none**, on the precision limb, at every
  K >= 40, confirming Phase 408 through a second code path.

## 5. Decision rule

Nothing is adopted here; §3 forbids it. If V1 and V2 both fall well short of V3's ceiling, the
conclusion is that the pocket *representation* is the limit — 27 features and 16 rules cannot tell a
true site from a decoy pocket — and the next step is a representation that sees structure, not a
better scalar rule. If V2 approaches V3, the precision limb becomes the thing standing between this
project and ~0.80, and auditing it becomes the highest-value work available.

If either reproduction gate fails, no verdict is reported at all.

## 6. Limits

- The published 8-seed probabilities, not Phase 394's clean-114 retrain, so the primary instrument is
  strict 114 / clean 37 as in Phases 377-408; the clean-114 figure would need the 394b dump rescored.
- Phase 397's reseed spread of 0.0263 on this instrument bounds how finely any gain can be read, and
  one chain is 0.027 on the clean 37.
- Out-of-fold on CV for the learned scorer; other populations use a model refit on all 760, exactly as
  Phase 382 did, so those rows are not held out w.r.t. the scorer.
