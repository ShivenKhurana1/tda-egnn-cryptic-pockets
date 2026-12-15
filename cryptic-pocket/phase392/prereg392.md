# Phase 392 pre-registration — Phases 246 and 247, rescored exactly

Committed before any rescored figure exists.

## 0. Why this replaces a retrain, and the error that made one look necessary

The request was to retrain Phases 246 and 247 because I had reported that neither saved a
checkpoint. **That report was wrong.** `build_nb_loc_scale.py` builds its training cell by splicing
Phase 236's and rewriting only the filename:

```python
code(s236(12).replace("loc236_{arm.replace('+','_')}_seed{seed}", f"loc{PHASE}_{{arm...}}_seed{{seed}}")
```

and the generated notebooks each carry, in cell 12:

```python
torch.save(m.state_dict(), WORK/f"cache/loc246_{arm.replace('+','_')}_seed{seed}.pt")
torch.save(m.state_dict(), WORK/f"cache/loc247_{arm.replace('+','_')}_seed{seed}.pt")
```

My `grep torch.save phase246/build_nb_loc_scale.py` came back empty because the line never exists as
a literal in the builder. **All 64 checkpoints exist.** So both phases can be rescored exactly and
**gated against their published figures**, in about six minutes each, which is strictly better than a
3.7-GPU-hour retrain that could not be gated at all. Corrected in `prereg391.md`, `RESULTS391.md`,
both `PHASE391_NOTE.txt` files and `NULLS.md`.

A retrain would answer a different question — how much of a contrast is training-run variance — and
is not what this phase does.

## 1. Design

Two kernels, one per scale, each mirroring Phase 391 exactly: load the 32 saved checkpoints, score
with the phase's own scoring cell spliced verbatim from its notebook, gate against the published
figures, then split by Phase 391's residual-leak flags and by benchmark.

Sources per kernel are the phase's own five plus the phase itself — the same shape Phase 391 used
for Phase 236.

**The residual-leak flags are Phase 391's and are embedded literally**, not recomputed: the six
residual-leaked structures (`coach420/3HIT`, `holo4k/1EQ9`, `holo4k/1H52`, `holo4k/1JTK`,
`holo4k/1KRE`, `holo4k/1KRF`) came from a screen of the benchmark against the 2,055-chain pool, and
the benchmark set and pool are identical at all three scales, so re-running the screen would answer
the same question with the same inputs at the cost of another fetch.

**This run saves what the originals did not:** the per-structure hit vectors, for every arm and seed
subset used. Phase 391 could compute a structure bootstrap for Phase 236 only because it re-scored
from checkpoints; saving the hits means no future question about these two needs a GPU at all.

## 2. Gates

Per kernel:

- **G1** — reproduce the published figures at 1e-9, read at full stored precision from that phase's
  own `phase{N}_summary.json`: 32 per-seed pooled DCC values, 4 ensemble rates, and all 64
  per-benchmark per-seed values. 100 checks, as in Phase 391.
- **G2** — the scored set is 174 COACH420 + 968 HOLO4K = 1,142, with 1,149 grouped and 7 carrying no
  rate, and those 7 are the same structures Phase 391 named.
- **G3** — the pool is 2,055 chains and the benchmark 2,082 chains, matching `n_train_chains` and
  `n_bench_chains_valid`.
- **G4** — all six residual-leaked structures from Phase 391 are present in the scored set, so the
  split is over the same 1,136.

A gate failure is reported as a failure and no rescored figure is adopted on a failed G1–G3. G1 is
the one that matters: if it passes, these are the published models, not a retrain.

## 3. Verdicts

- **V1** — the four arms on the residual-free 1,136, beside the published all-scored values.
- **V2** — the five contrasts on the residual-free set with the 5,000-draw structure bootstrap, which
  has never been available for either phase.
- **V3** — the same split by benchmark, COACH420 173 and HOLO4K 963. Phase 391 found the two
  benchmarks disagree in opposite directions at 35M; this asks whether that holds at 650M and 3B.
- **V4** — clean versus residual-leaked, reported as underpowered at n=6, as in Phase 391.

## 4. The expectation I am held to

Removing 6 of 1,142 structures cannot move an arm by more than 6/1136 = 0.0053 in the extreme, so
**I expect every arm to move by well under 0.002 and no contrast to change sign** — the same as
Phase 391 found at 35M. The interesting result, if there is one, is V3.

On V3 I expect the COACH420-versus-HOLO4K disagreement to persist in direction, because the
published seed-paired splits already show it: `geom+topo − geom` on COACH420 is −0.0194 at 35M,
+0.0237 at 650M and **−0.0409 at 3B** (1 win of 8), while on HOLO4K it is +0.0096, +0.0200 and
+0.0066. If the structure bootstrap contradicts that, the seed-paired reading was the weaker test,
which Phase 391 §7 already demonstrated once.

## 5. Limits

- The structure bootstrap resamples structures, not proteins; nothing here is homology-clustered
  beyond the 30%-identity screen itself.
- Phase 24's objection is untouched: these figures are on 174 of 420 and 968 of 4,009, the
  benchmark-side-filtered subset its header calls "easier, non-comparable".
- 25 contrasts per kernel with no multiplicity correction, 50 across the two.
- DCC is 4 Å to a ligand centre of mass, not the cryptic instrument's 8 Å top-3.
