# Phase 389 — COACH420 leak flags

All four pre-registered gates passed. `phase389/out/phase389_coach420_flags.json` is the
authoritative artifact: four flag columns over all 420 COACH420 entries, with witnesses.

## 0. The design decision, made before the run

My first draft used ONE pooled clustering read four ways. Phase 387 established that
`easy-cluster` membership is not invariant to what else is in the input set, so a reading taken
with 7,513 chains present does not answer "does this entry have a homolog in the 7,004" — the
same class of error as Phase 374's. The kernel therefore runs **one clustering per training
side**, each holding exactly that side plus the 420 COACH420 entries, which is also how Phase 251
ran its own screen, and makes Gate 2 a comparison on the identical input set.

Five clusterings in all: the four sides plus an R clustering that reproduces Phase 374.

## 1. Gates

```
GATE 1  7004 + 335 = 7339; Phase 251 stored n_train_excluded = 332
GATE 2  blob chains homologous to COACH420: 332  (Phase 251 excluded 332)
GATE 3  reading (b) cbtest 26/182 and csb 73/98, mismatches 0 and 0
        reading (a) cbtest 49 and csb 82        -- Phase 374's own reading_a
GATE 4  420 of 420 entries recovered; every key carries a chain letter; named chain absent for 0
```

Gate 2 is the strong one: re-running Phase 251's screen on its own input set returns its stored
exclusion count exactly. Gate 4 was written because `pm_leak`'s six chain-letterless keys
silently miscounted 5 of 34 PocketMiner chains until Phase 377; `coach420.ds` carries an explicit
chain letter on all 420 entries and 420 unique PDB ids, so the keys are unambiguous.

## 2. The flags

| training side | chains | COACH420 leaked | clean |
|---|---|---|---|
| Phase 96 round-3 blob (pre-Phase-251) | 7,513 | **371 (88.3%)** | 49 |
| **Phase 251 clean list — what Phase 253/254 trained on** | **7,178** | **53 (12.6%)** | **367** |
| Phase 266a pool (the cryptic line) | 7,004 | 50 (11.9%) | 370 |
| CryptoBench train (the cryptic finetune set) | 700 | 145 (34.5%) | 275 |
| clean on **every** side | — | — | **45** |

**Which column applies.** `phase253/build_nb253.py` states its training set is "Phase 53's
COACH420-clean 7,181 chains (Phase 251 …)" and the Phase 253/254 line touches CryptoBench
nowhere (`grep -i cryptobench phase253/build_nb253.py` is empty). `phase254_summary.json`
stores `n_train` 7178. So **`pool7178_leak` is the column that applies to the COACH420 DCC
figures** in Phases 86/253/254. `cbtrain_leak` is reported for completeness and does not bear
on them.

## 3. Verdicts

**V1 — is the 7,178 list clean with respect to COACH420? No: 53 of 420 entries, 12.6%.**
This is the list Phase 251 built *specifically* to be COACH420-clean, and the pre-registered
expectation was "a small but nonzero count, in the tens". It is 53.

**V2 — Phase 251's screen did most of the work.** It cleared 318 of the 371 entries that are
leaked against the raw blob; 53 survived it. Nothing is leaked against 7,178 that was not
already leaked against the blob (0 entries), so the screen introduced nothing.

**V3 — 34 entries are present in a training set as the same PDB entry**, not merely as a
homolog: e.g. `1GSA_A → BLOB__1GSA_A`, `1PNF_A → BLOB__1PNF_A` (identical chain),
`1DCP_A → BLOB__1DCP_H`, `1I7L_A → BLOB__1I7L_B` (sister chain). Against the applicable 7,178
list this is not the dominant effect — most of the 34 are blob-only, cleared by Phase 251.

**V4 — Phase 387's residual explains the 7,178 leak completely.** The 53 leaked entries have
33 distinct witness chains, and **33 of 33 lie inside Phase 387's 50-chain `residual_251`** —
the chains Phase 251's single-pass screen failed to remove. Zero outside. So the COACH420 leak
against the 7,178 list is not a separate phenomenon: it *is* the non-idempotence Phase 387
found, measured from the benchmark side. The leak is concentrated — one witness (`2B9L_A`)
accounts for 16 of the 53 entries, median 1.

Phase 388's HOLO4K screen would remove 21 of those 33 witnesses as a side effect.

## 4. What this closes

Phase 387 recorded that COACH420 "has no leak flag anywhere in the repository", so its figures
"cannot be re-read on corrected flags" the way CryptoBench's, the benchmark cryptic set's and
PocketMiner's were in Phases 374–378. **That gap is now closed on the membership side.** The
flags exist; `phase387/RESULTS387.md` §4 and the `NULLS.md` addendum are corrected in place.

## 5. What this does NOT close

`phase254_summary.json` stores only aggregates (`per_seed`, `ensemble_rate`, `two_way`) and no
per-structure hits, so **no COACH420 `[clean]` DCC can be computed from what is on disk.** That
needs a scoring run against the 32 Phase 253 checkpoints. Phase 254's own scoring kernel ran in
2.5 minutes on a T4 and all five of its kernel sources are still available, so it is cheap —
but it is a run, not a re-read. **Phase 390 ran it:** all four gates passed, and on the 361
clean ligand-bearing structures the arms move by at most 0.022 (no-topo 0.5012 -> 0.4792, full
0.5860 -> 0.5679, geom 0.6199 -> 0.6122, geom+topo 0.5884 -> 0.5900). See `phase390/RESULTS390.md`.

Also untouched: the **2,055-chain pool** behind the COACH420 figures in Phases 236/246/247,
which is not available locally and is a different training set from either column here.
