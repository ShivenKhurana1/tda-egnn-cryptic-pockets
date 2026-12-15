# Phase 391 — the Phase 236/246/247 benchmark, re-verified and re-split

G1, G2 and G3 passed. **G4 failed, and the gate was the bug** (§2). The pre-registration's adoption
rule covers G1–G3, so the figures below stand; the failure is reported, not buried.

## 1. Gates

```
reproduction, 100 checks (32 per-seed + 4 ensemble + 64 per-benchmark): all match   GATE 1 PASSED
grouped 1149 | scored 1142 (coach420 174 + holo4k 968) | carrying no rate 7         GATE 2 PASSED
pool 2055 (expect 2055) | benchmark chains 2082 (expect 2082)                       GATE 3 PASSED
benchmark sequences: 2060 of 2082 chains | unresolved 0                             GATE 4 FAILED
```

G1 is the strong one: reloading the 32 Phase 236 checkpoints and re-scoring reproduces **all 100
published figures at 1e-9** — 32 per-seed pooled DCC values, 4 ensemble rates, and all 64
per-benchmark per-seed values — so the scoring path is the published one.

**The 1,149-vs-1,142 discrepancy is resolved.** Seven structures are grouped but carry no rate,
because `dcc_dist` returns `None` where no chain has ligand atoms: `coach420/2RKM`,
`coach420/3CAG`, `coach420/3KV8`, `holo4k/1D2Z`, `holo4k/1FJJ`, `holo4k/1H0B`, `holo4k/1PBT`. The
kernel confirms `ligs` is empty for all seven. So "1,149 leakage-clean benchmark units" is the
grouped count and 1,142 is the scored count — the same bookkeeping gap Phase 254 had at 420 vs 413,
and the one left open in Phase 388.

## 2. The G4 failure: my gate, not the screen

I wrote G4 as `len(bench_seqs) == len(valid_keys)`, keying sequences by `PDBID_CHAIN`. It came back
2,060 of 2,082 with **zero unresolved chains** — nothing failed to fetch or parse. The 22 missing
are key collisions, and the arithmetic pins them down:

```
by_structure (src, pdb) keys : 1149      distinct pdb ids fetched : 1127     -> 22
benchmark chain keys         : 2082      distinct (pdb, chain)    : 2060     -> 22
```

**22 PDB entries are scored under both COACH420 and HOLO4K**, one chain each, so they collapse to
one sequence key. That is correct for the screen — a duplicate has the same sequence, clustering it
once is right, and the flag maps back to both benchmark copies — but it breaks a gate written as if
the two sets were disjoint. The 109 shared PDB ids between the two `.ds` files, found in Phase 388,
are why.

**It also means the published pooled figure double-counts those 22 entries**, since `by_structure`
keys on `(src, pdb)` and 174 + 968 = 1,142 counts each shared entry twice. A minor weighting note on
the pooled rate, not an error in any arm.

## 3. V1 — Phase 15's single pass did leave residuals, but barely

| round | chains in | leaked |
|---|---|---|
| 1 | 2,060 | **10** |
| 2 | 2,050 | **0** — fixpoint |

Ten chains over six structures, all six scored: `coach420/3HIT`, `holo4k/1EQ9`, `holo4k/1H52`,
`holo4k/1JTK`, `holo4k/1KRE`, `holo4k/1KRF` — **0.53% of the 1,142**. Six witness training chains,
the widest being `1FMI_A` with four. The fixpoint came at round 2, unlike Phase 388's HOLO4K screen
which needed 13; a query-side screen is far less exposed to Phase 387's non-idempotence than a
training-side one, as pre-registered.

**My expectation of "few or no residuals" held.** Phase 15 used the right criterion against the
right pool and the pass was very nearly complete.

## 4. V2 — removing them changes nothing

| subset | n | no-topo | full | geom | geom+topo |
|---|---|---|---|---|---|
| published / all scored | 1,142 | 0.5070 | 0.5333 | 0.5552 | 0.5806 |
| **residual-free** | **1,136** | **0.5062** | **0.5317** | **0.5537** | **0.5792** |

Shifts of −0.0008, −0.0016, −0.0015, −0.0014. Every contrast keeps its sign, its win count and its
interval. **So the answer to "rescore 236/246/247 on the clean subset" is that their figures were
already on a clean benchmark, and now that is verified rather than assumed** — the screen holds for
all three, since the benchmark set and the pool are identical across them.

## 5. V3 — the two benchmarks disagree, in opposite directions, and the pooled figure hides it

This is the finding. 8-seed ensemble with the 5,000-draw structure bootstrap:

| contrast | pooled (1,136) | COACH420 (173) | HOLO4K (963) |
|---|---|---|---|
| `full − no-topo` | +0.0255 [+0.0000, +0.0511] | **+0.1040 [+0.0405, +0.1734]** | +0.0114 [−0.0166, +0.0384] |
| `geom − no-topo` | **+0.0475 [+0.0220, +0.0722]** | **+0.1734 [+0.1040, +0.2428]** | +0.0249 [−0.0010, +0.0509] |
| `geom − full` | +0.0220 [−0.0009, +0.0440] | **+0.0694 [+0.0116, +0.1272]** | +0.0135 [−0.0114, +0.0374] |
| `geom+topo − geom` | **+0.0255 [+0.0053, +0.0467]** | −0.0289 [−0.0867, +0.0289] | **+0.0353 [+0.0135, +0.0571]** |
| `geom+topo − full` | **+0.0475 [+0.0282, +0.0678]** | +0.0405 [+0.0000, +0.0867] | **+0.0488 [+0.0270, +0.0706]** |

Arms, per benchmark, residual-free — the ensemble split was never published, only the per-seed one:

| | n | no-topo | full | geom | geom+topo |
|---|---|---|---|---|---|
| COACH420 | 173 | 0.3931 | 0.4971 | **0.5665** | 0.5376 |
| HOLO4K | 963 | 0.5265 | 0.5379 | 0.5514 | **0.5867** |

**On COACH420, geometry beats topology** (+0.0694, excludes zero) and adding topology on top of
geometry is negative (−0.0289, not established). **On HOLO4K the opposite**: geometry over topology
is null (+0.0135), and adding topology on top of geometry is a clear gain (+0.0353, excludes zero).
Topology over sequence alone is +0.1040 on COACH420 and null on HOLO4K.

HOLO4K is 85% of the pooled set, so the pooled row is mostly HOLO4K — which is why `geom − full`
fails to clear zero pooled while clearing it decisively on COACH420. The project's localization
conclusions were drawn pooled, and the two benchmarks do not agree.

Geometry helps most where sequence alone does worst: `geom − no-topo` is +0.1734 on COACH420, where
the no-topo arm scores 0.393, against +0.0249 on HOLO4K, where it scores 0.527.

## 6. V4 — underpowered, as pre-registered

The six residual-leaked structures score 0.667 / 0.833 / 0.833 / 0.833. Differences of −0.16 to
−0.30 against the clean set, **none clearing zero** at n=6 (P(>0) between 0.064 and 0.237). The
direction matches Phase 390's V4; the size is not measurable here.

## 7. A correction to what I reported before this ran

Before the kernel returned I reported the per-benchmark **seed-paired** contrasts from the published
arrays (`phase391/split246.py`), and said `geom − no-topo` is "positive at 7/8 or 8/8 seeds in all
nine cells — the most robust thing in this line". The win counts are right, but a reader would take
that as established, and the structure bootstrap does not support it on HOLO4K: **+0.0249 [−0.0010,
+0.0509], which does not clear zero**, where the seed-paired test gave p = 0.0078. The seed-paired
test accounts for seed variation only, not structure variation, and is the more liberal of the two.
The `split246.py` figures remain the only ones available for Phases 246 and 247, and should be read
with that caveat.

## 8. What still cannot be done, and why

> **CORRECTION (Phase 392): this is false — Phases 246 and 247 DO save their 32 checkpoints.**
> `build_nb_loc_scale.py` line 58 splices Phase 236's training cell and rewrites only the filename:
> `s236(12).replace("loc236_{arm...}_seed{seed}", f"loc{PHASE}_...")`. The generated notebooks each
> carry `torch.save(m.state_dict(), WORK/f"cache/loc246_...pt")` and `...loc247_...pt` in cell 12.
> My `grep torch.save phase246/build_nb_loc_scale.py` came back empty because the save line lives in
> Phase 236's notebook, never as a literal in the builder. So both phases can be rescored exactly,
> gated, in about six minutes each — no retraining, and no ungateable comparison.

- ~~**Phases 246 and 247 cannot be rescored exactly.**~~ `grep torch.save phase246/build_nb_loc_scale.py`
  is empty, but the save line is spliced in from Phase 236's notebook: both phases DO save 32 checkpoints. Retraining is ~3.7 GPU-hours and **could not be gated**
  against the published figures, so a leakage effect would be inseparable from a training-run
  difference. Their per-benchmark seed-paired contrasts are in
  `phase391/out/phase391_published_splits.json`, which needed no run.
- No per-structure hits were saved for any of 236/246/247, so the structure bootstrap in §5 exists
  only because this phase re-scored Phase 236 from its checkpoints. For 246/247 it is unrecoverable.
- Phase 24's objection is untouched and is the opposite complaint: filtering the benchmark side
  yields "an easier, non-comparable subset" (its own header), and these figures are on that subset —
  174 of 420 COACH420 and 968 of 4,009 HOLO4K. Scoring the full benchmark needs a training-side
  screen and a retrain.
- 45 contrasts in `split246.py` and 25 here, with no multiplicity correction.
