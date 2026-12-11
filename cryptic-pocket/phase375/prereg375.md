# Phase 375 — pre-registration

Re-read every remaining conclusion in the repository that rests on the superseded homology flags.
Phase 374 showed that 23 of 49 CryptoBench-test flags and 9 of 82 benchmark flags were false positives,
and `phase374/out/phase374_homology.json` is now the authoritative flag set. Phases 370–373 were
corrected in Phase 374. This phase finds and re-reads the rest.

This is a **re-read, not a new measurement**: every number comes from per-chain artifacts already on
disk. Nothing is fitted, no kernel is run.

## Everything found, and whether it can be re-read locally

Searched for `phase277c_homology`, `csb_leak`, `cbtest_leak` across the repository.

| site | what rests on the flags | local? |
|---|---|---|
| A1 | `phase277/results/phase277_csb_protein_per_seed.csv` — Phase 277d protein-level PR/ROC on csb98, all vs clean, 8 seeds | **yes**, per-chain per-seed rows on disk |
| A2 | `phase369/p369_csb98.json` — per-chain `p`/`y` arrays, so pooled and per-protein ROC/PR over any subset | **yes** |
| A3 | `phase326/failure326.py` — its clean-vs-leaked benchmark AUC comparison | **yes**, from `p326_rows.json` |
| A4 | `phase370/model370.py` — the homology effect adjusted for label density, chain length and crypticity severity | **yes** |
| A5 | the `clean` field stored inside `phase326/p326_rows.json`, 98 benchmark rows | **yes**, a stale data field |
| B1 | `phase277/results/phase277_csb_pooled_per_seed.csv` — Phase 277d *pooled* residue metrics on the clean subset | no: needs Phase 277d's residue predictions, off this machine |
| B2 | `phase311/phase311_summary.json` — `csb_cryptic_clean` pooled and per-protein | no: same, Phase 311's predictions are off this machine |
| B3 | **`pm_leak`** — the PocketMiner benchmark flags, 35 chains, 29 leaked / 6 clean, used by Phase 277d and Phase 311 (`pocketminer_clean`) | **no, and never re-screened at all**: those queries were not in the Phase 374 run |

`phase327/p327b.json` stores `clean: None` on every row, so it carries no stale flag.

## B3 is the one real gap, and its direction is known

The PocketMiner flags were produced by the same Phase 277c screen against the same 7,339-chain pool, so
they carry the same defect. The training side can only shrink, so chains can only move leaked → clean:
`pocketminer_clean` can only grow from 6 and `pm_leak` can only fall from 29. The size is unknown and
this phase does not guess it. Fixing it needs a kernel run with the 35 PocketMiner sequences as queries.

## Verdicts

Same rules as Phases 371, 373 and 374. For each re-read conclusion: **leakage-driven** if the
clean-minus-leaked interval excludes 0 and the clean level falls outside the published all-chain
interval; **survives** if the clean level is inside it and the difference interval contains 0 with
half-width < 0.10; **not established** otherwise. Chain bootstrap, 10,000 resamples, seed 0; the Phase
370 regression keeps its own 20,000 resamples at seed 370 so it stays comparable to what it published.

## Reproduction gate

Each re-read script must first reproduce the published figure it is re-reading, from the same artifact
with the old flags, before the corrected split is reported. A site whose published figure cannot be
reproduced is reported as a failed gate, not re-read.

## If it goes against the project

Phase 374 moved the cryptic headline **up**, from 0.500 to 0.622, by removing false leak flags. The same
correction applied here will move the "clean" subsets of Phases 277d, 311 and 369 up as well, because
their clean groups gain chains that were wrongly excluded. Those are *external-benchmark* numbers used to
argue the model generalises, so the correction flatters the project. It is reported in full either way,
and the stale-flag problem is named as a defect of this repository rather than buried in a footnote.
