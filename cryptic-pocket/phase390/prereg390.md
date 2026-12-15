# Phase 390 pre-registration — rescoring COACH420 on the homology-clean subset

Committed before any rescored figure exists.

## 1. What is being corrected, and which flag column applies

`phase254_summary.json` stores only aggregates — `per_seed`, `ensemble_rate`, `two_way` — and no
per-structure hits, so the clean subset cannot be read off disk. This is a scoring run.

The Phase 253/254 localization line trains on **Phase 251's clean list, 7,178 chains**
(`phase254_summary.json`: `n_train` 7178) and touches CryptoBench nowhere. So the applicable
column is **`pool7178_leak`**: 53 of 420 entries leaked, 367 clean. Not `pool7004_leak` (the
cryptic line's checkpoints) and not `cbtrain_leak` (a finetune set this line never uses).

Published figures being corrected (`phase254/results/phase254_summary.json`, n=413 with a ligand):

| arm | per-seed mean | 8-seed ensemble |
|---|---|---|
| no-topo | 0.4401 | 0.5012 |
| full | 0.5342 | 0.5860 |
| geom | 0.5681 | 0.6199 |
| geom+topo | 0.5439 | 0.5884 |

and the contrasts `full − no-topo` +0.0887 [+0.0386, +0.1404], `geom − no-topo` +0.1201,
`geom − full` +0.0307 [−0.0146, +0.0751], `geom+topo − geom` −0.0217.

## 2. Design

Splice Phase 254's cells 1–5 **verbatim** from `phase254/build_nb254.py` — the same model cell,
the same checkpoint loading, the same `centers_for`, the same `hits`/`rate` — so the scoring is
not reimplemented. Then replace cells 6–7 with the clean/leaked split. Same five kernel sources,
plus `blackpearls1/phase389-coach420-leak-flags` for the flags; `phase389_coach420.json` is read
from that kernel's output rather than embedded, so the flags cannot drift from Phase 389.

## 3. The join, gated rather than assumed

Phase 53's cache keys are tuples `(pdb_id, chain)`; Phase 389's flag keys are `PDBID_CHAIN`
strings. The kernel builds an explicit bijection and **raises** on any key that does not resolve.
It never defaults a missing flag — a `.get(key, True)` default silently miscounted 5 of 34
PocketMiner chains for three phases (Phase 377).

## 4. Gates

- **G1** — the re-run reproduces Phase 254's published numbers: all 32 per-seed pooled DCC values
  (4 arms × 8 seeds) and all 4 ensemble rates, to 1e-4. Scoring is deterministic under
  `torch.no_grad` with fixed checkpoints, so this should be exact.
- **G2** — the join is a bijection: all 420 flag keys resolve to distinct cache keys and all 420
  cache keys are covered; 0 unresolved.
- **G3** — `len(raw_cache)` 420, structures with a ligand 413, `n_train` 7178, matching Phase 254.
- **G4** — the partition is exhaustive: `n_clean + n_leaked == 413` on the ligand-bearing set, for
  each flag column used.

A gate failure is reported as a failure and no corrected figure is adopted on a failed G1–G3.

## 5. Verdicts

- **V1** — the four arms' pooled DCC on the clean subset (`pool7178_leak` false), per-seed and
  8-seed ensemble, beside the published all-structure values.
- **V2** — does the headline contrast survive? `full − no-topo` on the clean subset, seed-paired
  and with the 5,000-draw structure bootstrap, same `default_rng(254)` machinery.
- **V3** — does the Phase 236–247 conclusion survive? `geom − full` and `geom+topo − geom` on the
  clean subset.
- **V4** — clean versus leaked, per arm, on the 8-seed ensemble, with a difference interval. This
  asks whether homology buys localization performance here.

Secondary, reported but labelled **underpowered**: the same on the 49 entries clean against the
raw blob — the most stringent reading, "no homolog at any stage" — and on the 45 clean on every
side. At 49 structures a rate has a half-width near ±0.14, so no contrast there will be
established either way.

## 6. The expectation I am held to

Only 12.6% of entries are leaked, so unlike the cryptic instrument (114 → 37) this barely
shrinks the evaluation set: 367 of 420, about 360 of 413 with a ligand. The arithmetic bound is
worth stating because it is a sanity check on the code, not a prediction:
`p_clean − p_all = (n_leak/n_clean) × (p_clean − p_leak)`, and with `n_leak/n ≈ 0.128` a shift
larger than about ±0.13 is arithmetically impossible. **I expect the arm figures to move by a
few points at most and all three contrasts to keep their sign and significance.** A large shift
means a join or masking bug, not a leakage finding.

For V4 I expect no established difference: ~50 leaked structures give a half-width near ±0.14 on
their own rate, so even a real effect the size of the cryptic one (−0.11 residue AUC) would not
clear zero here.

## 7. Limits

- This corrects the **7,178-pool** COACH420 figures only. The COACH420 numbers in Phases
  236/246/247 rest on a **2,055-chain pool** that is not available locally and was never screened
  here; they are untouched and are not claimed to be corrected.
- Phase 389's flags are membership, not causation: a flagged entry is one with a ≥30%-identity
  training homolog, which is not the same as the model having memorised it.
- DCC here is Phase 53's definition — predicted pocket centre within 4 Å of any ligand centre of
  mass — not the 8 Å top-3 criterion the cryptic instrument uses. The two are not comparable.
