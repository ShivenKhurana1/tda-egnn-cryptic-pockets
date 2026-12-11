# Phase 374 — pre-registration

Re-screen the homology flags against the pool the shipped checkpoints **actually** trained on, 7,004
chains, instead of the 7,339 that Phases 277c and 372 screened against. Written and pushed before the
kernel returned anything.

## The mismatch, traced

| step | chains | source |
|---|---|---|
| Phase 96 round-3 blob | 7,513 | `phase96_graphs_esm3b.pt` |
| Phase 251: drop everything ≥30% identity to COACH420 | −332, then −3 in centre recovery → **7,178** | `phase251-clean-centers.log`, saved as `order_keys` in `phase251_clean_centers.pt` |
| Phase 266a: drop everything ≥30% identity to CryptoBench val/test | −174 → **7,004** | `phase266a_pool_exclusions.json`, whose own `n_pool` field reads 7178 |
| what Phase 277c and Phase 372 screened against | blob − 266a drops = **7,339** | `build_nb277c.py`, `build_nb372.py` |

So both homology screens included **335 chains that Phase 251 had already removed and that no shipped
checkpoint ever saw.** Phase 266a itself ran on the 7,178, as its stored `n_pool` records; only the two
later screens reached past it to the raw blob.

Every `*_leak` flag in the repository comes from one of those two screens. Phases 370, 371, 372 and 373
all rest on them.

## Direction, fixed before the numbers

The training side can only **shrink**, so a chain can only move from leaked to clean, never the other
way. Clean groups can only grow. The clean-group *performance levels* can move either way, since the
chains joining them are arbitrary with respect to performance.

## The kernel

One mmseqs2 `easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1` run — the project's standard since
Phase 265 — over a FASTA holding exactly the sequences Phase 372 clustered, relabelled so the two pool
definitions can be read off the same clustering:

- `POOL7004__` — `order_keys` from `phase251_clean_centers.pt`, minus the 174 Phase 266a drops
- `EXTRA335__` — the blob chains Phase 251 removed, which Phase 372 wrongly counted as training side
- `CBTRAIN__` — CryptoBench train, 700 chains, the fine-tuning set
- `CBTEST__` — all 182 CryptoBench test chains
- `CSB__` — the 98 resolved cryptic-site-benchmark apo chains

Reading **(a)** counts `POOL7004 ∪ EXTRA335 ∪ CBTRAIN` as training side and must reproduce Phase 372.
Reading **(b)** counts `POOL7004 ∪ CBTRAIN` and is the corrected answer. Same clustering, so the only
difference between the two readings is the pool definition.

## Gates

1. `POOL7004 ∪ EXTRA335` must equal Phase 372's 7,339 pool exactly, and `|EXTRA335| == 335`,
   `|POOL7004| == 7004`. Asserted in the kernel.
2. Reading (a) must recover **82 leaked of 98** benchmark chains and **49 leaked of 182** CryptoBench
   test chains, chain for chain against `phase372/out/phase372_homology.json`.

If gate 2 fails, the run is reported as a failed gate and no corrected flags are published from it.

## Outcomes, fixed now

- **No flag changes.** The caveat in Phases 372 §3 and 373 §7 is retired and those phases stand as
  written. The 335 chains, though never trained on, were homologous to something that was.
- **Some flags flip to clean.** The clean groups grow. I recompute Phase 371 (strict 114) and Phase 373
  (test other 166) on the corrected split with the existing scripts, and restate both headlines
  whichever way they move — including if the clean cryptic headline rises above 0.500 and makes the
  project look better, and including if it falls.
- **The 4 strict chains with CryptoBench-*train* witnesses cannot change,** since the fine-tuning set is
  untouched. If any of them does, something is wrong with the run and I report that instead.

No widening of the identity threshold, no dropping of the coverage requirement, and the corrected pool
is the one the training log records, not whichever one gives the preferred answer.

## What this does not settle

It re-screens the queries against the right pool. It does not revisit whether the 700 CryptoBench train
chains are the right fine-tuning set, and it does not touch the 760 CV chains, which are CryptoBench
train and leaked by definition.
