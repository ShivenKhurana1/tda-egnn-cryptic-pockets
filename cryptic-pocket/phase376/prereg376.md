# Phase 376 — pre-registration

Re-screen the PocketMiner test chains against the 7,004-chain pool the shipped checkpoints trained on.
This closes the last gap Phase 375 could not: `pm_leak` is the only flag set in the repository still
carrying the 7,339-chain pool error. Written and pushed before the kernel returned anything.

## What rests on it

`phase277c_homology.json` holds `pm_leak` for 35 PocketMiner test chains, **29 leaked / 6 clean**. Two
published results use it:

- `phase277/results/phase277_analysis.txt`: `pocketminer [clean] 6 proteins, 365 residues, 104 positive,
  pooled PR-AUC 0.8870 ± 0.0528, ROC-AUC 0.9198 ± 0.0254`, and the 8-seed ensemble `[clean] pooled PR
  0.9093 ROC 0.9367`.
- `phase311_summary.json`: `pocketminer_clean`, `n_proteins 6, n_res 365, n_pos 104, roc_seed_mean
  0.9469`.

These are the project's strongest external-benchmark numbers — ROC above 0.92 on an MD-derived cryptic
benchmark — and the `[clean]` row is what makes them an argument about generalisation rather than about
memorised homologs. It rests on 6 chains.

## The kernel

Same shape as Phase 374. One mmseqs2 `easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1` run over a
FASTA relabelled so both pool definitions read off one clustering:

- `POOL7004__` — `order_keys` from `phase251_clean_centers.pt` minus the 174 Phase 266a drops
- `EXTRA335__` — the blob chains Phase 251 removed, which Phase 277c wrongly counted as training side
- `CBTRAIN__` — CryptoBench train, 700 chains
- `PM__` — the 35 PocketMiner test chains, sequences re-derived from their own cleaned apo structures
  (`Mickdub/gvp@pocket_pred`), the same parse Phase 277a and 277c used
- `CSB__` — the 98 benchmark cryptic apo chains, as a second gate

Reading **(a)** counts `POOL7004 ∪ EXTRA335 ∪ CBTRAIN` as training side; reading **(b)** only
`POOL7004 ∪ CBTRAIN`.

## Gates

1. The partition must come out `|POOL7004| == 7004`, `|EXTRA335| == 335`, union equal to Phase 277c's
   7,339. Asserted in the kernel.
2. Reading (a) must reproduce **`pm_leak` 29 of 35, chain for chain** against the stored
   `phase277c_homology.json`, and **82 of 98** on the benchmark chains.
3. Reading (b) must reproduce Phase 374's **73 of 98** on the benchmark chains, chain for chain. This is
   the cross-check that the two kernels agree where they overlap.

If gate 2 or 3 fails, the run is reported as a failed gate and no corrected `pm_leak` is published from
it. A failure on the PocketMiner side specifically would most likely be a sequence-derivation difference
rather than a clustering one, since those 35 sequences are fetched over the network from a third-party
repository; the gate is there to catch exactly that.

## Direction, fixed before the numbers

The training side only shrinks, so chains move only leaked → clean. **`pm_leak` can only fall from 29 and
the clean group can only grow from 6.**

## Outcomes, fixed now

- **No flags flip.** `pocketminer_clean` stands at 6 chains and Phase 375's §7 gap is closed with a null
  result.
- **Some flip.** The clean group grows. I report the corrected counts and say plainly that Phase 277d's
  and Phase 311's `[clean]` PocketMiner rows cannot be recomputed from this machine — their residue
  predictions are off it — so what this phase delivers is the corrected *membership*, not corrected
  metrics. I will not estimate the metrics from the membership.
- Either way the corrected flags are published as `phase376/out/phase376_homology.json` and the stale
  `pm_leak` in `phase277c_homology.json` is marked superseded in place.

No widening of the identity threshold, no dropping of the coverage requirement. If the PocketMiner
sequences cannot be re-derived to match the stored flags, that is reported as the result.
