# Phase 376 — the last stale flag set, corrected. PocketMiner's clean group is 9 chains, not 6.

Pre-registered in `prereg376.md` before the kernel ran. **All three gates passed.** This closes the gap
Phase 375 §7 could not: `pm_leak` was the only flag set in the repository still carrying the 7,339-chain
pool error.

## 1. The gates

```
POOL7004 7004 + EXTRA335 335 = 7339 (Phase 277c screened 7339)      GATE 1 PASSED
PocketMiner test sequences: 35   keys missing: []   keys extra: []
GATE 2, reading (a) against the stored Phase 277c flags:
  PocketMiner: 29/35 leaked (stored: 29/35), mismatching chains: 0
  benchmark:   82/98 leaked (stored: 82/98), mismatching chains: 0        GATE 2 PASSED
GATE 3, reading (b) against Phase 374's corrected benchmark flags:
  benchmark:   73/98 leaked (Phase 374: 73/98), mismatching chains: 0     GATE 3 PASSED
```

Gate 2 is the one that mattered. Those 35 sequences are re-derived over the network from a third-party
repository, so a drift in the derivation would have shown up as a `pm_leak` mismatch and nowhere else. It
reproduced chain for chain, which also means the Phase 277a/277c PocketMiner parse is still reproducible
today. Gate 3 is a cross-kernel check: a second, independently built clustering returns Phase 374's
corrected benchmark flags exactly.

## 2. The answer

| | Phase 277c | **corrected** |
|---|---|---|
| PocketMiner leaked | 29 / 35 | **26 / 35** |
| PocketMiner clean | 6 | **9** |

Three chains flip: **`2zkuB`, `4ape`, `4v38A`**. Each was leaked solely on a witness among the 335 chains
Phase 251 removed; under the corrected screen they have no training-side witness at all.

The corrected clean group is `1kx9B`, `2fd7A`, `2zkuB`, `3nx1A`, `3ugkA`, `4ape`, `4i92A`, `4tqlA`,
`4v38A`. Of the 26 still leaked, 14 have a CryptoBench-**train** witness, so they would be leaked against
the fine-tuning set whatever the pretraining pool contained.

This is the smallest correction of the four: 3 of 29 flags, against 23 of 49 on CryptoBench test and 9 of
82 on the benchmark set. The PocketMiner queries happen to be less similar to the COACH420-homologous
chains Phase 251 removed.

## 3. What this does and does not deliver

**Delivers:** corrected membership, published as `phase376/out/phase376_homology.json`.

**Does not deliver, as pre-registered:** corrected metrics. Phase 277d reports `pocketminer [clean] 6
proteins, 365 residues, 104 positive, pooled PR-AUC 0.8870 ± 0.0528, ROC-AUC 0.9198 ± 0.0254` and Phase
311 reports `pocketminer_clean roc_seed_mean 0.9469`; both are pooled over the residues of those 6 chains
and recomputing them on 9 needs Phase 277d's and Phase 311's residue predictions, which are not on this
machine. **I am not estimating them from the membership.** Both `[clean]` PocketMiner rows should be read
as "6 of 35, selected by a superseded screen" until a scoring run replaces them.

**One ambiguity a future recompute must resolve.** Phase 277d evaluated **34 usable of 35** PocketMiner
chains and its `[clean]` row has 6 proteins, so all 6 old-clean chains were usable. Whether the one
unusable chain is among the 3 newly clean is not determinable from local artifacts, so the corrected
metric population is **8 or 9**, not certainly 9. Whoever reruns the scoring should check that first.

> **Resolved, Phase 377: it is 9.** `1btp` is the unusable 35th chain and is absent from both prediction
> dumps; all 3 newly clean chains are present. That phase also found a second defect this one missed:
> `pm_leak` keys 6 of its 35 chains with no chain letter, and both analysis scripts join with
> `.get(key, True)`, so 5 of the 34 usable chains never matched and were counted as leaked. `4ape` — one
> of the 3 flipped here — is among them, so the key bug alone cost one chain from the clean group.
> Rescored, PocketMiner's homology-clean ROC is **0.8772 on 9 chains**, down from the published 0.9469 on
> 6 and below its own all-chain figure. See `phase377/RESULTS377.md`.

## 4. Where the flag audit now stands

Every flag set in the repository has been re-screened against the pool the training log records:

| flag set | chains | Phase 277c/372 | **corrected** | flipped | authority |
|---|---|---|---|---|---|
| benchmark cryptic (`csb_leak`) | 98 | 82 leaked | **73** | 9 | Phase 374 |
| CryptoBench test (`cbtest_leak`) | 182 | 49 leaked | **26** | 23 | Phase 374 |
| PocketMiner (`pm_leak`) | 35 | 29 leaked | **26** | 3 | this phase |

`phase277/results/phase277c_homology.json` is superseded in full: both of its keys. The authoritative
flags are `phase374/out/phase374_homology.json` for the first two and `phase376/out/phase376_homology.json`
for the third, with `phase375/corrected_clean_flags.json` as the per-row sidecar for
`p326_rows.json`/`p327b.json`.

**35 of the 166 leak calls in this repository — 21% — were false positives**, all from one line that read
the raw Phase 96 blob instead of the Phase 251 list.

## 5. What remains open, and it is not a flag problem any more

- **Three published `[clean]` figures cannot be recomputed locally**: Phase 277d's pooled csb row (16
  chains), Phase 277d's pooled PocketMiner row (6 chains), and Phase 311's `csb_cryptic_clean` and
  `pocketminer_clean`. All four need a scoring run against the corrected membership, not another screen.
- **The binding constraint is unchanged and is not about homology bookkeeping**: 37 homology-clean cryptic
  chains, a top-3 interval of ±0.16, and no way to narrow it except more clean cryptic chains.

## Files

`prereg376.md`, `build_nb376.py`, `push376.py`, `376/` (notebook and metadata),
`out/phase376_homology.json` (corrected `pm_leak`, both readings, witnesses, all three gates),
`out/log.txt`.
