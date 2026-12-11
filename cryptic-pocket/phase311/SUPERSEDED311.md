# phase311_summary.json — superseded subset figures

`phase311_summary.json` reports four figures selected by homology flags that are now known to be wrong.
Both flag sets screened against 7,339 pool chains where the shipped checkpoints trained on 7,004; 335 of
those chains had already been removed by Phase 251 and no checkpoint ever saw them (Phase 374).

| key in the summary | as stored | corrected membership |
|---|---|---|
| `pocketminer_clean` | 6 proteins, 365 residues, 104 positive, `roc_seed_mean` 0.9469 | **9 chains** (Phase 376) |
| `csb_cryptic_clean` | 16 proteins, 3143 residues, 270 positive, `roc_seed_mean` 0.7730 | **25 chains** (Phase 374) |

`pocketminer_all`, `csb_cryptic_all`, `cryptobench_strict` and `cryptobench_test` use no homology flag and
are unaffected.

The two `_clean` entries are pooled over the residues of the wrong chain sets. They **cannot** be
recomputed from this machine: Phase 311's residue predictions are not here, and `analyze311.py` needs
them. They have deliberately **not** been estimated from the corrected membership. Treat both as
superseded until a scoring run replaces them.

Authoritative flags: `phase374/out/phase374_homology.json` (benchmark and CryptoBench test),
`phase376/out/phase376_homology.json` (PocketMiner). See `phase375/RESULTS375.md` §7 and
`phase376/RESULTS376.md`.
