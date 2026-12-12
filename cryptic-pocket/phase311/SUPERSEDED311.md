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

## Rescored (Phase 377)

The scoring run has been done, on Kaggle against `phase311_ext_preds.pt`. All gates passed: every `_all`
row and both old `_clean` rows reproduce from the dump.

| key | as stored | **rescored** |
|---|---|---|
| `pocketminer_clean` | 6 chains, `roc_seed_mean` 0.9469, `pr_seed_mean` 0.9143, `roc_ens` 0.9692 | **9 chains, 0.8772 / 0.8430 / 0.8971** |
| `csb_cryptic_clean` | 16 chains, 0.7730 / 0.3246 / 0.7898, `protein_roc_ens` 0.7529 | **25 chains, 0.8011 / 0.3297 / 0.8184, protein 0.7975** |

`pocketminer_clean` falls 7 points and now sits **below** `pocketminer_all` (0.9261) rather than above it.
`csb_cryptic_clean` rises by about 3 points.

Two splits this file never had, now computed from the same dump:

| | all | clean | leaked |
|---|---|---|---|
| `cryptobench_strict`, `roc_ens` | 0.7489 (16) | **0.7372 (12)** | 0.7685 (4) |
| `cryptobench_test`, `roc_ens` | 0.9079 (182) | **0.9120 (156)** | 0.8838 (26) |

A second defect, beyond the flags: `analyze311.py` joined PocketMiner flags with
`not hom["pm_leak"].get(k[0] + k[1], True)`, and 6 of the 35 `pm_leak` keys carry no chain letter, so 5
of the 34 usable chains never matched and fell through to the default. That bug was **latent** under the
Phase 277c flags — all 6 were flagged leaked, so the default agreed and the figures stored here are not
wrong because of it — and bites only after Phase 376, when `4apeA` comes out clean. It is why the
rescored figure is on 9 chains. Note that `4apeA` contributes 102 evaluated residues and zero positives.

**Fixed:** `analyze311.py` now joins through `phase377/homflags.py`, which resolves keys explicitly,
raises on an unflagged chain rather than calling it leaked, and defaults to the authoritative flags. It
records flag provenance and any normalised keys in its own output, so rerunning it will not silently
reproduce the stale figures above.

**Verified in place (Phase 378).** The fixed script was run against `phase311_ext_preds.pt` on Kaggle.
With `--flags legacy` it reproduces **every field** of all six sections of `phase311_summary.json` at
1e-6, including `protein_roc_ens` and the Phase 310 cross-check; with `--flags auto` it reproduces Phase
377's corrected figures to the last digit, with the PocketMiner clean group at 9 chains. That run also
caught a bug in the fix itself: `--flags` was being read as the optional third positional and passed to
`torch.load`. Now parsed by `homflags.split_flags_arg`, with a regression test.

One path is still unexercised: the optional Phase 310 comparison (`max |p| difference vs Phase 310 on
test`) was not run, because `phase310_test_preds.pt` was not supplied in either run — and that is the
positional the CLI bug lived in. See `phase378/RESULTS378.md` section 5.

Authoritative flags: `phase374/out/phase374_homology.json` (benchmark and CryptoBench test),
`phase376/out/phase376_homology.json` (PocketMiner). See `phase375/RESULTS375.md` §7 and
`phase376/RESULTS376.md`.
