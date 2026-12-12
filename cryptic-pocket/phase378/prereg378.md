# Phase 378 pre-registration — run the fixed `analyze277.py` and `analyze311.py` in place

Written and committed before the kernel is pushed. Phase 377 fixed the homology-flag join in both
analysis scripts (`phase377/homflags.py`) but could not execute either script: both need prediction
dumps that are not on this machine. The join logic is unit-tested locally
(`phase377/test_homflags.py`); the scripts themselves are unrun since the edit. This phase runs them.

## What is being verified

Both scripts, unmodified from the committed versions, against their own frozen 8-seed dumps:

| script | dump | kernel source |
|---|---|---|
| `phase277/analyze277.py` | `phase277d_full_preds.pt` | `blackpearls1/phase277d-external-validation` |
| `phase311/analyze311.py` | `phase311_ext_preds.pt` | `blackpearls1/phase311-stack3-external` |

Each is run **twice**: once with `legacy` flags (the superseded Phase 277c file) and once with `auto`
(the authoritative Phase 374/376 files, which is now the default).

The kernel reconstructs the directory layout the scripts expect — `homflags.py` resolves the authoritative
flag files relative to its own grandparent, and both scripts insert `<root>/phase377` on `sys.path` — then
invokes them as subprocesses with their real command lines. **No scoring logic is reimplemented in the
kernel.** Phase 377 reimplemented it, which is why it could not catch an estimator mismatch until a gate
failed; here the scripts are the thing under test and the kernel only compares their output files.

## Gates

**Gate A — `legacy` reproduces what was published.** This is the verification the phase exists for. If a
script with the fixed join and legacy flags does not reproduce the published numbers, the fix changed
behaviour it should not have changed.

`analyze277.py --legacy`, from its own per-seed csvs:

| figure | target |
|---|---|
| pocketminer `[all]` | 34 proteins, 1735 res, 563 pos, PR 0.8968, ROC 0.9252 |
| pocketminer `[clean]` | 6 proteins, 365 res, 104 pos, PR 0.8870, ROC 0.9198 |
| csb_cryptic `[all]` | 98 proteins, 21666 res, 1523 pos, PR 0.3633, ROC 0.8326, protein PR 0.4763, protein ROC 0.8249 |
| csb_cryptic `[clean]` | 16 proteins, 3143 res, 270 pos, PR 0.3105, ROC 0.7573, protein PR 0.3744, protein ROC 0.7403 |

Targets transcribed from `phase277/results/phase277_analysis.txt`, which prints 4 decimals, so the
tolerance is 6e-5 — agreement to the published precision.

`analyze311.py --flags legacy`, from its own output json, against every field of
`phase311/phase311_summary.json`'s `pocketminer_all`, `pocketminer_clean`, `csb_cryptic_all`,
`csb_cryptic_clean`, `cryptobench_strict` and `cryptobench_test`. That file stores full precision, so the
tolerance is 1e-6.

**Gate B — `auto` reproduces Phase 377.** The scripts and Phase 377's kernel are now two independent
implementations of the same scoring on the same dumps, so they must agree. Tolerance 1e-6, against
`phase377/out/phase377_rescored.json`:

| | target |
|---|---|
| 277d pocketminer `[clean]` | 9 proteins, 521 res, 158 pos, ROC 0.8906266, PR 0.8498907 |
| 277d csb_cryptic `[clean]` | 25 proteins, 4821 res, 379 pos, ROC 0.7843874, PR 0.3105027, protein ROC 0.7776657, protein PR 0.3988940 |
| 311 pocketminer `_clean` | 9 proteins, ROC 0.8772100, PR 0.8429872, ens ROC 0.8971127, ens PR 0.8654069 |
| 311 csb_cryptic `_clean` | 25 proteins, ROC 0.8010768, PR 0.3297117, ens ROC 0.8183987, ens PR 0.3517153, protein ens ROC 0.7975342 |

Note that gate B's PocketMiner target is the **keyfix** group — 9 chains. If the fixed scripts return 8,
the join fix is not actually in effect in them, whatever the unit test says.

**Gate C — the join reports itself.** Both runs must print the 5 normalised PocketMiner keys
(`2ossA->2oss`, `3gz0A->3gz0`, `4apeA->4ape`, `5uojA->5uoj`, `5zn5A->5zn5`), report no unmatched chain,
and `analyze311.py`'s output json must carry `_flag_sources` naming Phase 374 for `csb_leak` and Phase 376
for `pm_leak` on the `auto` run and Phase 277c on the `legacy` run.

## Verdicts, fixed in advance

- **All three gates pass** → the fix is verified in place: the scripts reproduce every published figure
  under legacy flags, agree with Phase 377 under corrected flags, and the corrected PocketMiner clean
  group is 9 chains in the production code path, not only in the unit test.
- **Gate A fails** → the fix changed behaviour it should not have. Report which figure moved, and treat
  the edit as not yet trustworthy; do not report gate B's numbers as a cross-check of anything.
- **Gate B fails** → the scripts and Phase 377's kernel disagree. Neither is privileged by being
  published first; report both numbers and the difference, and do not pick a winner in this phase.
- **Gate C fails** → report it even if A and B pass, because a join that silently stops reporting is how
  the original defect survived.

## What this phase does not do

It does not change a model, a flag file, or any analysis. It does not re-screen homology. It will not
retrofit the corrected figures into `phase311_summary.json` or `phase277_analysis.txt` — those stay as the
record of what was published, with their correction blocks pointing here and to Phase 377.
