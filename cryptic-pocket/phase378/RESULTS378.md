# Phase 378 — the fixed analysis scripts, run in place. All three gates passed; the CLI was broken and a run caught it.

Pre-registered in `prereg378.md`, committed before the kernel was pushed. The kernel reconstructs the
directory layout `analyze277.py` and `analyze311.py` expect, embeds both scripts verbatim (base64, so
nothing is reformatted in transit), and invokes them as subprocesses with their real command lines.
**No scoring logic is reimplemented here.** The scripts are the thing under test; the kernel only reads
the files they write and compares them against the gate targets.

## 1. Gate A — legacy flags reproduce what was published

`analyze277.py <dump> legacy`, from its own per-seed csvs, against `phase277_analysis.txt` (tolerance
6e-5, the published precision):

| figure | got | published |
|---|---|---|
| pocketminer `[all]` | 34 / 1735 / 563, PR 0.8967901, ROC 0.9252064 | 0.8968 / 0.9252 |
| pocketminer `[clean]` | 6 / 365 / 104, PR 0.8869569, ROC 0.9198442 | 0.8870 / 0.9198 |
| csb_cryptic `[all]` | 98 / 21666 / 1523, PR 0.3633, ROC 0.8326, protein PR 0.4763, protein ROC 0.8249 | identical |
| csb_cryptic `[clean]` | 16 / 3143 / 270, PR 0.3105, ROC 0.7573, protein PR 0.3744, protein ROC 0.7403 | identical |

`analyze311.py <dump> <out> --flags legacy`, from its own output json, against **every field** of
`phase311_summary.json`'s six sections at tolerance 1e-6: `pocketminer_all`, `pocketminer_clean`,
`csb_cryptic_all`, `csb_cryptic_clean`, `cryptobench_strict`, `cryptobench_test`. All matched, including
`protein_roc_ens` 0.8481377 and 0.7529233 and the Phase 310 cross-check 0.9078605 / 0.4762146.

**So the join fix changed nothing it should not have changed.** Every published external figure in this
project reproduces from the edited scripts.

## 2. Gate B — corrected flags agree with Phase 377, to the last digit

The scripts and Phase 377's kernel are now two independently written implementations of the same scoring
on the same dumps. Tolerance was 1e-6; what came back was closer than that.

| | `analyze277.py auto` | Phase 377's kernel |
|---|---|---|
| pocketminer `[clean]` | **9** / 521 / 158, ROC 0.8906266345852077, PR 0.8498907349031074 | identical |
| csb_cryptic `[clean]` | 25 / 4821 / 379, ROC 0.7843873662176466, PR 0.3105027337453912 | identical |
| csb protein (per-seed) | ROC 0.7776657407296461, PR 0.3988940192457646 | 0.777665740729646 (1 ulp) |

| | `analyze311.py --flags auto` | Phase 377's kernel |
|---|---|---|
| `pocketminer_clean` | **9** proteins, ROC 0.8772099592007532, PR 0.8429871603305437, ens 0.8971126686891935 / 0.865406890281311 | identical |
| `csb_cryptic_clean` | 25 proteins, ROC 0.8010768224634366, PR 0.3297117384360324, ens 0.8183987340794693 / 0.35171525225557715 | identical |
| `csb_cryptic_clean.protein_roc_ens` | 0.7975342287043138 | identical |

Every figure agreed bit for bit except one protein-level mean, which differed by a single unit in the
last place — the two implementations reduce the per-chain AUCs in a different order, which is the only
place a reassociation can show up. So Phase 377's rescored figures are not an artifact of its own kernel.

The gate target for PocketMiner was deliberately the **9-chain** group, not 8: had the production
scripts returned 8, the key fix would not actually be in effect in them whatever the unit test said.
They returned 9, and `4apeA` is in the clean group.

## 3. Gate C — the join reports itself

All four runs printed the five normalised keys (`2ossA->2oss`, `3gz0A->3gz0`, `4apeA->4ape`,
`5uojA->5uoj`, `5zn5A->5zn5`) and reported no unmatched chain. `analyze311.py`'s output json carries the
provenance:

| run | `pm_leak` from | `csb_leak` from |
|---|---|---|
| legacy | `phase277/results/phase277c_homology.json` | `phase277/results/phase277c_homology.json` |
| auto | `phase376/out/phase376_homology.json` | `phase374/out/phase374_homology.json` |

and `_pm_keys_normalised` matches the expected five exactly in both.

## 4. Run 1 found a bug, and it was in the fix

`analyze311.py` takes an **optional** third positional (the Phase 310 dump) and tested for it with
`len(sys.argv) > 3`. Phase 377 added `--flags` as a trailing option pair, so `sys.argv[3]` became the
literal string `"--flags"` and the script tried to `torch.load("--flags")`:

```
File "/kaggle/working/cp/phase311/analyze311.py", line 54, in <module>
    B = torch.load(sys.argv[3], map_location="cpu", weights_only=False)["stack3"]["seeds"]
FileNotFoundError: [Errno 2] No such file or directory: '--flags'
```

The unit test exercised the join; nothing exercised the command line, because the script had never been
run since the edit. This is precisely what running in place is for, and it is the second time in two
phases that a gate caught a defect in my own code rather than in the repository's.

Parsing now lives in `homflags.split_flags_arg`, which strips the pair **before** any positional is read
and is therefore testable without a dump. `phase377/test_homflags.py` covers four argv shapes including
the one that broke, checks that `--flags` with no value raises rather than reading past the end, and
statically asserts that no `sys.argv[n]` read survives after the strip.

The kernel was also hardened: a script that fails now records a gate failure instead of aborting the
notebook, so one bad run cannot cost the other three. Run 1 lost two and a half runs to that.

## 5. What is now verified, and what is not

**Verified.** Both scripts run end to end against their own dumps. With legacy flags they reproduce every
published figure; with the authoritative flags they reproduce Phase 377's corrected figures to the last
digit; the key join resolves all five short-keyed chains and reports it; and the corrected PocketMiner
clean group is 9 chains in the production code path, not only in a unit test.

**Not verified.** `analyze311.py`'s optional Phase 310 comparison (`max |p| difference vs Phase 310 on
test`) was not exercised — `phase310_test_preds.pt` was not added as a kernel source, so the third
positional was never supplied in either run. That path is the one the CLI bug lived in. The argv shape is
unit-tested now, but the `torch.load` of a real Phase 310 dump has still not run since the edit.

## Files

`prereg378.md`, `build_nb378.py`, `push378.py`, `378/` (notebook and metadata),
`out/phase378_verify.json` (all three verdicts, every gate comparison, and the full stdout of all four
runs), `out/a311_legacy.json`, `out/a311_auto.json`, `out/a277_*_per_seed.csv`, `out/log.txt`.
