# Phase 377 — the clean figures rescored. PocketMiner's generalisation number falls 7 points and lands below its own all-chain figure.

Pre-registered in `prereg377.md`. **All eight gates passed on run 2.** No model was run and nothing was
refitted: both prediction dumps are frozen 8-seed sets, scored with `analyze277.py`'s and
`analyze311.py`'s own rules.

## 1. PocketMiner — the project's best external number does not hold up

| | published `[clean]` (6) | flags fixed (8) | **flags + key join fixed (9)** | `[all]` (34) | leaked (26) |
|---|---|---|---|---|---|
| Phase 277d, pooled ROC | 0.9198 ± 0.027 | 0.8673 ± 0.049 | **0.8906 ± 0.044** | 0.9252 | 0.9390 |
| Phase 277d, pooled PR | 0.8870 ± 0.057 | 0.8616 | **0.8499** | 0.8968 | 0.9097 |
| **Phase 311 stack3, pooled ROC** | **0.9469** | 0.8466 | **0.8772** | 0.9261 | 0.9465 |
| Phase 311 stack3, pooled PR | 0.9143 | 0.8510 | **0.8430** | 0.9030 | 0.9218 |

The final model's homology-clean PocketMiner ROC is **0.8772, not 0.9469** — a fall of 7 points that puts
it **below** the all-chain figure of 0.9261 rather than 2 points above it. On PR the clean figure is
0.8430 against 0.9030 all-chain. The leaked 26 chains score 0.9465, essentially the published "clean"
number.

So the shape of the claim inverts. As published, PocketMiner looked like evidence that the model
generalises to homolog-free cryptic sites *better* than to the benchmark average. Rescored, it is
evidence that the all-chain figure was held up by chains with training homologs.

**A composition caveat that matters.** The ninth chain recovered by the key fix, `4apeA`, contributes 102
evaluated residues and **zero positives** (positives stay at 158 while residues go 419 → 521). So the ROC
rise from 0.8673 to 0.8906 comes from added easy negatives, not from new positive-site evidence, and PR
*falls* across the same change, 0.8616 → 0.8499. The 9-chain figures are the correct membership and the
ones to quote, but a reader should know that one of the nine carries no positive label.

## 2. The benchmark cryptic set moves the other way

| | published `[clean]` (16) | **corrected (25)** | `[all]` (98) | leaked (73) |
|---|---|---|---|---|
| Phase 277d pooled ROC | 0.7573 ± 0.026 | **0.7844 ± 0.023** | 0.8326 | 0.8467 |
| Phase 277d protein ROC (per-seed) | 0.7403 | **0.7777** | 0.8249 | 0.8411 |
| Phase 277d protein PR (per-seed) | 0.3744 | **0.3989** | 0.4763 | 0.5028 |
| Phase 311 pooled ROC | 0.7730 | **0.8011** | 0.8484 | 0.8630 |
| Phase 311 protein ROC (ensemble) | 0.7529 | **0.7975** | 0.8481 | 0.8655 |

Every clean figure rises by 2.5–4.5 points, and the clean-minus-all gap narrows correspondingly. The
Phase 277d protein ROC of **0.7777 reproduces Phase 375's CSV-derived value exactly** — two independent
routes to the same number, one from the per-seed csv on this machine and one from the residue predictions
on Kaggle.

## 3. Two splits the repository never had

Phase 311's `cryptobench_strict` and `cryptobench_test` had never been split by homology at all.

| | all | **clean** | leaked |
|---|---|---|---|
| strict cryptic, ensemble ROC | 0.7489 (16) | **0.7372 (12)** | 0.7685 (4) |
| CryptoBench test, ensemble ROC | 0.9079 (182) | **0.9120 (156)** | 0.8838 (26) |

Two things worth noting. On the strict cryptic chains there is **no homology advantage** — clean 0.7372
against leaked 0.7685, and with 4 chains on one side nothing is resolvable, but the direction matches
Phase 374 §5, which found the homology effect vanishes inside the CryptoBench cohort. And on the full
test set the clean chains score **higher** than the leaked ones, 0.9120 against 0.8838. Homology is not
buying performance on CryptoBench test; it is only buying it on the benchmark cryptic set.

## 4. Two bugs, one mine and one the repository's

**Mine, caught by gate 2 on run 1.** Phase 277d's protein-level figure is the mean over seeds of the mean
over chains of per-chain AUC; I computed it on the ensemble probability. The gate failed at 0.8511 against
the published 0.8249 and I rebuilt. Phase 311 genuinely uses the ensemble estimator (`protein_roc_ens`),
which passed. The two differ by about 0.026 on the same predictions, so run 2 computes and gates both and
the tables above label which is which.

**The repository's, found by inspecting the join rather than by a gate.** `pm_leak` keys 6 of its 35
chains with no chain letter — `1btp`, `2oss`, `3gz0`, `4ape`, `5uoj`, `5zn5` — because PocketMiner's own
`test_apo_ids_with_chainids.npy` omits it, while the prediction dumps key them `2ossA`, `4apeA` and so on.
Both `analyze277.py` and `analyze311.py` join with `.get(key, True)`, so **5 of the 34 usable chains never
matched and fell through to the default.**

**The bug was latent, and I overstated it in the first version of this section.** Under the superseded
Phase 277c flags all 6 short-keyed chains were flagged leaked, so the default agreed with the flag and the
clean set was the same either way — **no published number was wrong because of the join.** It becomes
consequential only after Phase 376, when `4ape` comes out clean and the broken join silently drops it.
That is why the corrected figure is on 9 chains and not 8, and `phase377/test_homflags.py` checks both
halves of this: 6 clean under legacy flags with either join, and 8 against 9 under the corrected ones.

A default of `True` on a failed join is still the wrong default — it makes a missing flag and a positive
flag indistinguishable, so a join that stops working looks like a dataset that got more leaked.

**This also answers the question Phase 376 §3 left open.** `1btp` is the unusable 35th chain — absent from
both dumps — so the corrected clean population is **9, definitively, not "8 or 9"**.

## 5. Where the generalisation argument stands

| external claim | as published | rescored |
|---|---|---|
| PocketMiner, homolog-free (final model) | 0.9469, above all-chain | **0.8772, below all-chain 0.9261** |
| benchmark cryptic, homolog-free (final model) | 0.7730 pooled / 0.7529 protein | **0.8011 / 0.7975** |
| CryptoBench strict cryptic, homolog-free | never computed | **0.7372** (12 chains) |
| CryptoBench test, homolog-free | never computed | **0.9120** (156 chains) |

The honest summary: **on the one external benchmark where homology-clean performance was the headline, it
was overstated by 7 points and in the wrong direction; on the other, it was understated by 3.** Both were
wrong for the same reason, and the net effect on the project's generalisation case is negative, because
PocketMiner's 0.9469 was the strongest single number in it.

## 6. The join, fixed

`phase377/homflags.py` replaces the one-line join in both scripts. It resolves the key explicitly —
exact match first, then the 4-character PDB id for the chain-letterless PocketMiner keys — **raises** on
a chain with no flag instead of calling it leaked, refuses to guess when a key matches more than one
flag, and reports every normalised match so a run says out loud what it joined. `strict=False` restores
the old default, for deliberately reproducing published numbers.

It also fixes the flag source. Both scripts read the superseded Phase 277c file by path; they now default
to the authoritative set — `csb_leak` and `cbtest_leak` from Phase 374, `pm_leak` from Phase 376 — with
`legacy` as an explicit option, and they record the provenance of every flag set in their output.

`phase377/test_homflags.py` tests the fix without needing either prediction dump, by replaying the 34
PocketMiner keys Phase 377 observed. All checks pass: identical clean sets under legacy flags, 8 against
9 under corrected flags with `4apeA` as the single recovered chain, a raise on an unflagged key, and
`strict=False` still defaulting to leaked.

`analyze277.py` also now prints a warning about `4apeA` carrying no positive label, since that chain
moves pooled ROC and PR in opposite directions.

> **Verified in place, Phase 378.** Neither script could be executed here — both need their dumps — so
> Phase 378 ran them on Kaggle. All three of its gates passed: with `legacy` flags both scripts reproduce
> every published figure, with `auto` they reproduce this phase's corrected figures **to the last digit**
> (one protein-level mean differs by 1 ulp, from a different reduction order), and the PocketMiner clean
> group is 9 chains in the production code path. That run also caught a bug in this fix: adding `--flags`
> as a trailing option pair made `analyze311.py` read it as its optional third positional and
> `torch.load("--flags")`. Parsing moved into `homflags.split_flags_arg` with a regression test. See
> `phase378/RESULTS378.md`.

## 7. Limits

- 9 chains and 521 residues on the PocketMiner clean side, one of them without a positive label. No
  interval is quoted because the published figures were never bootstrapped over chains either, and a
  9-chain interval would swamp every comparison above; the per-seed standard deviations are reported
  instead, as the source phases reported them.
- The 4 leaked strict cryptic chains make that split descriptive only.
- These are frozen predictions from two specific runs. Nothing here re-trains or changes a model.
- `analyze277.py` and `analyze311.py` still contain the `.get(key, True)` join. They are left as the
  record of what was published; the corrected figures live here and in `out/phase377_rescored.json`.

## Files

`prereg377.md`, `build_nb377.py`, `push377.py`, `377/` (notebook and metadata),
`out/phase377_rescored.json` (every figure, all four groups, both protein estimators, all gates),
`out/log.txt`. Amended in place: `phase277/results/phase277_analysis.txt`,
`phase311/SUPERSEDED311.md`, `phase375/RESULTS375.md`, `phase376/RESULTS376.md`.
