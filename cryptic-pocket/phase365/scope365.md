# Phase 365 — pre-registration: measure the design effect, do not choose it

Date 2026-12-09. Written before any bootstrap was run.

## Why

The SOTA verification report deflates every margin ECLIPSE holds by scaling the pooled standard
error by sqrt(design effect), and states plainly that **"the DE range is reasoned, not cited"** —
the clustered-metrics methodology paper (arXiv:2606.03656) could not be retrieved. The whole
conclusion that the lead is indefensible rests on a table running DE from 1 to 50, with the
narrative settling on DE ≈ 10 from an assumed intra-chain correlation of ICC = 0.03.

The report also names the correct fix: **"the right headline interval is a chain-level bootstrap
(resample chains, recompute pooled AUC, take 2.5/97.5 percentiles), which absorbs the design effect
instead of guessing it."** It assumed this needed the blocked Kaggle artifact
`phase322e_all_preds.pt`. It does not. Five 8-seed prediction sets on the identical 182-chain
CryptoBench test split are on disk, and the official union-of-pockets labels are rebuildable from
`cryptobench_dataset.json` and `site/coords.json` by the exact routine in `pocket_level/common.py`.

A design effect is a property of the clustering structure of the data and of how far a model's
errors are correlated within a chain. It is not a property of one checkpoint. Measuring it on
these runs estimates it for this benchmark.

## What is measured

For every on-disk 8-seed prediction set, on the 182 test chains under official union labels:

1. Pooled ROC-AUC and PR-AUC.
2. **Residue bootstrap** SE (resample 54,992 residues with replacement) — the naive interval.
3. **Chain bootstrap** SE (resample 182 chains with replacement, carry all their residues) — the
   honest interval.
4. Hanley–McNeil analytic SE, the quantity the report deflates.
5. **DE = (SE_chain / SE_HM)^2**, and the implied ICC by inverting DE = 1 + (m̄ − 1)·ICC.
6. Between-chain SD of per-chain AUC, for the report's independent macro route.

## Discipline

- **Every** prediction set on disk is reported, in a fixed order, with the full spread. The DE is
  whatever the spread says. I am not permitted to report the set that gives the smallest DE, or to
  drop a set after seeing its number.
- These are not the final 0.914 checkpoint, which is blocked. Whatever DE comes out is reported as
  an estimate from sibling runs on the same split and the same labels, and the headline claim is
  about the **benchmark's clustering structure**, not about the final model's exact interval.
- 4,000 bootstrap replicates, seeds 365/1365/2365; a DE is only stated if all three seeds agree to
  within 0.5.
- The margins are the report's own: +0.008 and +0.011 vs PAM, +0.020 vs Seq2Pocket, +0.022 vs
  Crypsis. No margin is re-derived here, and none is adjusted after seeing the SE.
- Competitor per-residue scores are not published, so no paired test is possible. SE_diff uses the
  unpaired sqrt(2)·SE assumption, which is **conservative** — pairing can only shrink it.

## What would change the conclusion

If the measured DE is materially below 10, the report's central deflation is too harsh and the
margins are better supported than it claims. If it is at or above 10, the report stands and the
margin is genuinely unrecoverable by statistics alone. Either result is reported as found.
