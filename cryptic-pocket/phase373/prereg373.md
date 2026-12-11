# Phase 373 — pre-registration

Re-check the "test other" 166-chain instrument on its homology-clean subset, the way Phase 371 re-checked
the strict 114. Written and committed before any clean-group performance number was computed.

## Why

Phase 372 screened all 182 CryptoBench **test** chains against the training side (CryptoBench train 700 +
the Phase 266a pool) with the project's standard criterion — mmseqs2 `easy-cluster --min-seq-id 0.30 -c 0.8
--cov-mode 1`, a chain leaked if its cluster holds any training-side member. 49 of 182 are leaked. 6 of
those are in the strict 16 and were handled in Phase 372; the other **43 are in the "test other" 166**.

That instrument is the project's general-difficulty comparator. Phases 360 and 361 rest on it directly:
they argue that an external method reporting on the full CryptoBench test set must be compared against
*test other* (0.572 top-1 / 0.777 top-3), not against the strict 114. If a quarter of that comparator is
leaked, the bar those phases set is too high, and in the direction that flatters this project.

## The split

From `phase372/out/phase372_homology.json`, key `cbtest_leak`, which covers all 166 keys of
`p327b.json` group `test other` with no misses. **123 clean, 43 leaked.** Fixed before any metric is read;
the script aborts rather than report if the split is not 123/43.

Of the 43 leaked, 14 have a CryptoBench-**train** witness and 29 are POOL-only. The pool caveat from
Phase 372 therefore bites harder here than on the strict 16: both Phase 277c and Phase 372 screen against
7,339 pool chains while `phase266b-pretrain-3b-clean.log` records training on 7,004, so up to 335 chains'
worth of flags may be false positives, and 29 of 43 rest on a POOL witness alone. False positives put clean
chains in the leaked group, which dilutes it and makes any measured homology effect **conservative**.

## Power, stated before the numbers

n = 123 clean is the largest clean group this project has had. A proportion near 0.78 carries a 95% interval
of roughly ±0.073 at that size, so the clean **level** will be well determined. The **difference** is still
limited by the 43: half-width of about ±0.14 for a proportion difference. So this phase can establish where
the clean level sits but mostly cannot establish a difference. "Not established" below means underpowered,
never "no effect".

## Conclusions re-checked

| | conclusion, as published on the 166 | per-chain source |
|---|---|---|
| T1 | top-3 success @ DCC ≤ 8 Å = 0.777 | `phase327/p327b.json` |
| T2 | top-1 success = 0.572 | `phase327/p327b.json` |
| T3 | Phase 327 guard: mean top-3 pocket size ≤ 25 and pooled top-3 site precision ≥ 0.8 × p20 | `p327b.json` + `p326_rows.json` |
| T4 | per-protein residue AUC = 0.894 | `phase326/p326_rows.json` |
| T5 | margin over apo P2Rank residue AUC, paired within chain | `phase326/p326_rows.json` |
| T6 | hit@20 | `phase326/p326_rows.json` |
| T7 | top-20 residue precision p20 | `phase326/p326_rows.json` |
| T8 | Phase 335 headroom classes 0.777 hit / 0.090 near / 0.133 far, oracle top-3 0.861 | `phase335/phase335_precheck.json` |
| T9 | Phase 350 gate 0a: ENM openness anti-correlated with model probability | `phase350/phase350_gate0a.json` (164 of 166 scored) |
| T10 | the Phase 360/361 comparator claim: the cryptic chains are harder than the general test set | both, clean chains only |

T10 is the new one. Phases 360/361 take the strict-vs-test-other gap as a fact about crypticity. Phase 370
showed one cohort gap to be homology instead. This compares the **clean 123** against Phase 372's **clean 26**
strict chains, so that both sides of the gap are screened the same way.

## Verdicts, fixed now

Per conclusion, identical to Phase 371:

- **leakage-driven** — the clean-minus-leaked interval excludes 0 *and* the clean level falls outside the
  published 166-chain interval.
- **survives** — the clean level falls inside the published 166-chain interval and the difference interval
  contains 0 with half-width < 0.10.
- **not established** — the difference interval contains 0 with half-width ≥ 0.10.

For T3 and T9, which are pass/fail premises rather than levels, the verdict is whether the premise holds in
each group separately.

For T10: **gap survives** if the clean-123-minus-clean-26 interval excludes 0; **gap not established**
otherwise. At 123 vs 26 the half-width is about ±0.20, so a null here is weak.

Bootstrap: 10,000 chain resamples, seed 0, groups resampled independently for a difference, paired within
chain for anything of the form model-minus-P2Rank.

## What this phase will not do

It fits nothing and re-runs no model; every number comes from per-chain outputs already in the repo. It does
not touch the 760 CV chains, which are CryptoBench *train* and so leaked against the fine-tuning set by
definition — only a pool-only screen would mean anything there, and that is a separate question.

Phase 342's retrieval-alone AUC (0.806 on test other, 0.717 on strict) is the most homology-dependent number
in the repo, since it *is* a homology lookup, but only its aggregates were kept — the per-chain values were
scored on Kaggle and are not on this machine. Out of scope here, and noted as such rather than guessed at.

## If it goes against the project

Phases 360/361 are restated with the clean comparator, whichever way that moves the external comparison,
including if it makes the external method look better. No widening of the identity threshold, no dropping of
the coverage requirement, no quiet switch to the all-166 figure for the headline.
