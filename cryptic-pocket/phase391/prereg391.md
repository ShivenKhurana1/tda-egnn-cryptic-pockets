# Phase 391 pre-registration — the Phase 236/246/247 figures on a verified-clean benchmark

Committed before any screen result or rescored figure exists.

## 0. What is different about this line, stated first

Phase 390 corrected the Phases 86/253/254 COACH420 figures, which were scored on the **full,
unscreened** 420-structure benchmark. The Phases 236/246/247 figures are not like that: Phase 15
**already screened the benchmark side** against the 2,055-chain pool, at the identical mmseqs
settings (`archived scripts/phase15_localized_sota_validation.ipynb` cell 20), and only the
survivors were scored.

So "rescore on the clean subset" has content here **only if that screen left residuals.** Testing
that is cheap and needs no GPU. It is the decisive step and it runs first in the same kernel.

Exact denominators, recovered from the published per-seed rates (the smallest denominator
consistent with every value, verified for all three phases):

| | structures scored |
|---|---|
| COACH420 | **174** of 420 (41.4%) |
| HOLO4K | **968** of 4,009 (24.1%) |
| pooled | **1,142** |

All three summaries report `n_structures` **1,149**, seven more than the 1,142 the rates are
actually over. That gap is noted here as a bookkeeping discrepancy to resolve, not a finding.

## 1. What can and cannot be rescored, established before the run

- **Phase 236: exactly.** It saves its 32 checkpoints (`WORK/cache/loc236_{arm}_seed{seed}.pt`),
  and **Phase 237 already reloads them with no retraining** and rescores on the identical
  benchmark. Inference was 6.1 min for 8 seeds × 4 arms × 1,149 structures. So Phase 236 can be
  re-scored and **gated against its published figures**.
> **CORRECTION (Phase 392): this is false — Phases 246 and 247 DO save their 32 checkpoints.**
> `build_nb_loc_scale.py` line 58 splices Phase 236's training cell and rewrites only the filename:
> `s236(12).replace("loc236_{arm...}_seed{seed}", f"loc{PHASE}_...")`. The generated notebooks each
> carry `torch.save(m.state_dict(), WORK/f"cache/loc246_...pt")` and `...loc247_...pt` in cell 12.
> My `grep torch.save phase246/build_nb_loc_scale.py` came back empty because the save line lives in
> Phase 236's notebook, never as a literal in the builder. So both phases can be rescored exactly,
> gated, in about six minutes each — no retraining, and no ungateable comparison.

- ~~**Phases 246 and 247: not exactly.**~~ `grep torch.save phase246/build_nb_loc_scale.py` is empty —
  neither phase saved a checkpoint. Rescoring them means retraining 32 models each; each kernel
  ran 103 and 120 minutes end to end, so about 3.7 GPU-hours, and **a retrain could not be gated**
  against the published numbers, because cuDNN nondeterminism would stop it reproducing them. A
  leakage effect would then be inseparable from a training-run difference. This phase therefore
  does not retrain them, and says so rather than reporting an ungated figure.
- **What covers all three anyway:** the benchmark set and the training pool are identical across
  236/246/247 — same 1,142 structures, same 2,055 chains — so **one screen serves all three.** If
  it finds no residual, their figures are already clean and need no rescore. If it finds
  residuals, the affected structures are the same for all three, and Phase 236's rescore measures
  the effect at the base scale.
- Their COACH420-only and HOLO4K-only figures are **already published** in
  `per_seed_by_benchmark`, so that breakdown needs no run at all.

## 2. Design

One kernel, Phase 237's exact six sources.

**Arm A — the screen.** Cluster the 2,055 training chains together with the benchmark chains that
were actually scored, at `--min-seq-id 0.30 -c 0.8 --cov-mode 1`, and flag a benchmark chain
leaked if its cluster holds a training chain. Then **iterate on the benchmark side to a fixpoint**:
drop the leaked queries, re-cluster, repeat until a round finds none. Phase 387 showed
`easy-cluster` membership is not invariant to the input set, so a single pass is not a fixpoint
even on the query side.

**Arm B — the rescore.** Load the 32 Phase 236 checkpoints, re-score with Phase 236's own scoring
code, gate against the published figures, then split by Arm A's flags.

## 3. Gates

- **G1** — Arm B reproduces Phase 236's published figures: all 32 per-seed pooled DCC values, all
  4 ensemble rates, and all 8 per-benchmark arrays (4 arms × 2 benchmarks × 8 seeds) at 1e-9,
  against full stored precision read from `phase236_summary.json`.
- **G2** — the scored set is 174 COACH420 + 968 HOLO4K = 1,142, matching the recovered
  denominators, and the `n_structures` 1,149 discrepancy is accounted for explicitly (which 7, and
  why they carry no rate).
- **G3** — the training pool is 2,055 chains, matching `n_train_chains`.
- **G4** — the sequence join: every scored benchmark chain resolves to a sequence and every
  training chain to a sequence, with 0 unresolved. No chain is silently dropped or defaulted.

A gate failure is reported as a failure and no rescored figure is adopted on a failed G1–G3.

## 4. Verdicts

- **V1** — did Phase 15's single-pass benchmark-side screen leave residuals? Count at round 1, and
  the fixpoint after iterating.
- **V2** — if residuals exist, Phase 236's four arms and the five contrasts on the
  residual-free subset, beside the published values; if none, V2 records that the published
  figures already stand on a verified-clean benchmark.
- **V3** — the same split by benchmark, COACH420 and HOLO4K separately, since the two differ
  sharply in how much of the original set survived (41.4% vs 24.1%).
- **V4** — residual-leaked versus clean, per arm, as Phase 390's V4 did, if the residual count
  supports it. Reported as underpowered below ~30 structures.

## 5. The expectation I am held to

**I expect few or no residuals.** Phase 15 used the right criterion against what appears to be the
right pool, and the direction of exposure is weaker than Phase 387's: removing *queries* does not
change which training chains exist, so no query can newly acquire a training homolog — only its
cluster assignment can shift. A large residual count would make me suspect the pool Phase 15
screened differs from the 2,055 chains Phase 236 trains on, and the kernel prints both counts so
that can be read directly.

If residuals are nil, the honest answer to "rescore 236/246/247" is that they were already scored
on a clean benchmark and the published figures stand — with the per-benchmark split, which is what
Phase 390 produced for the other line, already in the summaries.

## 6. Limits

- This does not address Phase 24's objection, which is the opposite complaint: filtering the
  *benchmark* side yields "an easier, non-comparable subset" (Phase 24's own header), and these
  figures are on that subset. Scoring the full benchmark with a training-side-screened pool is a
  retrain, not a rescore, and is out of scope.
- A residual-free result means clean under this criterion and this pool, not that the model never
  saw a relative — 30% identity over 80% coverage is a threshold, not a guarantee.
- DCC here is 4 Å to a ligand centre of mass, as in Phase 390; not comparable to the cryptic
  instrument's 8 Å top-3.
