# Phase 394 pre-registration — retrain on the Phase 386 pool, so the cryptic eval set is 114 not 37

Committed before any model is trained.

## 1. Why this, and why it is different from the last twenty phases

Every phase since 371 has made the *measurement* more honest without adding information. The binding
constraint has not moved: **37 homology-clean cryptic chains, top-3 0.622 with a half-width of
±0.16**, an MDE of ±0.19. Four nulls and three bounded physical descriptions were all judged against
that. This phase is the only available move that enlarges the evidence rather than re-reading it.

`phase386/out/phase386_pool_exclusions.json` is iterated to a fixpoint and carries
`verified_zero_leaked: {csb98: 0, cb16: 0}` — a re-clustering of the reduced pool finds no homolog of
any of the 114. Applying it:

| | before | drop | after |
|---|---|---|---|
| pretraining pool | 7,004 | 77 | **6,927** |
| CryptoBench-train finetune set | 700 | 27 | **673** |

If the retrained model is scored on all 114, the clean cryptic set goes **37 → 114** and the expected
half-width from ±0.16 to about ±0.09.

## 2. Cost — corrected downward before committing

I told the user 5–6 GPU-hours. Reading the logs first: Phase 266b's 8-seed 3B pretrain was **60.6
min**, and stack3's *test* protocol (train per seed on CryptoBench train, early-stop on the 60 val
chains) was **6.9 min for 8 seeds** in Phase 321c — the 25–45 min figures elsewhere are 4-fold CV,
which this does not need. So the real cost is **about 1.5–2 GPU-hours**, in two sequential kernels.
Stating it now so the estimate is on record before the result.

## 3. Design — two kernels, each its own phase's notebook with the training list changed

- **Kernel A (394a)** — `build_nb266b.py`'s notebook, with the Phase 386 pool drop applied **on top
  of** the Phase 266a drop it already applies at its own line 62. Same recipe otherwise: Phase 96 3B
  blob, Phase 251 centres, 92/8 split at `RandomState(42)`, λ 0.1, 40 epochs, patience 8, batch 16,
  8 seeds, the 51-wide side channel with geometry zeroed.
- **Kernel B (394b)** — `build_nb322e.py`'s notebook, with Kernel A's checkpoints in place of
  `phase266b-pretrain-3b-clean`, and the Phase 386 finetune drop applied to the CryptoBench training
  split. It emits a dump in the shape `phase327/records327.py` consumes, so the pocket instrument is
  rebuilt locally by the existing, already-gated code rather than reimplemented.

Both exclusion lists are **embedded literally** in the notebooks (77 + 27 entries), not fetched, so
the exact chains removed are auditable in the committed notebook and in the kernel log.

## 4. Gates

- **G1 (hard)** — after both exclusions the pool is **exactly 6,927** and the finetune set **exactly
  673**. A pool of 7,004 or 6,929 means an exclusion silently did nothing.
- **G2 (hard)** — every one of the 77 pool chains and 27 finetune chains is **present before it is
  dropped**. A key-format mismatch would otherwise drop nothing and pass G1 only by coincidence; this
  is the `pm_leak` failure mode that cost Phases 277d/311 five chains.
- **G3 (hard)** — protocol identity: split `RandomState(42)`, λ 0.1, 40 epochs, patience 8, batch 16,
  8 seeds, side-channel width 51, geometry columns zeroed — all asserted against the values read out
  of Phase 266b's own cell, not retyped.
- **G4 (hard, Kernel B)** — the scored sets are the expected ones: 182 CryptoBench test, 98 benchmark
  cryptic, 35 PocketMiner, and the strict 114 reconstructs as 16 + 98.
- **G5 (hard, Kernel B)** — **all 114 cryptic chains are flagged clean** against the new pool and
  finetune set, re-screened inside the kernel. This is the claim the phase rests on; Phase 386
  verified it, and this verifies it against the lists as actually applied.

A **diagnostic, not a gate**: Phase 266b's pretrain reached val PR 0.5428–0.5468. A new run far from
that band suggests a pipeline difference rather than a 1.1% smaller pool, and is flagged above 4
old-SD, not failed.

## 5. Verdicts

All on the retrained model, with the Phase 327 adopted geometry and depth 3.

- **V1** — top-3 success, top-1, and per-chain residue AUC on **all 114** cryptic chains, with the
  chain bootstrap; plus the same on the 182 CryptoBench test and the 166 test-other comparator.
- **V2** — **does the published clean-37 figure sit inside the new 114 interval?** The clean 37 gave
  0.622 [≈±0.16]. If the 114 figure lands far outside, either the 37 were an unrepresentative subset
  or the smaller pool changed the model materially; both are reportable and distinguishable, because
  the 114 contains the 37 and the same 37 chains can be read off the new run.
- **V3** — the half-width. Pre-registered expectation: **about ±0.09**, from 37 → 114 at a similar
  success rate.
- **V4, free** — training-run variance on the cryptic instrument, from **disjoint 4+4 seed halves**
  of this run. Phase 393 measured run variance only on the localization line (median 0.0185 pooled
  DCC). The cryptic line's **+0.02 adopt bar** and the ~20 arms refuted in Phases 331–358 have never
  had any. A 4-seed half is noisier than the 8-seed ensembles those used, so this is an **upper
  bound** on their run variance, not a like-for-like estimate — and an upper bound is still the first
  number of its kind for this instrument.

## 6. The expectation I am held to

I expect **the 114 figure to land within ±0.05 of 0.622** and the half-width near ±0.09. I do **not**
expect the retrain to improve the score: 1.1% less pretraining data and 3.9% less finetuning data
should cost a little, if anything. If the 114 figure comes out materially *higher* than 0.622, the
first hypothesis is that the 37 were a hard subset, not that a smaller pool helped.

## 7. Limits, including one that bounds the whole claim

- **"Homology-clean" here means clean with respect to this project's own supervised training data.**
  The ESM2-3B embeddings, and stack3's frozen ProtT5 and SaProt branches, were pretrained by others
  on databases that certainly contain homologs of all 114. No screen in this project has ever
  addressed that, and this phase does not either. The claim is "no homolog in what we trained on",
  not "the model has never seen anything like this fold".
- The 60 CryptoBench val chains used for early stopping are **not** screened against the 114; they
  are not scored, but they do influence when training stops.
- Phase 386's list protects the 114 only. It is not the HOLO4K list (Phase 388) and the two do not
  compose; nothing here is clean with respect to HOLO4K or COACH420.
- A single retrain gives one model per seed, so V1's interval is a chain bootstrap and carries the
  same omission Phase 393 found in the localization line: chain variance and run variance are
  independent and V1 does not combine them. V4 is the first measurement of the second one.
- The adopted pocket geometry, depth and ranking rule are Phase 327's, selected on the CV 760, which
  **has never been homology-screened at all**.
