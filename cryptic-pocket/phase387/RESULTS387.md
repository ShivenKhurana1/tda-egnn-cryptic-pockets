# Phase 387 — neither screen behind the shipped pool is a fixpoint

Pre-registered in `prereg387.md` (`f3d65b7`); kernel committed (`7d85ab5`) before any fixpoint figure
existed. One CPU kernel, 17 mmseqs2 clusterings. `phase387/out/phase387_fixpoint.json`.

This audits the pool the **deployed checkpoints actually trained on**, not a future retrain.

## 1. Gates — all four passed, and both screens reproduced exactly

```
GATE 1 blob 7513 | Phase 251 list 7178 | Phase 266a drops 174 | pool 7004
       the 174 drops are exactly the 7178/7004 difference
       Phase 251's own stored n_train_excluded: 332                                    PASSED
GATE 4 COACH420 420 entries, 420/420 structures fetched, 420/420 sequences recovered   PASSED
GATE 2 G-251  blob7513 + COACH420  -> 332 training chains leaked (Phase 251: 332)      PASSED
GATE 3 G-266a pool7178 + CryptoBench(all) -> 174 drops, symmetric difference 0         PASSED
```

Gate 3 is the strong one: the screen was re-run on its own input and named **the same 174 chains**, not
merely the same count. So nothing below is a reproduction artifact — the screens were rebuilt faithfully
and then asked a question they were never asked.

CryptoBench decodes to 942 chains: train 700, **val 60**, test 182. The val split is part of Phase 266a's
protected set and no later phase had loaded it.

## 2. V1 and V2 are both NO

**F-266a**, Phase 266a's own output re-screened against CryptoBench val/test:

| round | pool | leaked |
|---|---|---|
| 1 | 7,004 | **19** |
| 2 | 6,985 | 5 |
| 3 | 6,980 | 1 |
| 4 | 6,979 | **0** |

**F-251**, Phase 251's own output re-screened against COACH420:

| round | pool | leaked |
|---|---|---|
| 1 | 7,178 | **33** |
| 2 | 7,145 | 8 |
| 3 | 7,137 | 5 |
| 4 | 7,132 | 2 |
| 5 | 7,130 | **2 — still finding chains at the cap** |

| | residual | converged? |
|---|---|---|
| **Phase 266a** | **25 chains**, pool 7,004 -> 6,979 | **yes**, 4 rounds, verified to zero |
| **Phase 251** | **at least 50 chains**, pool 7,178 -> at most 7,128 | **no**, capped at 5 rounds |
| both, on the 7,004 the checkpoints saw | **at least 60 chains**, 0.86% | **no**, capped at 5 rounds |

The two arms are not equally settled and should not be quoted as if they were. **Phase 266a's residual is
a closed number**: 25 chains, and the fourth round found nothing. **Phase 251's is a lower bound**: the
fifth round still named `3DM0_A` and `7KWA_A`, so the iteration had not converged when the pre-registered
cap stopped it, and the same holds for the combined run. The decay is steep (33, 8, 5, 2, 2) so the true
figure is unlikely to be far above 50, but this phase did not establish it and the cap was fixed in
advance rather than chosen after seeing the tail.

**V3 yes** — at least 60 of 7,004, 0.86%, under the 1% threshold. **V4: 11 of 11.** Every one of the
eleven pool chains the on-disk Phase 374 witnesses named is confirmed by the dedicated test, so none was
an artifact of Phase 374's input set. The 19 found in round 1 here exceed those 11 because the CryptoBench
**val** split also triggers drops and no earlier phase had screened against it.

## 3. What this changes, and what it does not

**No figure in this project changes.** `csb_leak`, `cbtest_leak` and `pm_leak` are measured against the
pool as it actually is, so these residual chains were already being counted as training-side members. Every
clean/leaked split in Phases 374-386, and every figure in `NULLS.md`, stands exactly as written.

**What is false is a claim about the pool.** Six sites assert the pool is homology-clean, and on this
evidence none of them is true as written:

| site | claim |
|---|---|
| `phase266/build_nb266a.py:2` | "so the transfer pool has no >=30% identity homolog of any CryptoBench val/test chain" |
| `phase266/build_nb266b.py:2` | "a pool with NO >=30% identity homolog of any CryptoBench val/test chain" |
| `phase315/build_nb315a.py:4,28` | "the 7,004-chain homology-clean pool" |
| `phase277/build_nb277c.py:4` (and the copy in `results/`) | "the 7,004-chain homology-clean-vs-CryptoBench pool" |

**Eight CryptoBench test chains are leaked avoidably.** `1cwq_A`, `3idh_A`, `3vgm_A`, `4jax_F`, `4p2f_A`,
`5o8b_A`, `7e5q_B` and `9atc_A` have residual pool chains as their *only* training-side witnesses. Had
Phase 266a been iterated they would be clean, and the clean CryptoBench test set would be **164 rather
than 156**, the clean test-other comparator **152 rather than 144**.

**The strict cryptic instrument is unaffected.** The two cryptic chains with residual-pool witnesses,
`2rfj_B` and `7f2m_B`, also carry CryptoBench-train witnesses, so they stay leaked regardless. The clean
cryptic 37 does not move, and neither does anything that rests on it.

## 4. The COACH420 arm is the serious one, because nothing can correct it

COACH420 is not only a screening target in this project, it is a **reported evaluation benchmark**:
`phase254` quotes "Phase 86 reference (8 seeds, COACH420 pooled DCC): full 0.5932, no_topo 0.4286", and
`phase236` reports a COACH420 and HOLO4K results table.

> **CORRECTION (Phase 389): the flags now exist.** `phase389/out/phase389_coach420_flags.json`
> carries four columns over all 420 entries. Against the 7,178-chain list Phase 253/254 trained on,
> **53 of 420 COACH420 entries are leaked (12.6%)**, with 33 distinct witness chains — and **33 of 33
> lie inside this phase's own 50-chain `residual_251`**, so the COACH420 leak is exactly the
> non-idempotence found here, measured from the benchmark side. The paragraph below is left standing
> as written; only its last two sentences are now false.

~~**There is no COACH420 leak flag anywhere in the repository**~~ — `grep -rl coach_leak` returned nothing when this was written. So
where the CryptoBench, benchmark-cryptic and PocketMiner figures could all be re-read on corrected flags in
Phases 374-378, the COACH420 figures cannot: no artifact records which COACH420 entries have a training
homolog. This phase establishes that **at least 50 pool chains are homologous to COACH420 after the screen
that was supposed to remove them all**, and leaves the COACH420 numbers uncorrected because there is
nothing to correct them with. Producing those flags is a screen of the same shape as Phase 386's and has
never been run.

## 5. Why a single pass is not enough

Mechanically: `easy-cluster` is greedy and assigns each sequence to exactly one representative. Deleting a
representative lets its former members re-attach to a different cluster, where they can sit beside a
protected chain they were not previously clustered with. No pair becomes more similar — the clustering
simply reports a different slice of the same similarity graph on each pass. A screen defined as
"co-membership in one clustering" is therefore not idempotent, and three screens in this project were
written as if it were: Phase 251, Phase 266a, and Phase 386's own first pass.

The practical rule this establishes: **an exclusion screen must be iterated to a verified fixpoint**, and
the verification is a re-clustering that finds nothing, not the absence of a reason to look.

## 6. Limits

* **The Phase 251 and combined residuals are lower bounds**, not measurements. Cap 5 was pre-registered;
  the run hit it still finding two chains a round.
* **No metric is recomputed and nothing is retrained.** The consequences in section 3 are what *would*
  follow from an iterated screen plus a retrain, not figures this phase produces.
* **The criterion is inherited.** 30% identity at 80% coverage via `easy-cluster`; a fixpoint of this
  criterion is not a guarantee under an all-against-all search, which would likely name more chains.
* ~~**HOLO4K has never been screened at all**, in any phase, and `phase236` reports on it. That is a
  different and larger gap than the one audited here.~~
  **CORRECTION (Phase 388): this is false.** HOLO4K was screened by Phase 15 on the benchmark side and by
  Phase 24 on the training side, both at these exact settings, and Phases 33/39/54/94/99/100 re-run the
  Phase 24 screen verbatim -- Phase 54 onward against the round-3 7,513-cluster blob itself. What had never
  been screened is the **7,004-chain pool** and the CryptoBench-train finetune set, which Phase 388 then did:
  HOLO4K is 76.2% leaked against them, and the screen converges at 759 pool and 238 finetune chains. See
  `phase388/RESULTS388.md`.
* Phase 251's protected set was screened against its own 7,178 output; the checkpoints trained on 7,004,
  which the combined F-both run covers.
