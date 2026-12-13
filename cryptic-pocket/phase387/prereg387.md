# Phase 387 pre-registration — are the Phase 251 and Phase 266a screens fixpoints?

Committed before the checking kernel runs. This phase audits the pool the **shipped checkpoints actually
trained on**, so unlike Phase 386 it is not about a future retrain.

## 0. Why this is being asked

Phase 386 found that a single-pass exclusion screen is not a fixpoint: removing the chains one clustering
names as witnesses, then re-clustering, surfaced 10 more leaked chains out of 98. `easy-cluster` is greedy
and assigns each sequence to one representative, so deleting a representative lets its former members
re-attach and a protected chain can land with a pool chain that was not previously its cluster-mate.

**Both screens behind the shipped pool are single-pass.**

* **Phase 251** (`phase251_clean_centers.ipynb` cell 8): one `easy-cluster` over `TRAIN__` plus
  `BENCH__` COACH420, exclude the leaked training chains, stop. 7,513 -> 7,181 kept, 7,178 after three
  were lost in centre recovery.
* **Phase 266a** (`build_nb266a.py` lines 45-58): one `easy-cluster` over `POOL__` plus `CB__`, drop the
  pool members of any cluster holding a `__val` or `__test` chain, stop. 7,178 -> **7,004**, the pool
  every deployed `pretrain266_full_seed{s}.pt` checkpoint was pretrained on.

Both at `--min-seq-id 0.30 -c 0.8 --cov-mode 1`, the project's criterion.

## 1. Evidence already on disk, recorded before the run

Phase 374's clustering screened the 7,004 pool against the CryptoBench test chains and stored the
witnesses. **Ten of the 182 CryptoBench test chains have a POOL7004 witness**, naming **11 pool chains**
that Phase 266a was supposed to have removed:

```
1cwq_A <- 7BMH_A, 9KME_A      4jax_F <- 2YHX_A        7e5q_B <- 8CK9_A
2rfj_B <- 4RVR_A              4p2f_A <- 1CS4_B        7f2m_B <- 6BLF_B
3idh_A <- 2YHX_A              5o8b_A <- 6JXF_A, 6OGA_B
3vgm_A <- 7P9L_BBB            9atc_A <- 3D6N_B
```

This is strong but not conclusive, for one reason: Phase 374 clustered a different input set than Phase
266a did, and Phase 386's V3 measured about 4% of an exclusion list moving when the input set changes. So
some of those 11 could be input-dependence rather than a Phase 266a miss. **The dedicated test removes
that confound by re-running each screen's own design on its own output**, changing only the pool.

The expectation going in is therefore that Phase 266a is **not** a fixpoint and that the residual is of
order 10 chains. Phase 251 is untested and I have no prior for it. Recording this here is what stops the
run being read as having confirmed whatever it returns.

## 2. Design

Four clusterings, each exactly the screen whose fixpoint status it tests:

* **G-251** `blob7513 + COACH420` -> must reproduce Phase 251: **332** training chains leaked.
* **F-251** `pool7178 + COACH420` -> residual COACH420 homologs in Phase 251's own output. Iterate.
* **G-266a** `pool7178 + CryptoBench(all splits)` -> must reproduce `phase266a_pool_exclusions.json`:
  **174** drops, chain for chain.
* **F-266a** `pool7004 + CryptoBench(all splits)` -> residual val/test homologs in Phase 266a's own
  output. Iterate.

Then **F-both** on `pool7004` against COACH420 and CryptoBench val/test together, iterated to a fixpoint,
to give the single number a reader needs: how many of the 7,004 chains the checkpoints trained on should
never have been there, and what the pool size would be if both screens had been iterated.

Iteration cap 5 rounds. Every round's additions are recorded (Phase 386's instrumentation failed to record
them; this phase records each round explicitly).

## 3. Hard gates

* **G1** `len(pool7178) == 7178`, `len(pool7004) == 7004`, `pool7004` is a subset of `pool7178`, and
  `pool7178 - pool7004` is exactly the 174 Phase 266a drops.
* **G2** G-251 reproduces 332 leaked training chains.
* **G3** G-266a reproduces Phase 266a's 174 drops **chain for chain**, zero mismatches.
* **G4** COACH420 sequences recovered within 5 of Phase 251's own count, from the same source
  (`p2rank-datasets/master/coach420.ds`, then RCSB).

G2 or G3 failing means the screen was not reproduced and no fixpoint claim is made from that arm; it is
reported as a reproduction failure. This is the Phase 384 situation and I will report it the same way: if
one arm fails and the other reproduces, both are reported with the failure named.

## 4. Pre-registered verdicts

* **V1** Phase 251 is a fixpoint: re-screening its 7,178 against COACH420 finds 0.
* **V2** Phase 266a is a fixpoint: re-screening its 7,004 against CryptoBench val/test finds 0.
* **V3** the residual, if any, is under 1% of the pool.
* **V4** the 11 pool chains named in section 1 are confirmed by the dedicated test, i.e. they are genuine
  Phase 266a misses and not artifacts of Phase 374's input set.

## 5. What follows from a failure, and what does not

A residual does **not** invalidate the project's leak flags. `csb_leak`, `cbtest_leak` and `pm_leak` are
computed against the pool as it actually is, so they already count these chains as training-side members;
the clean/leaked splits in Phases 374-385 stand either way.

What a residual does invalidate is a **claim about the pool**: Phase 266a's stated goal, "the transfer pool
has no >=30% identity homolog of any CryptoBench val/test chain", and the word *clean* in Phase 266b's
`pretrain-3b-clean`. Any statement of the form "the pretraining pool is homology-clean with respect to X"
would be false as written and needs amending wherever it appears.

The COACH420 arm carries a sharper risk, because **the project has no COACH420 leak flag at all** — there
is no `coach_leak` anywhere in the repository, so no COACH420 figure has ever been corrected for leakage
the way the CryptoBench and benchmark figures were. If Phase 251 left a residual, COACH420 numbers are
uncorrected and there is no existing artifact to read the correction off.

## 6. What this phase cannot do

It does not retrain, and it does not recompute any metric. It inherits the 30%-identity criterion and the
`easy-cluster` tool unchanged; a fixpoint of this criterion is not a guarantee under a different tool or
under an all-against-all search. It audits two screens and no others.
