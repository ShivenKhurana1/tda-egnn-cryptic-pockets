# Phase 386 pre-registration — extend the exclusion screen to the 98 benchmark cryptic chains

Committed before the screening kernel runs. Nothing in this phase retrains anything and no performance
figure is claimed from it: the deliverable is an exclusion list plus proof that removing it works.

## 0. What is being extended, and why it was never done

The pretraining pool has been screened against two protected sets and not against a third:

| screen | protected set | drops | pool after |
|---|---|---|---|
| Phase 251 | COACH420 | 332 (+3 lost in centre recovery) | 7,178 |
| Phase 266a | CryptoBench val/test | 174 | **7,004** |
| **this phase** | **the 98 benchmark cryptic apo chains** | ? | ? |

The 98 cryptic-site-benchmark chains are 98 of the 114 chains in the project's primary cryptic instrument,
and they were never excluded from the pool. Phase 374 measured the consequence: **73 of 98 are leaked** at
the project's criterion, leaving 25 clean, and with the 12 clean CryptoBench strict chains the whole
homology-clean cryptic evaluation set is **37 chains** with a top-3 interval of about +-0.16. That interval
is the binding constraint on every conclusion in `NULLS.md`, and it is a property of the evaluation set,
not of the model.

## 1. The criterion, fixed by precedent

MMseqs2 `easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1`, a query leaked when its cluster holds a
training-side member. This is what Phase 97, Phase 251, Phase 266a (`build_nb266a.py` line 45) and Phase
374 all used, and this phase does not change it. The exclusion list is therefore "pool chains sharing a
cluster with a protected chain", which is exactly how `phase266a_pool_exclusions.json` was built.

## 2. Provisional answer, derived locally before the run

`phase374_homology.json` stores `witness_csb`, the training-side members of each leaked benchmark chain's
cluster. The witness lists are **complete, not truncated**: `build_nb374.py` line 152 caps them at
`[:5]` and the longest list is 3. Deriving the exclusion list from them gives:

* **66 pool chains** to drop, pool 7,004 -> 6,938 (0.94%).
* **19 CryptoBench train chains** to drop, 700 -> 681 (2.71%), because 15 of the 73 leaked benchmark
  chains are leaked via a fine-tuning-set witness that no pool shrink can touch (8 via both, 7 via
  CryptoBench train alone).
* A **pool-only** screen therefore cleans 58 of the 73 and leaves 83 of 98 clean, not 98.

These are provisional and this phase may overturn them in either direction. They are recorded here so that
the run cannot be read as having confirmed whatever it returns.

## 3. Why a run is needed at all

The local derivation cannot establish the one thing a retrain depends on: that after removing those chains
the 98 actually come out clean. `easy-cluster` is greedy and assigns each sequence to one representative,
so removing sequences can reshuffle the remaining assignments. A chain that shared a cluster with a dropped
pool chain may attach to a different pool chain in the next clustering. Only re-clustering the reduced pool
answers this, and if it finds new leaks then the single-pass design used by **Phases 251 and 266a** is
itself incomplete, which is a finding about the project's whole homology methodology rather than about
this screen.

## 4. Design — three clusterings

* **R1, the reference.** Phase 374's exact input set: POOL7004 + EXTRA335 + CBTRAIN + CBTEST + CSB,
  8,319 sequences. Same computation, so it must reproduce Phase 374 bit for bit. Exclusion list E1 is
  derived from it.
* **R2, the screen as Phase 266a designed it.** POOL7004 + the 98 protected chains only. Exclusion list
  E2. R1 and R2 can legitimately differ, because greedy cluster membership depends on what else is in the
  run; the size of that difference is a measurement of how input-dependent this project's leak criterion
  is, and it has never been measured.
* **V, the verification.** Remove `E1 | E2` from R1's input and re-cluster. Count the protected chains
  still leaked. If any remain, remove their new witnesses and repeat, to a fixpoint, capped at 5 rounds.
  Report the number of rounds and every chain added after round 1.

The protected set for the screen proper is the **98 benchmark cryptic chains**, as asked. The 16
CryptoBench strict cryptic chains are screened in parallel and reported separately, because the full
cryptic instrument is 114 chains and a reader will want the number for all of it.

## 5. Hard gates

* **G1** the pool partition, as Phase 374: POOL7004 7,004 + EXTRA335 335 = 7,339, `len(ORDER) == 7178`.
* **G2** R1 reproduces Phase 374 chain for chain: `csb_leak` 73 of 98 and `cbtest_leak` 26 of 182, zero
  mismatches. Same input, same settings, so anything else means the instrument moved.
* **G3** every exclusion list is a subset of POOL7004 or of CBTRAIN, disjoint from the Phase 266a drops
  for the pool list, and contains no protected chain.
* **G4** after the verification rounds, **0 of the 98 protected chains leaked**. This is the gate the
  phase exists to pass; a failure is reported as a failure and the exclusion list is reported as
  insufficient rather than quietly extended.

A G2 failure stops the phase. A G4 failure is reported with the surviving chains named.

## 6. Pre-registered verdicts

* **V1** the pool exclusion needed to clean all 98 is under 150 chains, i.e. under 2% of the pool.
* **V2** the single-pass screen is already a fixpoint: round 2 adds nothing. A **no** here impeaches the
  Phase 251 and Phase 266a screens as well.
* **V3** R1 and R2 give the same exclusion list. A **no** quantifies the input-dependence of the
  criterion and means neither list is canonical on its own.
* **V4** a pool-only screen leaves at least 10 of the 98 leaked through the fine-tuning set.

## 7. What this phase cannot do

It produces an exclusion list, not a model. The retrain it enables is a separate, larger piece of work
(pretrain plus finetune across the 8 seeds Phase 349's rule requires) and nothing here licenses quoting a
metric from the enlarged evaluation set. It also inherits the criterion unchanged: a 30% identity
threshold at 80% coverage is the project's definition of leakage and this phase does not test whether that
definition is the right one.
