# Phase 386 — the exclusion screen extended to the 98 benchmark cryptic chains

Pre-registered in `prereg386.md` (`477f44d`); kernel committed (`8461472`) before any exclusion figure
existed. One CPU kernel, five mmseqs2 clusterings, 324 s.
Deliverable: `phase386/out/phase386_pool_exclusions.json`. Raw run: `out/phase386_exclusions.json`.

## 1. Gates

```
GATE 1 POOL7004 7004 + EXTRA335 335 = 7339, Phase 251 list 7178, Phase 266a drops 174     PASSED
GATE 2 R1 (8,319 sequences -> 7,512 clusters) against Phase 374's stored flags:
         CryptoBench test 26/182 leaked (Phase 374: 26/182), mismatching: 0
         benchmark        73/98  leaked (Phase 374: 73/98),  mismatching: 0               PASSED
GATE 4 after the verification rounds, 0 of 98 benchmark chains leaked                     PASSED
GATE 4b the whole strict 114: csb 0 and cb16 0 still leaked                               PASSED
```

R1 is the same computation as Phase 374 on the same input, and it reproduced it chain for chain, cluster
count included. So the exclusion lists below are derived from the relation that defines the project's
leak flags, not from a differently-behaving run.

## 2. The deliverable

The exclusion list is the **fixpoint**, not the first pass, for the reason in section 3.

| | drop | pool / finetune before | after |
|---|---|---|---|
| to clean the **98 benchmark** chains | 75 pool, 21 finetune | 7,004 / 700 | **6,929** / 679 |
| to clean the **whole strict 114** | **77 pool, 27 finetune** | 7,004 / 700 | **6,927** / **673** |

**1.10% of the pretraining pool and 3.86% of the fine-tuning set.** For that price the homology-clean
cryptic evaluation set goes from **37 chains to 114** — the entire primary instrument — and the top-3
interval half-width from about +-0.16 to +-0.09.

A pool-only screen is not enough: 15 of the 73 leaked benchmark chains have a CryptoBench-train witness,
and after re-clustering **22 of 98 remain leaked** with the pool screened and the fine-tuning set
untouched (V4 **yes**, which predicted at least 10). The fine-tuning set has to be screened too, which is
a change to Phase 264/266c, not only to the pretraining pool.

## 3. V2 is NO, and it impeaches two earlier screens

**A single-pass exclusion screen is not a fixpoint.** Round 1 removed the 70 pool and 25 fine-tuning
chains that the reference clustering named as witnesses. Re-clustering the reduced pool left **10 of the
98 still leaked**, through pool and train chains that had not been witnesses before:

```
[vf round 1] pool 6936, train 681 -> 10 of 98 still leaked
[vf round 2] pool 6929, train 679 ->  0 of 98 still leaked
```

Round 2 named **7 more pool chains** — `1DL5_A`, `3A21_A`, `4OB2_B`, `7UZP_E`, `8C05_A`, `8V0D_B`,
`9UDU_A` — and **2 more fine-tuning chains**, `1lug_A` and `7btc_B`. The cause is mechanical: `easy-cluster`
is greedy and assigns each sequence to one representative, so deleting a representative lets its former
members re-attach elsewhere, and a protected chain can land in a cluster with a pool chain that was not
previously in its cluster. Nothing was ≥30% identical that was not before; the clustering simply reports a
different slice of the same similarity graph.

This is a finding about the project's homology methodology, not about this screen. **Phase 251 (COACH420)
and Phase 266a (CryptoBench val/test) were both single-pass** — `build_nb266a.py` clusters once, takes the
pool members of clusters containing a protected chain, and stops. On this evidence neither pool is
guaranteed clean with respect to its own protected set, and the 7,004 the shipped checkpoints trained on
may still hold homologs of COACH420 or of CryptoBench val/test. That is directly checkable by the same
iteration and has not been checked.

## 4. V3 is NO: the criterion is input-dependent, and nobody had measured it

R1 clustered Phase 374's full input set (8,319 sequences). R2 clustered POOL7004 + the 98 protected chains
only (7,102 sequences), which is the design `build_nb266a.py` used. The two disagree on the pool exclusion
list:

| | chains |
|---|---|
| named by both | 65 |
| only by R1 (full input) | 1 — `4MQ0_A` |
| only by R2 (pool + protected only) | 2 — `4DOS_A`, `6KCM_B` |

R2 also calls 67 of 98 leaked where R1 calls 66 leaked via the pool. So **which chains count as homologous
depends on what else is in the clustering run** — about 4% of the list moves. Neither list is canonical on
its own, which is why the deliverable is their union, iterated. It also means the project's leak flags
carry a few percent of definitional noise that no phase before this one had quantified.

## 5. Direct inclusion, not just homology

Three benchmark chains have a witness from the same PDB entry, and one is the identical chain:

| benchmark chain | witness | relation |
|---|---|---|
| **`1QWY_A`** | `POOL7004__1QWY_A` | **the same entry and the same chain** |
| `2XB1_A` | `POOL7004__2XB1_C` | same entry, sister chain |
| `1B6Z_A` | `POOL7004__1B6Z_B` | same entry, sister chain |

The benchmark entry for the first is `apo 1QWY_A / holo 2B0P_A`, so the model was **pretrained on the exact
apo structure it is evaluated on**. This is in the current evaluation set and was never excluded. The
CryptoBench test chains have no such case, because Phase 266a screened them.

Separately, `cryptic_benchmark.json` lists `2XB1_A` **twice**, which is why its 99 cryptic entries resolve
to 98 unique chains — a discrepancy Phase 374 carried without explanation.

## 6. Two defects of mine in the kernel's bookkeeping

Both affect the saved artifact, not the screen, and both are why `phase386_pool_exclusions.json` exists
rather than the raw file being the deliverable.

* **The saved `drop` field is the round-1 list, not the fixpoint.** It was computed from the pre-verification
  union (70 pool, 25 finetune) while the kernel's own verification in the next lines proved that list
  insufficient. Anyone reading `phase386_exclusions.json["drop"]` and retraining on it would reproduce the
  10-chain leak. The authoritative lists are `verify_114["drop_pool"]` and `["drop_train"]`, and they are
  what `phase386_pool_exclusions.json` carries.
* **`added_after_round1` is always empty.** The loop appends only when `rounds > 1`, but it appends
  *before* the round counter advances, so round 2's additions were never recorded. The counts and the
  identities were recovered locally by diffing the fixpoint against the round-1 set, which is where the
  seven and two chains in section 3 come from.

## 7. Verdicts

| verdict | outcome |
|---|---|
| **V1** the pool exclusion is under 150 chains | **YES** — 77, 1.10% of the pool |
| **V2** one round is a fixpoint | **NO** — 2 rounds; round 1 left 10 of 98 leaked |
| **V3** the two clustering designs agree | **NO** — 3 chains of ~67 differ |
| **V4** a pool-only screen leaves ≥10 leaked | **YES** — 22 of 98 |

The provisional local derivation in `prereg386.md` section 2 was right about round 1 to the chain (66 pool,
19 finetune, reported by the kernel as `locally derived: 66` and `19`) and **wrong about sufficiency**: it
predicted 15 chains surviving a pool-only screen where 22 survive, and it could not have found the seven
round-2 chains at all. Recording it in advance is what makes that readable.

## 8. Limits

* **Nothing is retrained and no metric is claimed.** The enlarged evaluation set does not exist until a
  pretrain and a fine-tune are run on the reduced sets across the 8 seeds Phase 349's rule requires. Until
  then the clean cryptic set is still 37 chains and every figure in `NULLS.md` stands as written.
* **The criterion is inherited, not tested.** 30% identity at 80% coverage is the project's definition of
  leakage; this phase does not ask whether it is the right one, and section 4 shows the definition itself
  carries a few percent of noise.
* **The fixpoint is a fixpoint of this criterion**, reached in two rounds with a cap of five. A different
  clustering tool, or an all-against-all search instead of a clustering, could name a different set.
* The 98-only and 114 lists differ by 2 pool and 6 fine-tuning chains; a retrain protecting only the 98
  leaves the 16 CryptoBench strict cryptic chains as they are, 12 clean of 16.
