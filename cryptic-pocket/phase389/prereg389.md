# Phase 389 pre-registration — COACH420 leak flags

Committed before any COACH420 clustering figure exists.

## 1. Why this exists

Phase 387 established that COACH420 is the one reported benchmark in this project whose figures
cannot be corrected: `grep -rl coach_leak` returns nothing, so no artifact records which COACH420
entries have a training-side homolog. Where the CryptoBench test, benchmark-cryptic and
PocketMiner figures were all re-read on corrected flags in Phases 374-378, COACH420's could not be.
This phase produces the missing flags.

## 2. Which training set the flags must be keyed to

Read from the phases themselves, before the run:

| phase | COACH420 scored | training set |
|---|---|---|
| 236, 246, 247 | Phase 15's filtered **174** of 420 | Phase 10 pool, **2,055** chains |
| **253 -> 254** | the **full 420** (413 with a ligand) | **Phase 251's clean list, 7,178 chains** |

`phase254_summary.json` stores `n_structures` 420, `n_with_ligand` 413, `n_train` 7178, and its log
reads "benchmark chains: 420 cached, 420 with geometry; training chains used: 7178". So the headline
COACH420 result in the modern pipeline — `phase254`'s "Phase 86 reference (8 seeds, COACH420 pooled
DCC): full 0.5932, no_topo 0.4286" — belongs to the **7,178** pool, which is exactly the pool Phase
251's single-pass screen produced and Phase 387 showed is not a fixpoint.

The flags are therefore computed against four training sides separately, not one:

- `blob_leak` — the raw 7,513-chain Phase 96 blob, before any screen
- `pool7178_leak` — **Phase 251's clean list: what the COACH420-reporting checkpoints trained on**
- `pool7004_leak` — the pool the cryptic pipeline's checkpoints trained on
- `cbtrain_leak` — the 700-chain CryptoBench-train fine-tune set, never screened against COACH420

A separate column per training side is the lesson of Phase 374, where one pool definition standing in
for another produced 35 false-positive leak calls out of 166.

## 3. Key format

All 420 COACH420 entries carry an explicit chain letter in `coach420.ds` (`148lE`, `1a26A`, ...), and
there are 420 unique PDB ids, so the flag keys are unambiguous `PDBID_CHAIN`. This is checked as a
gate rather than assumed: `pm_leak` carries 6 of 35 keys with no chain letter, and a `.get(key, True)`
join on that silently miscounted 5 of 34 PocketMiner chains until Phase 377 found it.

## 4. Design

COACH420 sequences come the way Phases 15, 24, 251, 387 and 388 took them: fetch from RCSB, parse with
`PDBParser`/`MMCIFParser`, keep the CA-bearing standard residues of the named chain. One clustering at
`easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1` over blob + CryptoBench + COACH420, read four
ways by relabelling which prefixes count as training-side; plus the Phase 374 reproduction clustering.
Nothing is iterated here: these are flags measured against each pool **as it actually is**, which is
the same thing the project's other leak flags measure, and iteration is a question about a *screen*,
not about a flag.

## 5. Hard gates

- **G1** pool arithmetic: 7,004 + 335 = 7,339; the Phase 251 list is 7,178; Phase 266a stored 174 drops.
- **G2** the same clustering, read on the training side, names **332** blob chains homologous to
  COACH420, matching Phase 251's stored `n_train_excluded` and Phases 387 and 388.
- **G3** the Phase 374 reproduction clustering returns reading (b) cbtest 26/182 and csb 73/98 chain
  for chain, and reading (a) 49 and 82.
- **G4** 420 of 420 entries fetched and sequences recovered, and every flag key carries an explicit
  chain letter.

A gate failure is reported as a failure and no flag file is adopted on a failed G1-G3.

## 6. Verdicts, fixed before the run

- **V1** How many of the 420 COACH420 entries are leaked against the **7,178** pool their own
  checkpoints trained on? This is the number Phase 254's figures would have to be re-read against.
- **V2** The same count against the blob, against the 7,004 pool, and against CryptoBench train, each
  reported separately, plus how many entries have no homolog in any of them.
- **V3** Is any COACH420 entry present in a training set as the **identical chain**, as `1QWY_A` is for
  the benchmark cryptic set (Phase 386)?
- **V4** Does Phase 387's residual explain V1? Measured as the share of V1's witnesses that lie inside
  Phase 387's recorded 50-chain COACH420 residual, and the share that do not.

## 7. The expectation, recorded in advance

Against the raw blob I expect a large fraction of COACH420 to be leaked — it is a general
ligand-binding benchmark and the blob is 7,513 general chains — somewhere between a third and three
quarters of the 420. Against the 7,178 list I expect a **small but nonzero** count, in the tens: Phase
251's screen removed 332 chains for exactly this reason, and Phase 387 found 33 residual pool chains
in its first round, so the entries those witness should be what survives. Against CryptoBench train I
expect a moderate count, since that set was never screened against COACH420 at all.

**Recording this here is what stops the run being read as having confirmed whatever it returns.** The
outcome that would make me suspect the code rather than the pool is zero leaked entries against the
7,178 list, which would contradict Phase 387's reproduced residual.

## 8. Limits, stated in advance

- **This phase produces membership, not a metric.** `phase254_summary.json` stores only aggregates —
  `per_seed`, `ensemble_rate`, `two_way` — and no per-structure hits, so a `[clean]` COACH420 DCC
  needs a scoring run against the 32 Phase 253 checkpoints, as Phase 377 needed for PocketMiner. That
  run is not in scope here and no clean figure is estimated from membership.
- The criterion is inherited: 30% identity at 80% coverage, `--cov-mode 1`, input-set dependent at the
  few-percent level per Phase 386's V3.
- Phases 236/246/247 train on the 2,055-chain pool, which is not available to this phase and is not
  flagged here; their COACH420 figures are outside these flags' scope.
- 109 PDB ids are shared between COACH420 and HOLO4K, so these flags and Phase 388's exclusion list
  describe overlapping protein space and must not be composed without re-verification.
