# Phase 388 pre-registration — screening HOLO4K

Committed before any HOLO4K clustering figure exists.

## 0. A correction to the claim that prompted this phase

At the end of Phase 387 I wrote that "HOLO4K has never been screened at all, in any phase."
**That is false, and reading the archived notebooks before writing this pre-registration is what
found it.** HOLO4K has been screened twice, in both directions, at exactly the settings this
project uses everywhere else (`easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1`):

| screen | direction | training pool | benchmark coverage |
|---|---|---|---|
| **Phase 15** (`phase15_localized_sota_validation.ipynb` cell 20) | benchmark side: leaked HOLO4K/COACH420 units dropped | Phase 10/14, 2,056 chains | full HOLO4K, filtered down to the cached 1,149 structures / 2,082 chains |
| **Phase 24** (`phase24_holo4k_legitimate.ipynb` cell 7) | training side: homologous pool chains dropped, benchmark left whole | Phase 10, 2,056 chains | a seeded random ~1,000-structure sample of HOLO4K's 4,009 |

Phase 24's own header states the reason for the second screen: Phase 12/15/16 "always filtered
the *benchmark* side there instead, which Phase 12 already showed produces an easier,
non-comparable subset." The Phase 24 protocol was then spliced verbatim into Phases 33, 39, 54,
94 and 99, so the whole HOLO4K training line is screened against that 1,000-structure sample.

So the figures in Phases 236/246/247 (`n_train_chains` 2,055, `n_structures` 1,149) rest on a
real screen, not on none. What is true, and what this phase is about, is narrower and is set out
in §1.

## 1. What is actually unscreened

Three gaps survive the correction above.

1. **The modern pool has never been screened against HOLO4K.** Every HOLO4K screen used the
   Phase 10 pool of ~2,056 chains. The 7,004-chain pretraining pool the shipped checkpoints use,
   and the 700-chain CryptoBench-train finetune set, have never been compared to HOLO4K in any
   direction. No phase at or after 250 reports HOLO4K at all, so nothing published is wrong
   because of this; it is a precondition for ever reporting HOLO4K with current checkpoints.
2. **There is no `holo4k_leak` artifact anywhere in the repository.** `grep -rl holo4k_leak`
   returns nothing. As with COACH420 (Phase 387 §5), this means HOLO4K figures cannot be re-read
   on corrected flags the way the CryptoBench, benchmark-cryptic and PocketMiner figures were in
   Phases 374-378.
3. **Both prior screens are single-pass**, so by Phase 387 neither is a fixpoint, and Phase 24's
   covers a 1,000-structure sample rather than all 4,009.

## 2. The expectation, recorded in advance

I expect the 7,004 pool to hold homologs of HOLO4K, and many of them: HOLO4K is ~4,009
structures of ordinary ligand-bound proteins, far larger and less specialised than COACH420's
420, and Phase 387 found 332 COACH420-homologous chains in the 7,178 pool before any iteration.
A round-1 drop count in the high hundreds would not surprise me. **Recording this here is what
stops the run being read as having confirmed whatever it returns.** A result far below ~200, or
one that leaves the pool clean in a single pass, is the outcome that would make me suspect the
code rather than the pool.

I also expect the two directions (§4, V4) to disagree on a few percent of chains, as Phase 386's
V3 measured for the benchmark cryptic set.

## 3. Design

HOLO4K sequences are taken the way Phase 15 and Phase 24 took them: fetch each structure from
RCSB, parse with `PDBParser`, keep every chain with >= 10 CA-bearing standard residues. All
4,009 entries, not a sample. COACH420 is fetched the same way and carried through the same code
path, purely as a gate (§4, G3).

Clusterings, all at `easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1`:

- **R** reference: the Phase 374 input set (POOL7004 + EXTRA335 + CBTRAIN + CBTEST + CSB), to
  confirm the machinery reproduces the project's own flags.
- **C** COACH420 gate: POOL7178 (the Phase 251 list) + COACH420, to reproduce Phase 387's G-251.
- **H** the screen: POOL7004 + CBTRAIN + HOLO4K, iterated to a fixpoint by re-clustering the
  reduced pool until a pass finds nothing, exactly as Phase 386 and 387 establish an exclusion
  screen must be.
- **B** the benchmark-side reading: the same input set, but recording which HOLO4K chains are
  leaked rather than which pool chains must go, so V4 can compare the two directions.

A HOLO4K structure counts as leaked if any of its chains is.

## 4. Hard gates

- **G1** the pool arithmetic: POOL7004 7,004 + EXTRA335 335 = 7,339; the Phase 251 list is 7,178;
  Phase 266a's stored drops number 174.
- **G2** clustering R reproduces Phase 374 chain for chain: `cbtest` 26 of 182 leaked and `csb`
  73 of 98, with zero mismatching chains.
- **G3** clustering C names 332 COACH420-homologous training chains, matching Phase 251's stored
  `n_train_excluded` and Phase 387's G-251.
- **G4** HOLO4K coverage is reported, not assumed: entries parsed from the `.ds` file, structures
  fetched, structures with at least one usable chain, and total chains. A fetch recovery below
  95% of entries fails the gate and the run is reported as incomplete.

A gate failure is reported as a failure. No HOLO4K exclusion list is adopted on a failed G1-G3.

## 5. Verdicts, fixed before the run

- **V1** Is the 7,004-chain pool homology-clean with respect to HOLO4K? Yes only if clustering H
  round 1 drops zero pool chains.
- **V2** How many pool chains and CryptoBench-train chains must be removed, iterated to a
  verified fixpoint, and how many rounds does it take? If the iteration has not converged within
  6 rounds the answer is reported as a lower bound, as Phase 387's Phase 251 arm was.
- **V3** How many HOLO4K chains and structures are leaked against the pool as it actually is, and
  how many of those are leaked via CryptoBench train alone (so that no pool change could fix
  them)?
- **V4** Do the two directions agree? Measured as the number of HOLO4K structures whose status
  differs between reading B and the structures whose witnesses are all removed by V2's list.

## 6. Limits, stated in advance

- The criterion is inherited, not justified here: 30% identity at 80% coverage, `--cov-mode 1`.
  Phase 386's V3 showed it is input-set dependent at the few-percent level.
- Nothing is retrained. This phase produces membership and an exclusion list, not a metric, and
  no HOLO4K figure in the repository changes as a result. Phases 236/246/247 are unaffected:
  they train on the 2,055-chain pool, which this phase does not touch.
- A HOLO4K exclusion list is not composable with Phase 386's by union without re-verification,
  because removing chains for one benchmark can leave residuals for another. If both are ever
  wanted at once the screen must be re-run with both query sets present.

## 7. Addendum, written after the kernel was pushed and before any result

Reading the rest of the archived HOLO4K line sharpens §0 further, and against me. The Phase 24
screen was not a one-off: Phases 33, 39, 54, 94 and 99 all re-run it verbatim, on the **same**
seeded sample (`np.random.RandomState(2024)`, `holo_ids[:1000]`, stated in each notebook as
"identical to Phase 24/33/39"), at the same mmseqs settings, against successively larger pools:

| phase | training pool screened against the HOLO4K sample |
|---|---|
| 24, 33 | the original ~2,056 chains |
| 39 | round 2, 5,339 clusters |
| **54, 94, 99, 100** | **round 3, 7,513 clusters — the Phase 96 blob the 7,004 pool is cut from** |

So the blob itself has been screened against a quarter of HOLO4K, and the HOLO4K-reporting
checkpoints were trained on a pool with those homologs removed. My §1 claim stands only in its
exact form: the **7,004-chain pool** — blob minus COACH420 homologs minus CryptoBench val/test
homologs — is a different exclusion of the same blob, and it has never been screened against
HOLO4K, nor has the CryptoBench-train finetune set. The gaps are the sample (1,000 of 4,009
structures, 24.9%), the direction (training side only in that line), the iteration, and the
absent flag artifact.

None of the drop counts from Phases 24/33/39/54 is recoverable: those notebooks carry no saved
outputs and no run logs for them survive in the repository, so this phase has no stored number
of its own to reproduce for HOLO4K. That is why G2 and G3 gate on COACH420 and the Phase 374
flags instead: they are the only HOLO4K-adjacent screens whose answers were written down.
