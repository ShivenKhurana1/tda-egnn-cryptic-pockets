# Phase 372 pre-registration: measure the CryptoBench test split's homology to training data

Written and pushed before the kernel returned anything.

## Why

Phase 371 re-reported the strict-114 conclusions on 32 homology-clean cryptic chains. Sixteen of
those 32 were called clean **by construction, not by measurement**: CryptoBench clusters its own
train split against test at 30% identity, and the checkpoints the deployed model loads come from
the Phase 266a pool, which was built by dropping every pool chain homologous to a CryptoBench
val/test chain. mmseqs2 was never run on those 16 against that pool. It is the single assumption
Phase 371 rests on and does not test, and if it is wrong the clean 32 is not 32.

The same argument is leaned on project-wide for the whole CryptoBench test split, so this phase
measures all 222 test chains, not only the 16.

## Method

The kernel of Phase 277c, unchanged in every setting, with the query set swapped. mmseqs2
`easy-cluster`, `--min-seq-id 0.30 -c 0.8 --cov-mode 1`. Training side: CryptoBench train (700
chains, sequences decoded from the Phase 48 one-hot block) plus the Phase 96 pool minus the Phase
266a exclusions (7,004 chains). Query side: every CryptoBench test chain, sequences from the same
Phase 48 blob, so they are exactly the sequences the model saw; a test chain is leaked if its
cluster contains any `POOL__` or `CBTRAIN__` member.

## Reproduction gate, fixed before the run

The 99 cryptic-site-benchmark apo chains go in as a third query set, fetched from RCSB the same way
Phase 277c fetched them. The run must recover **82 leaked of 98 resolved**. If it does not, the
pipeline is not the one that produced `phase277c_homology.json`, the CryptoBench numbers from this
run are not comparable to the `csb_leak` flags Phases 370 and 371 used, and the result is reported
as a failed gate with no conclusion drawn from it.

## Outcomes, fixed before the run

* **0 of 16 leaked.** The construction argument is confirmed by measurement. Phase 371's clean 32
  stands as written, and the sentence calling those 16 clean by construction is replaced by this
  number.
* **Some of 16 leaked.** Phase 371's clean group shrinks. Its tables are recomputed on the smaller
  group and the headline is restated, whichever way the recomputation moves it. Nothing is salvaged
  by widening the identity threshold or dropping the coverage requirement.
* **More of the other 206 test chains leaked than expected.** Reported in full either way, because
  the CV and test-other instruments of Phases 325-358 are built on that split and the same
  construction argument is what licenses them.

No threshold, setting or query set changes after the numbers are seen.
