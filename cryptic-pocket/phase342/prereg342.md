# Phase 342 pre-registration: the PDB as memory

Written before any search was run and before any retrieval output existed. Everything in this phase runs on Kaggle.

## The idea

A person asked where a ligand binds on an unfamiliar protein does not reason from first principles. They look for relatives whose
structures already have something bound. ECLIPSE never does this: it reads one chain and answers from its own weights. Phase 341
closed the other missing input, what the ligand is; this is the second, what the world already knows about this fold.

## What is different from Phase 300, which tried retrieval and failed

Phase 300c ran Foldseek all-against-all **inside CryptoBench**, 1,107 chains, transferring CryptoBench's own cryptic-site labels,
and scored template-only per-protein AUC 0.68 (0.59 on cryptic chains), neutral when stacked, with half the test proteins having
no template above TM 0.5. Three things change here:

* **The database.** The whole PDB through Foldseek's prebuilt structure database, not 1,107 chains. Phase 300's coverage problem
  was a property of its database, not of the idea.
* **What is transferred.** BioLiP's binding-site annotations for every liganded chain in the PDB, so a template contributes
  evidence if anything has ever been seen bound there, not only if it is in CryptoBench with a cryptic label.
* **The endpoint.** Phase 300 measured residue-level AUC. The project's failure, as Phases 337 and 338 established, is pocket
  selection, so the primary here is the Phase 327 top-3 pocket metric on the Phase 338 harness.

## Two arms, because the honest question and the useful question are different

* `strict` (PRIMARY). A hit is dropped if it is the query's own PDB entry, if its sequence identity to the query is 30% or more
  (the project's `leak30` convention), or if BioLiP gives it the same UniProt accession as the query. What survives is genuine
  remote-homology transfer, and it is the only arm that can claim the model learned something it did not already have.
* `deploy` (SECONDARY, reported and clearly labelled). Only the query's own entry and the holo entries that defined its label are
  dropped. This is what a user of the released tool actually gets when they point it at a real target, and the project has never
  measured it. It is homology-contaminated by construction and no benchmark claim will be made from it.

## Pipeline, fixed here

1. Query structures: the 1040 chains of `p327_records.pkl`, written out from the staged apo files, residue for residue identical
   to the records, so retrieval indices and model indices are the same object. Uploaded as a Kaggle dataset rather than fetched,
   so nothing can drift.
2. `foldseek easy-search` against Foldseek's prebuilt PDB database, e-value 1e-3, with the alignment strings returned.
3. BioLiP (`BioLiP.txt.gz`, the full annotation) gives, for every hit chain, its binding-site residues renumbered from 1 and its
   receptor sequence. The aligned target segment is located in that sequence by exact string match, which is asserted, so the
   transfer cannot silently slip by an offset.
4. Per query residue, the retrieval prior is the sum over retained hits of the hit's alignment TM-score when the aligned target
   residue is a BioLiP binding-site residue, and the same sum over all aligned hits as the denominator, giving a covered fraction
   and a weighted vote. Both are kept.

## Endpoints and decision rule

* PRIMARY: `strict` arm, Phase 327 top-3 pocket success, selected by 5-fold cross-validation on the 760 CV chains in the Phase 338
  harness with the retrieval features added to feature set A, adopt bar +0.02, Phase 327 guard, reported once on test other and
  strict afterwards whichever way it goes. Identical harness, bar, guard and reporting discipline to Phases 338 and 341.
* SECONDARY, pre-registered: per-protein residue-level ROC-AUC of the retrieval prior alone, and of the model's probability
  multiplied by it, against the model alone; coverage, meaning the share of chains with at least one retained hit and at least one
  transferred site residue; and the same quantities for the `deploy` arm.
* KILL: if `strict` does not clear the bar, remote-homology transfer is closed as a model change. The `deploy` number then stands
  as a statement about deployment only, and if it is large it motivates a tool feature, not a claim about the benchmark.

## Recorded in advance

Phase 300's result lowers the prior for `strict`: cryptic sites were hard to transfer even within a curated set. What makes this
worth running anyway is that its coverage failure had an obvious cause, and that the deploy arm has never been measured at all
while being the thing that decides whether the released tool is useful on a real target. The expected shape of the result is a
weak `strict` arm and a strong `deploy` arm, which would be the same lesson as Phase 340: the benchmark is built to exclude the
information that helps in practice.

If that is what happens, the honest conclusion is a tool feature with an explicit warning, not a better benchmark number, and it
will be reported that way.
