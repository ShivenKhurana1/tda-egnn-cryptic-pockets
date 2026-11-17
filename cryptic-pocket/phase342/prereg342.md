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

## Result

Both kernels ran on Kaggle CPU with no GPU quota spent: `blackpearls1/phase342a-retrieval` (Foldseek against the prebuilt PDB
database, BioLiP transfer) and `blackpearls1/phase342b-convert` (the Phase 338 harness). Three attempts were needed before the
search produced anything: the dataset mounts under a nested path in the current Kaggle image, the hand-written query PDB files had
their columns shifted by one so Foldseek read nothing, and the PDB database stores assemblies, so target names look like
`1a2f-assembly1_A` and the first parser rejected all 321,675 of them. The run reported here is the one where the kernel's own
checks pass: the query database holds all 1040 structures, and the rebuilt pools reproduce Phase 338's stored pools exactly on
all 1040 chains, 14,300 pockets, strict existence 0.930.

### Coverage, where Phase 300 failed

```
BioLiP: 813,433 site rows, 389,275 chains with a small-molecule site
hits 304,013 over 1040 queries (median 189 per query); 74.7% of hits below 30% identity, median identity 0.200
strict : 91.7% of chains keep at least one usable hit, median 70 hits, median best TM 0.850, median 25.9% of residues voted
deploy : 98.3% of chains keep at least one usable hit, median 104 hits, median best TM 0.986, median 30.7% of residues voted
```

Phase 300's coverage problem is gone. Even after dropping everything at 30% identity or above, everything sharing the query's
UniProt accession and the query's own entry, nine chains in ten still have a structurally close relative with a known ligand site,
at a median TM of 0.85.

### The prior carries real information

Per-protein residue-level ROC-AUC, the pre-registered secondary:

| | model | retrieval alone | model x prior | difference |
|---|---|---|---|---|
| strict arm, CV 760 | 0.862 | 0.761 | 0.863 | +0.001 [+0.000, +0.002] |
| strict arm, test other 166 | 0.894 | 0.806 | 0.896 | +0.002 [+0.001, +0.004] |
| strict arm, strict 114 | 0.828 | 0.717 | 0.832 | +0.004 [+0.002, +0.006] |
| deploy arm, strict 114 | 0.828 | 0.773 | 0.837 | +0.009 [+0.005, +0.013] |

Copying binding sites from remote homologs, with no model at all, reaches 0.717 per-protein AUC on the strictly cryptic chains.
Combining it with the model helps, with intervals clear of zero, and the help is worth four thousandths of AUC.

### The primary, and the honest correction

```
baseline CV success@3 0.695; adopt bar 0.715
strict arm   A logistic 0.691  A gbm 0.679 | A+R logistic 0.693  A+R gbm 0.697 | R logistic 0.668  R gbm 0.651
             best A+R gbm NOT ADOPTED; strict @3 0.693 vs 0.693 (+0.000 [-0.070, +0.070]); @1 0.535 vs 0.500 (+0.035 [-0.009, +0.079])
deploy arm   A+R logistic 0.700  A+R gbm 0.692 | R logistic 0.692  R gbm 0.689
             best A+R logistic NOT ADOPTED; strict @3 0.693 vs 0.693 (+0.000 [-0.061, +0.061]); @1 0.544 vs 0.500 (+0.044 [-0.009, +0.105])
             test other @3 0.789 vs 0.777 (+0.012 [-0.018, +0.042])
```

The kill criterion fires on the primary. It also fires on the arm this phase expected to win: the pre-registration recorded an
expected shape of a weak `strict` arm and a strong `deploy` arm, and that prediction is wrong. Even when homologs are allowed,
when 98% of chains have a relative with a ligand bound and the median best match is at TM 0.99, retrieved evidence does not move
the top-3 pocket number at all, 0.693 against 0.693.

Both arms raise strict success@1 by three to four points with intervals that include zero, which is a hint and nothing more, and
is recorded here only so that it is not rediscovered later as if it were new.

### What this says, taken with the rest

Retrieval alone ranks pockets almost as well as the model's own probabilities (CV top-3 0.668 against the model's 0.695) and adds
nothing on top of them. That is the sharpest form of the project's result. Three independent sources of information now agree:
the model's learned probabilities, P2Rank's apo pocket geometry (Phase 337), and the recorded binding sites of every structural
relative in the PDB (here). Each of them finds binding sites perfectly well. None of them, alone or combined, tells the labelled
cryptic site apart from the protein's other real sites, which is exactly the failure Phase 326 named and Phase 337 quantified.

A note on reproducibility for anyone rerunning this: the logistic arms reproduce Phase 338 to the thousandth, while the
gradient-boosting arms move by up to 0.008 between machines because HistGradientBoostingClassifier's histogram building is not
deterministic across thread counts. That is well inside the +0.02 bar and does not touch any decision here, but it is why arm A
reads 0.679 in this kernel and 0.682 in Phase 338.
