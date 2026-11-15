# Phase 336 scope: cryptic training supply, the last lever

## Why this and nothing else

Three routes to the 80% strict top-3 goal are closed, and they close in the same place.
Phase 331 (ranking) caps at candidate existence 0.825. Phase 334 (a pocket-aware objective) is null and
lowers candidate existence. Phase 335 (the pocket centre and extent) is null on all seven label-free centre
rules, with a measured ceiling of 0.816. Ranking, objective and geometry are post hoc operations on a fixed
set of residue probabilities, and all three say the probabilities are the binding constraint.

Phase 332 named the remaining lever before any of that: only about 9% of the 760 fine-tuning chains are
cryptic by the project's own strict rule, reweighting that 9% is null (cw3 +0.003 n.s., cw10 fails the
guard), and the only thing left is more cryptic supply. This phase buys it.

## The constraint that shapes the design

Phase 333 stage 1 measured 731 candidate accessions and projected 64 to 95 strictly cryptic chains, under
the pre-registered 100-chain gate, and stopped. Stage 2 then mined those same accessions and verified 65
strictly cryptic proteins, and stage 3 used them as the project's prospective test set: per-protein AUC
0.742 against P2Rank 0.640, paired +0.103 with a 95% interval of +0.051 to +0.151, the confirmed
prospective claim.

Those 65 chains are therefore unavailable as training data. Training on them would delete the prospective
result rather than add to it, and splitting them would leave both halves underpowered (the primary set after
the pool_late screen is 28, not 65). The expansion has to mine somewhere else.

## Where the unmined supply is

Stage 1 required the ligand-bound entry to be released after CryptoBench's newest entry, 2024-05-08. That
requirement belongs to the prospective framing, not to training data: a training chain needs a verified
apo-holo pair and homology cleanliness against the evaluations, and nothing about when it was deposited.

Dropping it opens the pre-cutoff PDB, which this project has never examined. There were 170,110 X-ray
entries at 3.0 A or better holding a protein before that date, and CryptoBench drew 1,107 apo entries and
1,110 accessions from them under its own selection rules. Whatever CryptoBench's rules excluded is supply
that exists, has never been counted here, and can be labelled with the stage 2 machinery, which is now
calibrated rather than assumed: the 4.5 A contact rule was recovered against CryptoBench's own published
selections (exact for 88% of 295 entries, mean Jaccard 0.982), and the ligand curation rule was hardened
through three documented failures.

## Exclusions, and why they are strict

A candidate accession is kept only if it is absent from, and has no 30% identity homolog in, every one of:
CryptoBench train and test, the 2,401 benchmark pairs, the 99 cryptic-site chains, Phase 313's 48
prospective chains, PocketMiner, and all 731 Phase 333 accessions.

Excluding CryptoBench's training homologs is not required for evaluation cleanliness, and keeping them
would raise the yield. They are excluded anyway. CryptoBench's folds were built with its own clustering,
not RCSB's 30% entity clusters, so a new chain assigned to a fold by RCSB cluster could still be homologous
by CryptoBench's measure to a chain in another fold, and that would leak into the one instrument every
claim in this project rests on. The supply is large enough to pay the 38% the screen cost in stage 1.

## The arm

New chains enter the training half of every fold. The held-out set stays exactly the 760 CryptoBench CV
chains in their own folds, so base and expanded differ in one variable, the training pool, and the
held-out predictions remain comparable chain by chain. New chains are homology-clean against all 760 by
construction, so their presence in all four training pools leaks nothing. The inner early-stopping split
stays 8% of the training pool, which now includes new chains, because that is what deployment would do.

## Gates, fixed here before anything runs

* Gate A (census, stage 336a). Candidate accessions surviving every exclusion must project at least 100
  strictly cryptic chains at CryptoBench's own 8.8% floor, which means at least 1,136 accessions. Below
  that, STOP, for the Phase 333 reason: an instrument whose retrain margin is 0.02 cannot resolve less.
* Gate B (mining, stage 336b). At least 100 verified strictly cryptic chains must survive the full stage 2
  pipeline. A projection is not a count; Phase 333 stage 2 converted 731 accessions into 65 chains, a 9%
  realised yield against the 8.8 to 13% projected, so the projection was honest but it was still a
  projection.
* Adopt bar (stage 336d). The expanded arm must beat base by at least +0.02 on CV pocket success@3, the
  bar used in Phases 331b, 334 and 335. Primary is the Phase 332 cryptic-enriched per-protein AUC with a
  95% bootstrap interval over proteins; success@3 and candidate existence at K=100 are reported beside it.
  Guard: pooled held-out PR must not fall with a 95% interval entirely below zero, the Phase 332c rule.

## Stages and cost

* 336a census. Local CPU, read-only RCSB queries, free. The stage 1 census read 78,855 entry compositions
  in 38 s, so the full PDB is minutes of query time, not hours.
* 336b mining. Local CPU. Structure downloads and P2Rank for the apo side of the strict rule, which is the
  wall-clock cost. Capped by a budget decided from the census count.
* 336c featurisation. GPU kernels, ESM2-3B plus the three frozen language models, the released code.
* 336d expanded CV. GPU kernels, 8 seeds by 4 folds at the measured 1.25 min per fit on the current pool.
* 336e only if 336d clears the bar: strict-114, the held-out test sets, and the two prospective sets.

The weekly GPU quota is not to be circumvented; 336c and 336d wait for it.
