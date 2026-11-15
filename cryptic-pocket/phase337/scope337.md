# Phase 337: can an independent candidate generator raise the existence ceiling?

## Why this is the only question left

Phases 331 (pocket ranking), 334 (a pocket term in the loss), 335 (pocket geometry and re-centring) and 336 (more strictly
cryptic training supply) are all null, and all four cap in the same place. The reason they cap together is structural: every one
of them changes how candidates are *selected*, and the candidate pool itself is generated from the model's own per-residue
probabilities. Candidate existence and the probability map are the same object, so nothing downstream of the probabilities can
reach a site the probabilities never propose.

The target decomposes as

    strict top-3 = (a candidate within 8 A exists at all) x (selection puts it in the top 3)

and on the strict 114 those terms are 0.825 (Phase 331a, K = 100) and 0.693 / 0.825 = 0.840. Perfect selection inside the
current pool therefore lands at 0.825, and the best label-free mechanism anyone has measured in the geometry family lands near
0.73 (Phase 335). So the project's goal of 0.80 needs about 87% of all oracle headroom from the selection side, which four
independent attempts have now failed to move at all.

Raising the first term is the untested route. A generator that does not read the model's probabilities proposes pockets the
probability map never proposes, and it is the only thing that can move the ceiling rather than redistribute what is under it.

## What is already on disk

`p327_records.pkl` carries, per chain, the model probabilities `p`, the labels `y`, the residue centroids `cen`, and `p2k`, the
per-residue pocket assignment from P2Rank 2.5.1 run on the apo structure. Phase 327 used those P2Rank pockets as a ranking
baseline, in their own order and re-ranked by the model, and both lost to the grown pockets. What was never measured is the
union, and never at all as an existence question rather than a ranking one. Stage 1 therefore costs minutes of CPU and no
downloads.

## The honest weakness of stage 1, recorded before it runs

Strict crypticity in this project is *defined* by apo P2Rank probability at the site, mean below the Phase 327b threshold
0.06255. The strict 114 are therefore selected to be exactly where apo P2Rank is unconfident, so apo P2Rank is the weakest
possible member of the independent-generator family on this set, and stage 1 measures the floor of the route rather than its
potential. The reason it is still informative is that existence asks only whether a candidate exists at any rank, not whether
P2Rank scored it well, and a low-scoring P2Rank cavity at the right place still counts.

The informative extension, stage 2, runs the same detector on structures that were not selected against: the Phase 321a
ligand-free PDB siblings and the Phase 322a AlphaFold model, whose cavities carry no circularity with respect to the apo label.
That is the version of the route that could actually work, and it costs structure downloads plus local P2Rank runs, CPU only.

## Stages

1. Union existence from the records alone. Grown pockets at K = 30 (the shipped configuration) and K = 100 (the ceiling),
   P2Rank alone, and the union, on the strict 114 and on the 760 CV chains, with pool sizes reported beside every number
   because a larger pool buys existence that selection then has to pay for.
2. Conditional on the stage 1 gate: P2Rank on the siblings and the AlphaFold model, pockets transferred to apo residue
   numbering, union existence re-measured.
3. Conditional on stage 2: scoring the union pool, which is the Phase 331 problem again but over a pool that contains the
   answer more often.

## Cost

Stage 1 is minutes of local CPU. Stage 2 is a few hundred structure downloads and local P2Rank runs, hours of CPU, no GPU and
no Kaggle quota. Stage 3 would need GPU and is not authorised by this scope.
