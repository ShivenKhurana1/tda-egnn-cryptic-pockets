# Phase 343 pre-registration: can a co-folding model find the cryptic site

Written before any prediction was made. Everything runs on Kaggle.

## The question

Phases 331 to 342 closed every route that reuses this project's own information: the model's probabilities, P2Rank's apo
geometry, the training supply, the labelling ligand's chemistry (Phase 341) and the recorded binding sites of every structural
relative in the PDB (Phase 342). Each of those finds binding sites and none of them picks the labelled cryptic site out of the
protein's other real sites.

A co-folding model is the one tool class this project has never used. Boltz-2 predicts a protein-ligand complex from sequence and
ligand, moving the backbone as it goes, so it answers a different question with a different prior: not "which residues look like
a site" but "where does this molecule actually sit". If the answer is "at the cryptic site", then a generative complex model
solves the problem this project could not, and that is worth knowing whichever way it falls.

## Why the prospective set and nothing else

Boltz-2 trained on PDB structures released before 2023-06-01. Every holo structure in the Phase 333 prospective set was released
between 2024-05-15 and 2026-10-28, so none of these complexes is in its training data, exactly as none is in ECLIPSE's. Running
this on CryptoBench or the strict 114 would be meaningless, since Boltz-2 has memorised those complexes.

What Boltz-2 may have seen, and ECLIPSE has not, is liganded structures of relatives. That is the same contamination the Phase 342
deploy arm carried, it is realistic for deployment, and it is noted here rather than corrected.

## Scope, fixed here because GPU time is the constraint

The 20 chains with the shortest sequences among the Phase 333 primary 28 (the pool_late-clean set). The rule is mechanical and the
reason is runtime: co-folding cost grows with length, and the longest chains risk exhausting a T4. Short chains are easier for
both methods, so the comparison stays honest by being **paired**: ECLIPSE is scored on exactly the same 20 chains, and the
contrast between the two methods is what is reported, never a co-folding number against a published ECLIPSE number.

The GPU budget is one kernel session. Predictions are saved per chain as they finish, so a timeout still leaves usable results,
and the analysis runs over whatever completed with the count stated.

## The comparison, made exactly parallel

Boltz-2 receives the apo chain's sequence and the holo ligand's CCD code. It never receives a structure, a pocket, a site or any
coordinates, so it has strictly less information about this protein than ECLIPSE, which reads the apo structure.

* Boltz-2's predicted site = the residues whose heavy atoms lie within 4.5 A of the predicted ligand, the project's own site
  cutoff. Residue indices are shared with ECLIPSE because the sequence given to Boltz-2 is the parsed apo chain, so no structural
  alignment is involved anywhere.
* Hit = the centroid of those residues, taken in the **apo** coordinates, lies within 8 A of the true site centroid, which is the
  Phase 327 pocket criterion unchanged.
* ECLIPSE on the same chains: success@1 and success@3 over the shipped candidate pockets (Phase 327 grow, K = 30, 12 A).

PRIMARY: Boltz-2 hit rate against ECLIPSE success@1, paired over chains, with a bootstrap interval on the difference. ECLIPSE's
success@3 is reported beside it, and a co-folding model returning one pose is compared with ECLIPSE's single best pocket, which
is why success@1 is the primary and success@3 is context.

SECONDARY: residue-level precision, recall and Jaccard of the predicted site against the true site; and whether Boltz-2's own
confidence outputs separate its hits from its misses.

## Decision rule

* If Boltz-2 beats ECLIPSE's success@1 with an interval clear of zero, co-folding is the route and the next phase is to use it as
  a pocket scorer over the full prospective set and then the strict instrument.
* If it does not, the route is closed at the cost of one GPU session, and the result is still worth reporting: a current
  co-folding model, given the correct ligand, cannot localise a cryptic site that it has not seen.
* Either way the numbers go in the record. No threshold here is tunable after the fact, and the 20 chains are fixed by the length
  rule before any of them is run.

## Recorded in advance

Boltz-2 is given the true ligand, which is an oracle in the same sense as Phase 341, so its number is an upper bound for a
deployed use where the chemotype is unknown. The honest expectation is that it does well on proteins whose fold has liganded
relatives in its training data and poorly on genuinely novel cryptic sites, which would reproduce the Phase 342 pattern from a
different direction. A clear win would overturn the project's conclusion, and that is the outcome this phase is designed to be
able to detect.
