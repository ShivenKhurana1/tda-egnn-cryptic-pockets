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

## Result

`blackpearls1/phase343-cofold`, one T4 session: environment build 60 s, 20 chains in 1,995 s, median 100 s per chain. Boltz-2
2.2.1 in its own Python 3.11 environment, MSA from the ColabFold server, one diffusion sample, ligands passed as SMILES from the
RCSB chemical component entries because the newest codes here postdate Boltz-2's bundled dictionary.

```
chain      lig      dist  boltz  ecl@1  ecl@3  prec   rec  conf
2RH2_A     59P       4.5   True   True   True  0.50  1.00  0.75
1FL7_A     NAG      12.2  False  False  False  0.00  0.00  0.84
3MGR_C     A1JKP     2.9   True  False  False  1.00  0.67  0.91
1FL7_B     NAG      13.0  False  False  False  0.00  0.00  0.81
9V9B_A     API       0.5   True  False   True  1.00  0.92  0.95
3QR7_A     PTY      41.6  False  False  False  0.00  0.00  0.83
9O8V_A     HC4       0.5   True   True   True  0.93  1.00  0.95
7UAV_A     1SY       1.0   True  False   True  0.87  0.93  0.85
2QFA_A     A1JXR    27.0  False  False  False  0.00  0.00  0.76
9M2Z_A     A1EMO     1.0   True   True   True  0.95  0.95  0.92
9LRG_AA    C5P       2.1   True  False   True  0.75  1.00  0.95
9ILS_A     ACO       0.7   True   True   True  0.96  0.93  0.94
5V2N_A     H81       3.0   True   True   True  0.75  1.00  0.89
3ZJB_A     A1CA9     4.7   True   True   True  0.57  0.36  0.91
9ZFN_A     AG7       1.3   True   True   True  0.88  0.96  0.93
5E0S_A     A1C9P    24.5  False  False  False  0.00  0.00  0.87
4V8I_BF    ARG      29.0  False  False  False  0.00  0.00  0.76
9Q5E_A     USR       0.0   True  False  False  1.00  1.00  0.97
4V0P_A     A1AL3     2.7   True  False  False  0.71  0.62  0.76
39PC_A     AMP       7.5   True  False  False  0.37  0.78  0.95

Boltz-2 hit       0.700 [0.500, 0.900]
ECLIPSE success@1 0.350 [0.150, 0.550]    success@3 0.500
PRIMARY Boltz-2 minus ECLIPSE@1  +0.350 [+0.150, +0.550]
         Boltz-2 minus ECLIPSE@3  +0.200 [+0.050, +0.400]
median residue precision 0.732, recall 0.848, Jaccard 0.584
Boltz-2 confidence 0.903 when right, 0.811 when wrong
```

**This is the first positive result since Phase 330, and it clears its pre-registered bar.** Boltz-2's single predicted pose
beats ECLIPSE's best pocket by +0.350 and its best three pockets by +0.200, both intervals excluding zero. The domination is
total in the ordering sense: there is no chain where ECLIPSE's top three contain the site and Boltz-2 misses it, while there are
four where Boltz-2 is right and ECLIPSE's top three are all wrong (3MGR RAPTA-C, 9Q5E, 4V0P, 39PC). When Boltz-2 is right it is
usually very right: median residue precision 0.73 against the true site, recall 0.85, and on 9Q5E the predicted site centroid is
0.0 A from the true one.

Its six misses are a recognisable list. Two are the FSH glycosylation labels that Phase 339 identified as an artifact of the
site rule, where both methods fail together. One is a lipid (PTY), one a molecular-tweezer conjugate (A1JXR), one a ribosomal
amino acid site (ARG), and one is ADEP in the ClpP1P2 complex, which is an inter-chain site of the kind Phase 340 measured and
which Boltz-2 cannot see either, since it was given one chain. Dropping the two glycan labels, a post hoc cut stated as such,
Boltz-2 reaches 0.778 against ECLIPSE's 0.389 at rank 1.

## What this does and does not establish

It does not make ECLIPSE wrong, and the comparison is not symmetric in either direction. Boltz-2 is given the true ligand, which
is the Phase 341 oracle advantage and is why its number is an upper bound for any use where the chemotype is unknown. ECLIPSE is
given the apo structure, which Boltz-2 never sees. Boltz-2 has very likely seen liganded relatives of these proteins in training,
the same contamination the Phase 342 deploy arm carried. And this is 20 short chains chosen by a length rule, paired, which is
enough for the interval above and not enough for a general claim.

What it does establish is that the thing this project could not do, pick the right pocket out of a protein's real sites, is done
by a generative complex model that was never trained for cryptic pockets at all. Six phases of nulls said the information needed
for selection was not present in any representation this project had. It was not present in any of them; it is present in a
model that predicts the complex.

The pre-registered decision rule fires: co-folding is the route. The next phase is to use Boltz-2 as a pocket scorer rather than
an oracle, which means running it with probe ligands rather than the true one, over the full prospective set and then the strict
instrument, and that costs GPU that this phase did not spend.
