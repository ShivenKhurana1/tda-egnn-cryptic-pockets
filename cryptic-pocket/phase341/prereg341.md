# Phase 341 pre-registration: the ligand-complementarity oracle

Written before any feature was computed and before any model was fitted.

## The question, and why it is not one of the six closed routes

Phases 331 to 338 closed ranking, objective, geometry, supply, candidate generation and trained selection. Every one of them
varied information that is a function of the apo structure and the model's own probabilities. Phase 326 says the misses are the
model ranking another real site above the labelled one, and Phase 312 says that handing the model the true open structure does not
fix them, so the closed conformation is not the missing variable either.

What the model has never been told is **what it is looking for**. The task as posed is "which residues bind a ligand", with no
ligand named, while the label was created by one specific ligand that the dataset records and the project throws away.

This phase does not build a ligand-conditioned model. It measures whether one could work, by giving a pocket scorer the true
ligand, which is an oracle and is stated as such everywhere: any gain here is an upper bound on a deployed model that has to guess
the chemotype, and a null here closes the route without a GPU.

## Instrument, unchanged from Phase 338

Same union candidate pools (grown K = 100 top 10, plus P2Rank's apo pockets, merged at Jaccard 0.5), same 1040 chains, same 5-fold
cross-validation by chain over the 760 CV chains, same baseline (the Phase 327 summed-probability order, CV top-3 success 0.695),
same adopt bar of +0.02, same Phase 327 guard (mean top-3 pocket size at most 25, pooled site precision at least 0.8 times the
plain top-20 residue precision), and the same single report on the held-out groups afterwards whichever way the decision goes.

## The one thing that changes

Each chain's labelling ligand is read from the project's own records: CryptoBench's main holo entry for the CV and test chains
(`phase276/cryptobench_dataset.json`), and `phase277/cryptic_entries.json` for the 98 benchmark cryptic chains. Its chemistry comes
from the RCSB chemical component SMILES through RDKit: heavy atoms, molecular weight, hydrogen-bond donors and acceptors, topological
polar surface area, Crippen logP, rotatable bonds, aromatic rings, formal charge, halogen count.

A ligand descriptor is constant within a chain, so it cannot change a within-chain ranking on its own. Only interactions between
ligand chemistry and pocket chemistry can, and those are the features this phase adds:

* size fit: `log(pocket voxels / (20 A^3 x heavy atoms))` and its absolute value
* packing per ligand atom: `log(nbr / heavy atoms)`, and `lsize - log(heavy atoms)`
* hydrophobic match: `hyd x logP`
* polar match: `pol x (donors + acceptors) / heavy atoms`
* charge match: `chg x formal charge`
* aromatic match: `aro x aromatic rings`
* burial for size: `depth x log(heavy atoms)`
* surface character: `vox_atom x TPSA / heavy atoms`

## Arms

* `A` (control): Phase 338's protein-only feature set A. This reproduces Phase 338 and proves the harness is the same instrument.
* `A+LX` (PRIMARY): A plus the interaction features above.
* `LX`: the interaction features alone, to see whether the signal is in the interactions rather than carried by A.
* `A+LIG` (harness check, not an arm to adopt): A plus the raw ligand descriptors with no interaction. These are constant within a
  chain, so this arm must land on A's number. If it does not, the harness is leaking chain identity and the phase is void.

Each with logistic regression and with the Phase 331 gradient-boosting configuration, as in Phase 338.

## Decision rule

PRIMARY: CV top-3 pocket success of `A+LX` against the measured baseline, adopt bar +0.02, with the Phase 327 guard. Tie-break
towards the smaller feature set within 0.005, as in Phases 331b and 338. Reported once on test other (166) and strict (114)
either way.

SECONDARY, model-free, because a fitted model can hide a small signal: for every chain whose pool contains a hit, the hit pocket is
compared with the chain's best-scoring non-hit pocket on each interaction feature, paired across chains, with a Wilcoxon test and
Holm correction over the nine features. This answers whether the information exists at all, independently of any fit.

## Recorded in advance

The prior is genuinely uncertain, which is why this is worth running. In favour: this is the first signal in the project that is
not a function of the apo structure, and the labelled site is the site this exact ligand chose, so if coarse complementarity
carries anything, it should carry it here. Against: Phase 338 showed that a fitted scorer with labels does no better than summed
probability over the same pool, and residue-level descriptors are a crude stand-in for atomistic recognition.

The limit of a null is stated now so it cannot be overstated later. A null means that complementarity computed from residue-class
composition and pocket volume does not separate the true site from the decoys. It does not mean that atomistic docking or a
learned ligand-protein interaction model would fail, and it does not rule out a ligand-conditioned model that learns its own
interaction representation. It does mean that the cheap version of the idea is dead and that the expensive version would be
starting without evidence.

## Result

`oracle341.py` on Phase 338's own pools (the same `p338_feats.pkl`, 14,300 pockets over 1040 chains). Three chains are dropped
because RDKit cannot build their ligand (MO7 and REP are metal clusters, ICA is an obsolete component with no entry), leaving
1037: cv 758, test other 166, strict 113. The strict baseline on those 113 is 0.699 rather than 0.693 on 114.

```
baseline (Phase 327 K30 summed order) CV success@3 0.695; adopt bar 0.715
  A      logistic 0.690 (-0.005) | A      gbm 0.687 (-0.008)      protein-only control, reproduces Phase 338
  A+LX   logistic 0.689 (-0.007) | A+LX   gbm 0.693 (-0.003)      PRIMARY
  LX     logistic 0.683 (-0.012) | LX     gbm 0.687 (-0.008)      interactions alone
  A+LIG  logistic 0.691 (-0.004) | A+LIG  gbm 0.690 (-0.005)      harness check
  harness check: A+LIG minus A = +0.0013 logistic, +0.0026 gbm, about zero as required
PRIMARY best ('A+LX', gbm) CV 0.693 against bar 0.715: NOT ADOPTED
  test other @3 0.783 vs 0.777 (+0.006 [-0.024, +0.036]); @1 0.542 vs 0.572 (-0.030)
  strict     @3 0.699 vs 0.699 (+0.000 [-0.062, +0.062]); @1 0.504 vs 0.504 (+0.000)
```

The primary is null, and on the strict set it is null to three decimal places: knowing the exact molecule that made the label
changes nothing about which pocket is ranked first, second or third.

The secondary says why, and it is more interesting than the primary. The information is there, and it is far too weak to use.
Comparing each chain's hit pocket with its best-scoring decoy, paired over chains and Holm corrected over the nine interaction
features:

* hydrophobic match (`hyd x logP`) separates on CV: 0.151 against 0.082, p 0.00037, Holm 0.0037, and the hit pocket wins on 55.9%
  of chains.
* polar surface per ligand atom (`vox_atom x TPSA / heavy`) separates on both: CV Holm 0.016, strict Holm 0.021, and on the strict
  chains the hit pocket wins on 64.8%, the largest single effect in the phase.
* size fit, the feature most people would bet on, does nothing at all: p 0.64 on CV and 0.38 on strict. A pocket being the right
  size for the ligand carries no information about whether it is the right pocket.

So complementarity between a pocket and the true ligand discriminates the site from its best decoy at a rate of 55 to 65%, where
a scorer needs something close to 90% to change a top-3 list that is already right 70% of the time. The signal is real and an
order of magnitude too small.

**Decision: the kill criterion fires.** The cheap form of ligand conditioning is dead. The limit stated in advance holds: this
tested complementarity computed from residue-class composition and pocket volume, and a null here does not mean an atomistic
interaction model or a learned ligand-protein representation would fail. It does mean that such a model would be starting with no
evidence from this project that the information it needs is present at a usable strength, and that the one place a signal did
survive on the strict instrument is volume and polar surface, not size matching and not charge.
