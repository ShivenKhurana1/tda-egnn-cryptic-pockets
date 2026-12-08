# Phase 359 scope -- stripped-hetero-group audit of the feature pipeline

## Question

`chain_parse` (tool/crypticpocket/structure.py, the Phase 48 featuriser) keeps the 20 standard amino
acids plus MSE, with a CA, heavy atoms only, of ONE chain. Every hetero group is deleted before any
geometry (Phase 227) or persistence (Phase 48) feature is computed. Crypsis (github.com/juvenalyosa/crypsis)
treats bound cofactors as occupied space for exactly this reason: a deleted NAD/HEM/GDP leaves a
ligand-shaped void that a burial, ray-buriedness, SASA or H1 feature reads as a pocket.

Two directions, and the second is the one that matters for the manuscript:

* (a) PHANTOM CAVITY. A stripped group far from the labelled site leaves a void that is not a site ->
  a false positive the features invite.
* (b) VOID-AS-ANSWER. A stripped group AT the labelled site means the void marks the answer, so the
  geometry/topology features carry information that would not exist for a true apo structure ->
  performance inflated rather than degraded. CryptoBench defines a chain as apo with respect to one
  site and permits other ligands, so this is possible by construction, and the first dataset record
  (1a4u, apo chain B, cryptic ligand NAD) shows the ligand class is exactly the class at issue.

## Stage 1 (this file's run; local CPU, no model, no GPU)

Exposure only. For each of the 942 ingested CryptoBench chains (700 train / 60 val / 182 test;
cryptobench_pdb_chains.txt), from the staged mmCIF in phase325/stage:

1. `chain_parse` for the scored chain, giving the per-residue heavy atoms the features actually see.
2. Every hetero group in the first model, all chains, water excluded, >= 6 heavy atoms (the
   `hetero_atoms` rule), excluding resnames the filter keeps (MSE). Classified as
   additive / glycan / modres / cofactor by curated resname sets.
3. Per group: mean count of scored-chain heavy atoms within 8 A of each of its atoms (enclosure --
   a buried cofactor leaves a cavity, a surface glycan leaves a dent), and min distance to the chain.
4. Per residue: min distance to each class of stripped atoms.
5. Labels: union of `apo_pocket_selection` over the records whose `apo_chain` is the scored chain.
   Measured: P(label | residue within 5 A of a stripped cofactor) against the chain's base rate, and
   whether a stripped group's resname matches that chain's own labelled ligand (direction b).

## Kill criterion, fixed before the run

If fewer than 5% of chains carry a buried stripped cofactor (enclosure >= 25) within 5 A of the
scored chain, AND the label-enrichment interval includes 1.0, the confound is not material and
stage 2 is not run.

## Stage 2 (only if stage 1 passes; not authorised by this scope)

Join against per-residue probabilities to test whether errors concentrate at stripped groups. The
headline dumps (phase322e_all_preds.pt, phase322b_cv_preds.pt) are gitignored and not on this disk,
so stage 2 needs either those artifacts from Kaggle or a local CPU re-score with tool/predict.py.
