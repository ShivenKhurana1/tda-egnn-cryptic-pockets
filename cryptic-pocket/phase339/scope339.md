# Phase 339 scope: case studies on the prospective set

Written before any per-residue prediction was looked at, and before any figure existed. Phases 331 to 338 closed every route to the
80% strict top-3 target that reuses the model's own probabilities, so the remaining work is to present what is confirmed. The
pre-registered evidence is the Phase 333 set-level result. What it does not do is show a judge, or a reader, what a single
prediction looks like. That is what this phase adds, and it adds nothing else.

## What a case study is and is not

A case study here is an illustration of a prediction that the Phase 333 numbers already cover. It is not evidence. No statistic in
this phase is new, no threshold is tuned on it, and no claim in the project rests on it. Individual proteins are selected after the
fact, which makes them unusable as evidence by construction, so the selection rule is written down here instead of being left
implicit.

## What was already seen before this document was written

Honesty about the order of operations, because selection cannot be blind and pretending otherwise would be worse than saying so.

* Per-protein ROC-AUC for the model and for P2Rank on the 28 primary chains, from `phase333_summary.json` (`rows`), which is what
  any selection rule has to read.
* The manifest facts: apo and holo PDB IDs and release dates, ligand identity and mass, site residues, number of residues, the apo
  mean P2Rank probability that defines strict crypticity, and the homology flags.
* PDB entry titles and UniProt names, fetched for the shortlist in order to describe the biology correctly.

Not yet seen, and therefore not used in selection: per-residue probabilities, residue ranks, candidate pockets, pocket distances,
calibrated values, any figure.

## Selection rule, fixed here

From the 28 chains of the Phase 333 primary set (holo structure released after the training cutoff, no `pool_late` homology hit):

1. **Clean wins.** Of the chains with no detectable homolog anywhere in training (`pool_any` false, `cb_any` false, `leak30` false),
   the three with the largest per-protein AUC margin over P2Rank. This is mechanical: the rule picks the proteins, not taste.
2. **One named-drug win.** The chain whose holo ligand is a named clinical-stage or published chemical-probe compound, with the
   largest margin, reported with its homology flags whatever they are. A fragment or a nucleotide shows the method works; a named
   compound shows what the method is for.
3. **Two misses.** The chain with the largest negative margin against P2Rank, and the chain with the lowest model AUC. If one chain
   is both, the next lowest AUC joins it. Misses are not optional here: a case-study section that shows only successes is an
   advertisement.

Overlap between rules is resolved by reporting the chain once under the first rule that selects it.

## What is reported per case

Facts, from the recovered predictions and the existing manifests, with no new fitting:

* The protein, what it does, and why the pocket matters, from UniProt and the PDB entry titles.
* The timeline: apo deposition date, holo release date, and the gap, since the gap is the part that cannot be faked.
* Why the site counts as strictly cryptic: the apo mean P2Rank probability against the Phase 327b threshold of 0.06255.
* Model per-protein AUC against P2Rank's on the same apo structure and the same residues.
* The rank of each site residue in the model's ordering, how many site residues reach the top 20, and the same for P2Rank.
* The candidate pockets the shipped tool configuration returns (Phase 327: grow, K = 30, 12 A, top 3), each pocket's distance to the
  site centre, and the tool's own calibrated pocket confidence.
* The homology flags, including the best identity found in the pretraining pool, so a reader can see what the model had to work
  from.

## Provenance of the predictions

The per-residue predictions for the 65 prospective chains were not on disk: the tensor was a Kaggle kernel output, untracked, and
removed in the storage cleanup. It was recovered by downloading the output of `blackpearls1/phase333d-prospective-inference` and
re-running `phase322/allavg_preds.py` and `analyze333.py` on it. The recovered file reproduces every headline Phase 333 number
exactly (primary AUC 0.742, CI 0.643 to 0.832, P2Rank 0.640, difference +0.103, 24 of 28), which is recorded as the check that the
recovery is the same object the prereg scored. No GPU was used and no model was re-run.

## Cost

CPU minutes. The apo structures arrive with the kernel output, the pocket grouping is the tool's own function, and the figure is
matplotlib.

## Amendment, after the first seven cases were written

Two further cases were asked for. Adding cases after seeing results is exactly where cherry-picking enters, so the extra rule is
written here before the two chains are named, and it is as mechanical as the first three:

4. **Breadth.** The chain with the highest model AUC in the primary set, and the chain with the largest margin whose protein is
   human, each skipped if an earlier rule already selected it. Organism comes from UniProt, not from the author.

The second half of that rule exists because four of the first seven cases are bacterial, viral or rodent proteins, and a reader
judging a method meant for human drug discovery is entitled to see it on a human target chosen by rule rather than by taste. Both
chains are reported with their homology flags whatever those turn out to be, as in rule 2.
