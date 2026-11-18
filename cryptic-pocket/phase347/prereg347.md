# Phase 347 pre-registration: can the tool tell a user which reliability row applies to their protein?

Written before any number in this phase is computed.

## The gap Phase 346 left

Phase 346 showed the shipped pocket confidence is calibrated on post-cutoff data and produced a table a user can act on.
The table has two columns. At a top-pocket confidence of 0.5 or more, top-3 success was 0.781 on 65 strictly cryptic
chains and 0.904 on 150 borderline-cryptic ones. A user holds one protein and does not know which column applies, and
the column boundary was drawn with the answer in hand, from the P2Rank probability averaged over the true site
residues (the Phase 327b crypticity scale). So the table as published is honest but incomplete: it tells a user the
range their protein falls in, not where in that range.

The tool already computes a quantity meant for exactly this, the Phase 327 open/closed call: a candidate pocket is
`open` when the mean P2Rank 2.5.1 probability over that pocket's own residues in the input structure exceeds 0.063, and
`closed` otherwise. It needs no labels. The question is whether it recovers the split the two columns represent.

## The claim under test

Among chains in the stratum a user would act on, the open/closed call on the top candidate pocket separates the two
reliability regimes: chains whose top pocket is called `open` succeed at the borderline rate, chains called `closed` at
the strictly cryptic rate.

## Instrument

The 215 chains of Phase 346, pooled: the 65 strictly cryptic prospective chains of Phase 333 and the 150 borderline
held-out chains of Phase 345, every one with its ligand-bound structure released after the model's training data. The
pockets are the shipped ones (`group_pockets` with its defaults), the confidence is `calibrate(score, "pocket")`, and
the open/closed call is computed exactly as `pipeline.py` computes it: P2Rank 2.5.1 with the default model on the apo
structure, per-residue probabilities keyed by author residue number and insertion code, missing residues counted as
0.0, averaged over the pocket's residue indices, open above 0.063. The 65 reuse the P2Rank output frozen in
`p2rank333.json`; the 150 are run with the same bundled P2Rank 2.5.1.

## Endpoints

**Primary.** Among the chains whose top pocket carries a confidence of 0.5 or more, the difference in top-3 success
between those whose top pocket is called `open` and those called `closed`. Unpaired bootstrap of the difference, 20,000
draws, chains resampled within each group. The 0.5 cut is not chosen here: it is the top pre-registered bin of Phase
346, the only row with enough chains to act on.

**Pre-registered decision.** If the interval excludes zero in the direction open above closed, the call recovers the
split and the tool will print the reliability figure for the matching regime. If the interval includes zero, the call
does not refine the table, and the tool will print the conservative figure, the strictly cryptic one, and say in one
line that the open/closed call does not sharpen it. Either outcome ships; the phase decides which.

**Secondary, declared now.** The same difference over all 215 chains regardless of confidence. The agreement between
the call on the top pocket and the label-based crypticity of the chain, as a 2x2 table, which says whether the call is
measuring what the columns were drawn from. Top-1 as well as top-3. The rate at which the call is `closed` in each
population, since the tool's existing README quotes 52% and 10% on true sites and a predicted pocket is not a true site.

## What would make this phase useless

If almost every top pocket in both populations receives the same call, there is nothing to condition on, and the result
is a statement about the call's dynamic range on predicted pockets rather than about reliability. That outcome is
reportable as it stands and would still settle what the tool should print.
