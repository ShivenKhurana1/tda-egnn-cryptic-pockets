# Phase 356 pre-registration: is the Boltz trunk inferring the site, or recalling it?

Written and committed before the kernel runs. Phase 355b found that Boltz-2's trunk single representation adds
+0.0572 pooled PR (+17.4%) on top of frozen ESM2-650M, and Phase 355c's three controls established that the gain is
residue-level rather than capacity, chain-level statistics, or feature marginals. One threat survived both phases
and it is the one that decides whether the route is real.

## The threat

Boltz-2's structural training set runs to a **2023-06-01** PDB cutoff, with an initial-release window extending to
January 2024. CryptoBench's chains and their ligand-bound complexes are overwhelmingly older than that. So the
trunk may not be inferring that a site can open; it may be recalling a holo complex it was trained on. Phase 342 is
why this is not a formality: retrieved homolog sites did find binding sites, and did not pick the right one, so a
signal can be real, residue-level, and still fail to convert. Every arm in 355c was built from the same trunk
features, so that phase was blind to this by construction.

## The instrument

Phase 333's prospective set, 65 strictly cryptic chains, manifest `final333_strict.json`. The relevant property was
checked before this pre-registration was written:

- **Every one of the 65 site-defining holo structures was deposited after Boltz-2's cutoff.** The holo dates run
  from 2024-05-15 to 2026-10-28. Zero fall before 2023-06-01, and zero fall before 2024-01-31 either, so the
  extended release window does not reach them.
- All 65 chains are distinct `cluster95` accessions, so there is no redundancy inside the set.
- The apo structures split naturally: **29 were deposited before the cutoff and 36 after.** Boltz may have seen the
  fold of the first group and has seen neither structure of the second.

Boltz never receives a structure here in any case, only the apo sequence, exactly as in 355b.

## Design

The probe trains on 355b's 186 CV chains and is evaluated on the 65 prospective chains. This is a train and test
split, not the 4-fold CV of 355b and 355c, so absolute PR values will not match those phases and are not comparable
to them. Every comparison in this phase is paired within this phase. The epoch is chosen on an 8 percent carve of
the 186 training chains, never on the prospective set. Test features are standardised with the training mean and
standard deviation. Hyperparameters are otherwise 355b's, unchanged. 5 seeds, 4000 bootstraps drawn over the 65
test chains.

Arms, with the controls carried over so the new split can be sanity-checked rather than trusted:

| arm | columns |
|---|---|
| `esm` | 1280 |
| `both` | 1664 |
| `boltz` | 384 |
| `noise` | 1664 |
| `shuffle_within` | 1664 |

## Primary and gate, fixed now

**`both` against `esm`, pooled PR on the 65 prospective chains, +5% relative with the 95% chain bootstrap excluding
zero.** The same bar 353a, 354, 355b and 355c used.

The two outcomes, with their consequences written down before the numbers exist:

- **Pass.** 355b's gain survives on proteins whose site-defining complexes Boltz-2 cannot have trained on. Together
  with 355c that leaves no identified confound, and the project's first open route since Phase 330 is real. Stage 2
  follows: extract the trunk for all 940 CV chains and the test sets, roughly 31 h of T4 time, put the features
  into the EGNN as node features, and measure the real CV gate and strict top-3.
- **Fail.** The gain is a property of this benchmark and not of the protein. The route closes the way Phase 342
  closed, and 355b becomes a documented contamination finding rather than a lead. This would be worth stating
  plainly in the write-up, because it would be the second time an apparently strong structural signal turned out to
  be retrieval.

## Secondary, descriptive only

The delta within the 36 apo-unseen chains against the delta within the 29 apo-seen chains. If recall of the fold
drives the result, the apo-seen group should show the larger gain. With 29 and 36 chains the intervals will be wide;
this is a gradient to look at, not a gate, and it is declared as such now so that a favourable split cannot be
promoted to a finding afterwards.

## What this phase cannot do

It cannot exclude memorisation of a **homolog's** holo complex. Boltz-2 trained on essentially the whole pre-2023
PDB, so most proteins have some relative with a pre-cutoff ligand complex, and no temporal split can remove that.
The partial answer already exists and is not from this phase: Phase 342 measured homolog-site retrieval directly and
it did not pick the right site, so if the trunk succeeds here it is doing something retrieval could not.

It also says nothing about strict top-3, which stays 0.693 until features enter the real pipeline.

## Cost

65 Boltz runs at a median 168 residues against 355b's median 283, so under 355b's own 119 s median per chain, call
it 2 h with a 7 h guard. Plus ESM caching for 251 chains and five probe fits per arm.
