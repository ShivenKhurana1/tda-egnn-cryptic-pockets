# Phase 340 scope: the single-chain input, measured before anything is built

Phases 331 to 338 closed six routes to a higher strict top-3 number, and all six shared a property: they re-selected or re-scored
candidates derived from the model's own per-residue probabilities on one chain. None of them changed what the model is allowed to
see. The case studies in Phase 339 surfaced a weakness of a different kind, and it is the only lead the project has that is not a
variation on the closed six.

## The observation that started this

Radiprodil, the named-compound case, binds the NMDA receptor in the cleft between the GluN1b and GluN2B subunits. In the holo
structure the drug contacts 15 residues of the labelled chain and 10 residues of its partner. ECLIPSE scores one chain in
isolation, so two fifths of that pocket is not in its input at all. The model still ranked the site above P2Rank (0.717 against
0.530), but no site residue reached the top 20 and all three candidate pockets were 14 A or more away.

Tad1 showed a milder version of the same thing: its cGAMP site is partly shared with the second subunit of the dimer, 8 residues
against 17, and there the model still found it.

## The hypothesis

Sites that form between chains are systematically harder for a single-chain model, and some part of the gap between 0.930
candidate existence and 0.693 realised top-3 success is made of them. If that is true, it is the first mechanism this project has
found that adds information rather than rearranging what it already has.

## Stage 1, the precheck. CPU, no model run, decisive

For each of the 65 Phase 333 prospective chains, from the holo structure and the ligand the manifest names:

* `external fraction` = residues contacted by the ligand that lie on a chain other than the labelled one, over all residues it
  contacts. Zero means the site belongs entirely to the labelled chain.
* Those are joined to the quantities already computed: per-protein ROC-AUC, P2Rank's AUC on the same residues, and whether a top-3
  candidate pocket from the shipped configuration lands within 8 A of the site centre.

Reported: the distribution of the external fraction, and AUC and pocket success split at an external fraction of 0.25, with
bootstrap intervals over proteins and the difference between the two groups.

**Gate for stage 2, fixed here before the measurement runs.** Interfacial sites must be both common enough and worse enough to
matter: at least 12 of the 65 chains above an external fraction of 0.25, and a top-3 pocket success on that group at least 0.15
below the rest, with the difference interval excluding zero. If either half fails, the route is closed at a cost of CPU minutes
and that is recorded as the answer.

A null here is a real result, not a failed attempt: it would say the single-chain input is not what separates 0.693 from 0.930,
and it would close the last mechanism the project has.

## Stage 2, if the gate passes. Inference only, no retraining

The cheap form of the fix, which can be tested without touching the model: run the released model on every protein chain of the
apo assembly, place all residues in assembly coordinates, and group candidate pockets over the pooled residue set rather than over
one chain. Per-residue probabilities stay exactly as they are, so the model is never asked for something it was not trained to do;
what changes is that a candidate pocket can now span an interface, which the current grouping cannot express at all.

Two things must be held fixed for the comparison to mean anything: the labelled site centre stays defined by the labelled chain's
residues, as in every earlier phase, and the hit radius stays 8 A. Adding partner residues moves pocket centres toward the
interface, so this can hurt as easily as it helps, which is the point of running it.

Endpoint: top-3 pocket success on the interfacial subset, with the whole set reported beside it. Bar: the project's standing +0.02
on the full set, or a gain on the interfacial subset whose interval excludes zero. Cost: one Kaggle kernel to featurize and score
the partner chains, bounded by the number of partners the 65 assemblies carry, which stage 1 counts.

Retraining the model on multi-chain inputs is not in scope. It is the expensive version of the same idea and it is only worth
discussing if the free version moves the number.

## Stage 1 result, and an amendment recorded before the powered run

Stage 1 ran on the 65 prospective chains, holo side, exactly as specified.

```
65 chains; external fraction >= 0.25: 12; median external fraction 0.000
interfacial   n 12  AUC 0.722 CI 0.614-0.825  top-3 success 0.333 CI 0.083-0.583
single chain  n 53  AUC 0.766 CI 0.698-0.831  top-3 success 0.623 CI 0.491-0.755
interfacial minus single chain, top-3 success: -0.289 CI -0.577 to +0.017
interfacial minus single chain, AUC:           -0.044 CI -0.172 to +0.079
GATE: at least 12 interfacial True (12); deficit at least 0.15 with interval below zero False -> stage 2 DOES NOT RUN
```

The gate fails, and it fails on the half that cannot be argued with: the point estimate is a deficit of nearly half the success
rate, but with twelve chains the interval runs from -0.577 to +0.017 and includes zero. Stage 2 does not run on this evidence.

Stage 1b asked a second question that stage 2 would have depended on anyway: whether the partner chain is even present in the apo
entry the tool is given. Of the 12 interfacial chains, 8 have a partner chain within 6 A of the site in the apo structure, and 7
of those 8 are current misses. A fix that converted every one of them would gain 7 of 65, or +0.108, on this set. That is not
zero, which is why the question is being powered rather than dropped.

Stage 1b also showed that the apo-side measure cannot substitute for the holo-side one. Requiring 3 partner residues within 6 A of
the site in the apo entry flags 24 of the 65 chains but catches only 8 of the 12 that are really interfacial, with 16 chains
flagged that are not, and the success split it produces is 0.500 against 0.610. A partner chain near the site in a crystal is
usually a crystal contact. Any powered measurement therefore has to use the holo ligand, as stage 1 did.

**Amendment: stage 1 is repeated on the project's own instrument before stage 2 is reconsidered.** CryptoBench records the holo
entry, chain and ligand for every chain in the labelled set, so the stage 1 measurement can be made on the 942 CryptoBench chains
(760 cross-validation, 166 other test, 16 strict test) whose top-3 pocket outcomes are the instrument every phase since 327 has
used. That is fifteen times the chains at no new modelling cost. The 98 benchmark cryptic chains of the strict 114 are left out
unless their ligand records turn up, and their absence is reported.

The gate is carried over unchanged rather than loosened after a near miss, and its magnitude half is derived rather than picked:
closing a deficit `d` on an interfacial share `s` can gain at most `s * d` overall, so against the project's standing bar of +0.02
and a share near 0.18, `d` must be about 0.11 or more before a fix is worth building. The threshold of 0.15 stays, with the share
measured on the larger set replacing 0.18 in that arithmetic.

**Gate for stage 2, on the 942:** at least 100 chains with an external fraction of 0.25 or more, and a top-3 pocket success on
them at least 0.15 below the rest, with the difference interval excluding zero. If the deficit is real but smaller than 0.15, that
is recorded as a measured limitation of the method and stage 2 still does not run, because the arithmetic above says it cannot pay
for itself.

Provenance note: `p327_records.pkl` was removed in the storage cleanup and is rebuilt from the Phase 322b and 322e kernel outputs
by `phase327/records327.py`, the same recovery route Phase 339 used, with the staged apo structures and P2Rank output that the
cleanup deliberately kept.

## Powered result, and the decision

`powered340.py`, 940 of the 942 chains scored (2 skipped for a missing ligand copy), the same measurement and the same gate.

```
all        940 chains, interfacial 15 (1.6%)
  top-3 success  interfacial 0.333 [0.133, 0.600] | rest 0.711 [0.683, 0.741] | difference -0.378 [-0.600, -0.121]
  per-protein AUC interfacial 0.726 | rest 0.866 | difference -0.140 [-0.253, -0.032]
cv         759 chains, interfacial 12 (1.6%): top-3 difference -0.367 [-0.621, -0.093], AUC -0.127 [-0.253, -0.012]
test other 165 chains, interfacial  3 (1.8%): top-3 difference -0.451 [-0.827, +0.198]
strict      16 chains, interfacial  0
GATE: at least 100 interfacial False (15); deficit at least 0.15 with interval below zero True -> stage 2 DOES NOT RUN
maximum gain if the deficit were closed entirely: share 0.016 x deficit 0.378 = +0.006 on the full set
```

The two halves of the gate swapped places, and the result is more interesting than either outcome would have been alone.

**The deficit is real.** With fifteen interfacial chains instead of twelve, the interval no longer includes zero: a site that is at
least a quarter on another chain is found in the top 3 for 0.333 of chains against 0.711 for the rest, and its per-protein AUC is
0.140 lower, both intervals excluding zero and both agreeing in sign and size with the prospective measurement (-0.289 and -0.044
there). This is the first confirmed mechanism behind the project's misses. Every earlier phase found that selection among
candidates is what fails; this one names a reason the candidates are wrong in the first place, and it is a reason the model cannot
do anything about, because the missing part of the pocket is not in its input.

**It cannot move the number.** Only 1.6% of the labelled set is interfacial, and none of the 16 strict CryptoBench test chains is.
Closing the deficit entirely would gain 0.006 on the instrument. The pre-registered count threshold fails, the derived arithmetic
agrees with it, and stage 2 does not run. Building assembly-aware inference would be building for a case the benchmark contains
almost none of.

**The benchmark is the thing that is unrepresentative, not the measurement.** The prospective set, built from the PDB by this
project's own rule with no curation of what the ligand may touch, is 18.5% interfacial. CryptoBench is 1.6%. The difference is
+0.169 with a 95% interval of +0.078 to +0.266, Fisher p = 1.6e-08. Whether CryptoBench filters such sites deliberately or
excludes them by construction is not something this measurement can say. What it does say is that the labelled set differs from
the PDB on exactly the axis where the model is weakest, that the strict instrument is blind to it, and that a user pointing the
released tool at a real target meets interfacial sites about one time in five and loses about 0.38 of top-3 success when they do.

The honest summary is that this is a confirmed limitation rather than an available improvement. It is documented in the tool's
README, where it reaches the people it affects, and it is not fixed, because no instrument this project owns could show that a
fix worked.
