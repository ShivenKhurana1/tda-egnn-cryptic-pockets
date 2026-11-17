# Phase 344 pre-registration: co-folding without knowing the ligand

Written before any prediction was made. Everything runs on Kaggle.

## What Phase 343 left open

Phase 343 gave Boltz-2 the true ligand and it beat ECLIPSE on matched unseen chains, 0.700 against 0.350 at rank 1, difference
+0.350 [+0.150, +0.550]. That was an oracle, stated as one in advance: a deployed user does not know which molecule will
eventually be crystallised there. This phase removes the oracle and asks the question that decides whether co-folding is a method
or a curiosity: **does a co-folding model find the cryptic site when it is given only generic probes?**

A null here would be as informative as the positive was. It would say that Phase 343's win came from knowing the molecule, not
from the model understanding the pocket, and that would change what Phase 343 means.

## Probes, fixed here

Three, chemically diverse, identical for every protein, chosen before any run and never tuned per target:

* benzene, `c1ccccc1`, the hydrophobic hot-spot probe that cosolvent mapping methods have used for twenty years
* benzenesulfonamide, `NS(=O)(=O)c1ccccc1`, a drug-like fragment carrying a polar warhead
* propan-2-ol, `CC(C)O`, a small polar probe

Three probes is also what makes the comparison parallel: ECLIPSE returns three candidate pockets, so three probe poses are
scored the same way.

## Scope

All 65 Phase 333 prospective chains except any longer than 500 residues, which is one chain (38XX_A, 751 residues) excluded for
T4 memory. 64 chains x 3 probes = 192 predictions, split across two kernels by sorted length so neither hits the session wall,
each saving per chain as it finishes. Whatever completes is reported with its count.

The MSA is fetched once per protein and reused for its other two probes, which saves server time and guarantees the three probes
see exactly the same evolutionary input.

## Endpoints

Everything else is Phase 343's protocol unchanged: predicted site = residues within 4.5 A of the predicted ligand, hit = that
set's centroid within 8 A of the true site centroid in apo coordinates, residue indices shared with ECLIPSE so no alignment is
involved anywhere.

* PRIMARY, the deployable rule: the single probe pose with the highest Boltz-2 confidence, against ECLIPSE success@1, paired over
  chains with a bootstrap interval on the difference.
* SECONDARY, the parallel rule: any of the three probe poses hits, against ECLIPSE success@3, which gives each method three
  answers.
* Reported beside them: per-probe hit rates, whether confidence separates hits from misses, and on the 20 chains Phase 343
  already ran, the oracle hit rate against the probe hit rate, which measures exactly what knowing the ligand was worth.

## Decision rule

The headline claim that co-folding beats ECLIPSE without the ligand requires the primary difference interval to exclude zero. If
it does not, the honest conclusion is that Phase 343's result is a ligand-conditioned result and co-folding replaces neither the
tool nor its benchmark, which will be written exactly that way.

## Recorded in advance

The prior is genuinely open. In favour: Boltz-2 placed the true ligand within 8 A on 14 of 20 chains, and a model that can do
that has located the pocket, not just docked a known key. Against: a probe carries no information about where its target binds,
and the model may simply park small fragments at the most obvious open cleft, which is the pre-formed site rather than the
cryptic one, and that is the exact failure mode every phase since 326 has run into.

Cost: about eight GPU hours across two sessions, which the user authorised for this question.
