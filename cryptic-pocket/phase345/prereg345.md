# Phase 345: the held-out test of Phase 344's confidence handoff

Phase 344 found that ECLIPSE and Boltz-2 probe co-folding are complementary, that Boltz-2's own confidence cannot say which to
trust, and that ECLIPSE's Phase 339 pocket confidence partly can: hand the chain to the probes when ECLIPSE is unsure and
success@3 rose from 0.578 to 0.703 on the 64 prospective chains. That number is not usable as evidence. Five thresholds were
tried on those same 64 chains, the threshold that Phase 339 had fixed in advance did not clear zero, and the ones that cleared
were chosen after seeing the outcomes. This phase tests the rule once, on chains that had no part in choosing it.

## The rule, frozen

Written out in full so nothing can be adjusted later.

1. Run ECLIPSE on the apo chain exactly as the tool ships it: the 8-seed apo probability, `group_pockets` with the shipped
   defaults, candidate pockets ranked by summed probability.
2. Let `c = calibrate(top pocket score, "pocket")`, the Phase 329 calibration as shipped.
3. If `c < 0.45`, the answer is the Boltz-2 probe answer: for the three-guess endpoint, the pockets of all three probes; for the
   one-guess endpoint, the pose of the probe with the highest Boltz-2 confidence.
4. Otherwise the answer is ECLIPSE's own top 3, or top 1.

`T = 0.45` is the smallest threshold whose difference interval excluded zero on Phase 344's 64 chains, and it is the only
threshold this phase decides on. The probes are Phase 344's three unchanged (benzene `c1ccccc1`, sulfonamide
`NS(=O)(=O)c1ccccc1`, propanol `CC(C)O`), one pose each, MSA server on, one MSA per protein reused across its probes. Hit is
unchanged: the predicted site is the residues within 4.5 A of the predicted ligand, and the hit is its centroid within 8 A of
the true site centroid in apo coordinates.

## The instrument, frozen

`instrument345.json`, written and committed before any prediction was run, holds 150 chains. They are Phase 333's mined apo/holo
pairs that were **not** labelled strictly cryptic, restricted to an unambiguous drug-like ligand, at least five site residues
located in the apo chain, and at most 500 residues, then taken in order of P2Rank apo site score so the set is the most
cryptic-like 150 available. One chain per UniProt accession, 150 distinct proteins, length 94 to 498 with median 267, site size
median 16.

Two properties make this a real held-out test rather than a second look at the same data.

* **No overlap with the tuning set.** The 65 strictly cryptic chains of Phase 333, 64 of which set the threshold, are excluded by
  construction and the script asserts it.
* **Boltz-2 cannot have memorised these complexes.** Its PDB training cutoff is 2023-06-01 and every holo structure here was
  released between 2024-05-15 and 2026-11-11. This is the reason the project's usual strict instrument, the 16 CryptoBench test
  plus 98 benchmark cryptic chains, cannot be used for this question at all: their holo structures all predate the cutoff, so a
  probe would be scored on a protein whose bound complex the model has seen, and the probe arm would be inflated by an amount
  nothing in the design could separate out.

## Differences from the tuning population, stated in advance

These sites are borderline cryptic, not strictly cryptic: their apo P2Rank site score sits above Phase 327's 0.06255 open/closed
threshold, between 0.0642 and 0.3081, where the tuning chains were all below it. Post-cutoff strictly cryptic chains are
exhausted, the 65 of them are the tuning set, so this is the closest clean population that exists. A pre-registered secondary
reads the most cryptic third on its own, the 50 chains below 0.1305.

ECLIPSE homology contamination is not screened for the primary read. Phase 333's screen removed 37 of 65 chains, and here the
comparison is paired so both arms see the same proteins: a training homolog makes ECLIPSE look better, which is conservative for
the rule under test. The screen is run anyway and reported as a secondary.

## Endpoints

* PRIMARY: success@3 of the frozen rule against plain ECLIPSE success@3, paired over the instrument, 20,000-sample bootstrap on
  the difference.
* SECONDARY: the same at success@1; the rule at T = 0.40 (Phase 339's pre-fixed value) and T = 0.50; the most-cryptic third; the
  homology-screened subset; per-probe hit rates; whether Boltz-2 confidence separates hits from misses on a second population.

Probes are run only on the chains the rule actually hands over. An unswitched chain contributes exactly zero to a paired
difference, so running probes on it would buy nothing and cost GPU hours.

## Decision rule

The handoff is confirmed only if the primary difference interval excludes zero. If it does not, the honest conclusion is that the
0.703 was a threshold chosen on 64 chains and does not survive contact with new ones, and that will be written exactly that way.

One guard, from Phase 340's lesson about reading a wide interval as a null: if the primary interval is wider than 0.15 either
side, the result is reported as inconclusive for lack of switched chains, not as a null, and the number of switched chains is
reported either way.

## Recorded in advance

The prior is mildly against. The effect being tested is a 0.125 difference estimated on 64 chains with 28 of them switched, which
is the kind of size that regresses hard, and it was selected as the best of five thresholds. In favour: the mechanism is not a
free parameter fitted to noise. Phase 344 measured the two methods disagreeing on 29 of 64 chains with an oracle union of 0.781
against 0.578, so there is real complementary information to route, and ECLIPSE's confidence was shown by Phase 339, on different
data, to rank its own chains by whether it gets them right.

# Result

Run 2026-11-17. Stages: `phase345a-heldout-featurize` (CPU, 150 graphs, 0 dropped, 40,071 residues, 6.15% positive),
`phase345b-heldout-inference-gpu` (T4, 8 seeds, apo only, siblings and AlphaFold models deliberately empty),
`prep345.py`, `phase345p0-probes` and `phase345p1-probes` (T4, 46 chains, 138 of 138 probe runs returned a pose, no
chain lost to the time budget), `phase345-eval` (CPU) and the secondary `phase345h-heldout-homology` (CPU).

## The primary

ECLIPSE alone on the held-out instrument: success@1 0.700, success@3 0.873. At the frozen T = 0.45 the rule hands over
31 of the 150 chains.

    success@3   rule 0.807   ECLIPSE 0.873   difference -0.067 [-0.113, -0.027]

The interval lies entirely below zero, so this is not a null: the confidence handoff makes the tool measurably worse on
new chains. The half-width is 0.047, far inside the 0.15 pre-registered guard, so the inconclusive clause does not apply
and the result stands as a decision.

One correction to the kernel's own printout. Its `clears` flag is `lo > 0`, a one-sided test for improvement, so it
labels this outcome "includes zero" and prints "NULL". That label is wrong for a negative interval. The numbers are
unaffected; the correct reading of the primary is a confirmed harm, not a null.

The pre-registered secondaries all point the same way, and the harm grows with the threshold, which is the signature of
a rule whose replacement answer is worse than what it replaces:

    success@1, T=0.45                  rule 0.660   ECLIPSE 0.700   -0.040 [-0.087, +0.007]
    success@3, T=0.40                  rule 0.840   ECLIPSE 0.873   -0.033 [-0.067, +0.000]
    success@3, T=0.50                  rule 0.787   ECLIPSE 0.873   -0.087 [-0.147, -0.033]
    success@3, most cryptic third      rule 0.880   ECLIPSE 0.960   -0.080 [-0.180, +0.000]

## Why it fails, which is not where Phase 344 expected

The confidence is doing its job. Below 0.45 ECLIPSE scores @3 0.806 and @1 0.484; at or above it, 0.891 and 0.756. The
calibrated score genuinely ranks the chains ECLIPSE is weaker on. What fails is the replacement. On exactly the chains
the rule hands over, the probes are far behind ECLIPSE at every threshold:

    T=0.40   14 switched   ECLIPSE@3 0.786 -> probes 0.429     ECLIPSE@1 0.357 -> probes 0.214
    T=0.45   31 switched   ECLIPSE@3 0.806 -> probes 0.484     ECLIPSE@1 0.484 -> probes 0.290
    T=0.50   46 switched   ECLIPSE@3 0.804 -> probes 0.522     ECLIPSE@1 0.478 -> probes 0.326

So the 0.703 measured on the 64 tuning chains was a threshold chosen on 64 chains, and it does not survive contact with
new ones. On the tuning set, low confidence marked chains ECLIPSE was getting wrong; here it marks chains ECLIPSE still
gets right within three guesses, and swapping in a weaker answer costs 4 to 13 chains depending on the threshold.

Two further reasons the tuning estimate was fragile. The shipped calibration is coarse: 150 chains take only 12 distinct
confidence values, the largest tie covering 57 chains, so a threshold moved anywhere inside a gap relabels whole blocks
at once and 0.40, 0.45 and 0.50 were never three independent choices. And Phase 344's length effect reproduces here,
with probes@3 0.667 on the 21 chains of 120 to 200 residues against 0.312 on the 16 above 280 residues, while ECLIPSE
holds 0.810 and 0.750 on the same two bands.

## The homology-screened subset, and the homolog effect

The MMseqs2 audit (`phase345h_homology.json`, Phase 333b's code with only the query set substituted) flags 71 of the 150
chains as having a pretraining-pool homolog released on or after 2024-05-08, leaving 79. Screening does not rescue the
rule, it worsens it: -0.101 [-0.177, -0.038] on the 79, against -0.028 [-0.085, +0.028] on the 71 that have such a
homolog. ECLIPSE itself is stronger on the screened subset (@3 0.899), so there is even less room for a handoff.

Independently of the handoff, the Phase 326 homolog effect reproduces on a third population and is specifically a
ranking effect. With a 30% identity homolog in training ECLIPSE scores @1 0.746 against 0.556 without, a gap of 0.19,
while @3 moves only 0.886 against 0.833. The site is found either way; homology is what puts the right pocket first.
That is the Phase 337 selection-not-detection finding arriving from a different direction. The confidence is also partly
a homology detector: of the 46 chains with a CryptoBench homolog, one falls below T = 0.45.

## The Phase 344 complementarity lead

It survives only as an oracle. On the 46 probed chains the union of probes and ECLIPSE is 0.870 against ECLIPSE's 0.804,
+0.065 [+0.000, +0.152], with the lower end touching zero. The only label-free switch available, Boltz-2's own
confidence, destroys it: switching on confidence above its median gives 0.630 against 0.804, -0.174 [-0.304, -0.043].
Boltz-2's confidence does not know when it is right, scoring 0.922 on its hits and 0.916 on its misses. This is the same
wall as Phase 337 and Phase 338: a union that exists and no rule that reaches it.

## Conclusion

The confidence handoff is rejected. The Phase 343 co-folding win was length-restricted (Phase 344) and the one rule
proposed to exploit it is harmful on held-out chains, so co-folding joins ranking, objective, geometry, supply,
retrieval and trained selection as a closed route. The population caveat stated above still holds: these 150 sites are
borderline cryptic rather than strictly cryptic, and no clean strictly cryptic post-cutoff chains exist outside the 65
that tuned the rule. But the failure is not a matter of degree. The probes lose on the handed-over chains by 0.28 to
0.36 at every threshold, and the harm is larger, not smaller, on the subsets where ECLIPSE has least training support.
