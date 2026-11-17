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
