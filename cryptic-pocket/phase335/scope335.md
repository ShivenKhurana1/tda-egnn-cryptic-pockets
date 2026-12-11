# Phase 335 scope: the pocket's centre and extent, not its rank

A scope, not a pre-registration. Nothing here is a commitment to run. If it is approved, the grid, bars and guards below move into
`prereg335.md` unchanged and the run order starts after that.

## Why this and not another ranker

Phases 331 and 334 both attacked the ordering of candidate pockets. Phase 331 froze the probabilities and learned a ranker over them
(24 configurations, best CV success@3 0.708 against 0.699, 0.684 against 0.693 on strict). Phase 334 changed the training objective so
the loss itself knew about pocket groups (four arms, best +0.013 against a +0.02 bar, and candidate existence at K = 100 fell in every
arm). Two independent attempts, both null, from opposite ends of the same pipeline.

Neither touched the geometry of a candidate pocket. Phase 327a fixed two rules when it was written and the 18-configuration grid varied
neither: a pocket's reported centre is the probability-weighted mean of all its residue centroids, and a group is whatever the greedy
grow rule claims within d = 12 A. The grid varied the method, K and d; the centre definition has never been a variable in this project.

## The gap, measured

Phase 327, adopted configuration (grow, K = 30, d = 12), on the 114 strict proteins:

| criterion | strict |
| --- | --- |
| overlap@3, a top-3 pocket contains a labelled site residue | 0.85 |
| existence@K100, a site pocket exists at any rank | 0.825 |
| success@3, a top-3 pocket's centre is within 8 A of the site centre | 0.693 |

For 85% of strict proteins the model already places a site-touching pocket in its top three and is scored wrong anyway, because that
pocket's weighted centre sits more than 8 A from the site centre. About 16 points of the metric are being lost to where a pocket's
centre lands, downstream of both the probabilities and the ranking.

Why this matters for the 0.80 goal specifically. Re-centring does not change any pocket's summed probability, so it cannot change the
ranking, so its ceiling is exactly overlap@3 = 0.85. That is the first identified route whose ceiling clears the target with margin.
The ranking route's ceiling is 0.825, which leaves 0.025, and two phases have now failed to move it.

## What is being hypothesised

Three shapes of failure, all consistent with grow at d = 12 and a mean over every member:

1. the group chains across a surface, so its mean lands between two lobes and on neither;
2. the group has a high-probability off-site lobe that drags the mean away from the site lobe;
3. the group is correct but large, and the site centre sits off its centroid.

All three are label-free detectable from the pocket's own geometry (radius of gyration, probability profile, sub-cluster structure).
None of them is a statement about the probabilities being wrong.

## The precheck, which is a gate and can end the phase

Run before any method is written, on the CV 760 (selection set) with strict shown for orientation only. Partition the proteins:

- (a) already a top-3 DCC hit;
- (b) overlap@3 but no top-3 DCC hit, the candidate recoverable set;
- (c) no top-3 overlap at all, unreachable by anything in this phase.

For every protein in (b), report for its best-overlapping top-3 pocket: the number and fraction of the site's residues it contains, its
size and radius of gyration, its current centre-to-site distance, and the ORACLE distance, the smallest centre-to-site distance
obtainable by re-centring on that pocket's own site residues. The oracle uses labels and is therefore an upper bound on every label-free
rule in tier 1.

KILL: if the oracle cannot bring most of (b) under 8 A, the gap is not a centring problem (it is pockets grazing the site with one or
two rim residues) and the phase stops at the precheck and is written up as such. Phase 330a is the precedent for stopping here.

## Tier 1, re-centring only, if the precheck passes

Pure re-centring changes the reported centre and nothing else: identical residue sets, identical scores, identical ranking, so Phase
327's size and precision guards hold by construction. Arms, each a centre rule for an unchanged group:

- `topn`: probability-weighted mean of the group's n most probable residues, n in {3, 5, 8};
- `medoid`: the member minimising summed distance to the others, weighted by probability;
- `peak`: the single most probable member's centroid;
- `subclust`: the weighted mean of the group's densest sub-cluster at a tighter radius (6 or 8 A), chosen by summed probability;
- `head`: the localization head's predicted centre. Recorded caveat, the head predicts one centre per chain and not one per pocket, so
  this arm is only defined for the top-ranked pocket and is reported separately rather than as a drop-in centre rule.

## Tier 2, splitting and trimming, only if tier 1 falls short

Splitting changes scores and therefore ranking, so it is a different experiment with a different ceiling and its own risks:
`split` subdivides any group whose radius of gyration exceeds r into sub-clusters at a tighter d, each ranked as its own pocket;
`trim` drops the least probable members until the radius falls below r.

## Guards

Phase 327's own two stay: mean top-3 pocket size <= 25 residues, pooled site precision over the top-3 pocket residues >= 0.8 x the
top-20 residue list's precision.

Phase 327's guards only bound pockets from above, and this phase's degenerate solution is small: a centre defined by three residues, or
pockets trimmed to nothing, scores well on an 8 A centre rule while being useless to dock against. New guards, set before any result:

- mean top-3 pocket size >= 6 residues (base is about 10);
- site-residue recall within the top-3 pockets must not fall below base;
- the reported centre must lie within 6 A of at least three of its own pocket's residue centroids, so a centre cannot float off the
  pocket it claims to describe.

A tier 1 arm that needs the first two guards has stopped being a re-centring arm and belongs in tier 2.

## Instrument, bars and protocol

Instrument: the Phase 327 records, 1040 chains, deployed 8-seed probabilities already fixed. Nothing is retrained and no GPU is used.
Selection on the CV 760 only. Reported once afterwards on the 114 strict and the 166 test other, with a paired protein bootstrap
(2000 draws) on the strict difference. The site centre, the 8 A rule and the labels are untouched: what changes is the prediction, and
a predicted pocket is a residue set plus a centre.

Bar: +0.02 CV success@3 over the adopted configuration, the same bar Phases 331b and 334 used. Headline question, separately: does
strict success@3 reach 0.80.

Free prospective check, which no earlier pocket phase could run: Phase 333's 65 prospective proteins have predictions and apo
structures already on disk, and their success@3 is 0.50 to 0.57 against the benchmark's 0.693. Any geometry rule selected on CV gets
reported on that set too, at no extra cost. A rule that gains on the benchmark and not prospectively is benchmark fitting and should be
labelled as such.

## Cost

Local CPU only, no Kaggle GPU quota. The one real cost is that `p327_records.pkl` is not on disk and neither are the prediction files it
is built from, so `phase322e_all_preds.pt` and `phase322b_cv_preds.pt` have to be re-downloaded from their kernel outputs (no GPU, just
downloads) and the records rebuilt over 1040 chains. Then the precheck and the tier 1 grid are minutes to a couple of hours.

## Prior

Deliberately not stated as good. The honest uncertainty is the composition of set (b): if those pockets contain a real share of the
site, re-centring recovers much of 16 points and the goal is reachable; if they graze the site with one rim residue, the oracle fails
and the phase ends at the precheck. That is precisely why the precheck is a gate placed before any method exists, and it is cheap
enough that a null costs almost nothing.

## What this phase cannot do

It cannot fix label scope. Phase 331c showed that counting a hit on any CryptoBench-labelled pocket, not only the main one, lifts CV
success@3 from 0.699 to 0.736 and the 16 strict test proteins from 0.500 to 0.562, and Phase 326 found that misses are often the model
selecting a different real site. Some of the residual is the benchmark's single-site labelling rather than the model, and no geometry
rule addresses that.

## Precheck result, 2026-11-14, and a correction to this scope

GATE PASSES as written: K1, oracle gain on CV +0.129 against a 0.02 bar; K2, 0.907 of the CV near set recovered against a 0.5 bar.

| set | n | hit | near | far | oracle success@3 |
| --- | --- | --- | --- | --- | --- |
| cv | 760 | 0.695 | 0.142 | 0.163 | 0.824 |
| strict | 114 | 0.693 | 0.167 | 0.140 | 0.816 |

> **Correction (Phase 371).** These figures are a mixture: 82 of the 114 chains carry a >=30%
> identity training homolog. On the 32 homology-clean chains the classes are 0.531 hit / 0.125 near
> / 0.344 far, so the oracle ceiling is 0.656 [0.500, 0.813], *below* the 0.693 measured here, and a
> third of clean chains are failures of detection rather than of ranking. The headroom this phase
> sized at +0.123 is +0.125 on clean chains, but it is no longer the larger loss. See
>
> **Corrected (Phase 374).** Those flags screened 335 chains no checkpoint trained on. On the corrected
> 37 clean chains the classes are 0.622 hit / 0.108 near / 0.270 far and the pool ceiling is 0.730
> [0.595, 0.865] -- still below this table's 0.860 hit-or-near on the 114, but above the 0.693 measured
> here rather than below it. Detection is still the larger loss on clean chains (27% far against 14%),
> and the headroom figure is +0.108.
> `phase371/RESULTS371.md` §5.
>
> **Clarification (Phase 373).** That 0.656 is the **pool ceiling**, hit-or-near, so it belongs against
> this table's own pool ceiling of 0.860 on the 114, not against the 0.816 in the last column. The 0.816
> applies the measured `near_recovered` of 0.737, which is not stored per chain and so cannot be split by
> homology from local data. Carrying that rate across gives about 0.613 on the clean 26. The direction of
> the correction above is unaffected under either definition. See `phase373/RESULTS373.md` §6.
| test other | 166 | 0.777 | 0.090 | 0.133 | 0.861 |

> **Checked and confirmed (Phase 373).** 43 of these 166 chains carry a >=30% identity training homolog
> (Phase 372's measured flags). On the clean 123 the classes are 0.780 hit / 0.098 near / 0.122 far and
> the pool ceiling is 0.878 [0.821, 0.935], against 0.868 on all 166 — a difference of +0.041 [-0.078,
> +0.166]. This row is robust to the screen that hollowed out the strict row above. See
>
> **Corrected (Phase 374):** 22 leaked, not 43. On the clean 144 the classes are 0.785 hit / 0.097 near /
> 0.118 far and the pool ceiling is 0.882 [0.826, 0.931]. The row is robust twice over.
> `phase373/RESULTS373.md`.

Correction. This scope claimed re-centring's ceiling is overlap@3, about 0.85 on strict. That is wrong. The measured ceiling with a
label-reading oracle is 0.816 on strict, because 0.263 of the strict near set cannot be brought under 8 A even by an oracle that picks
the best subset of the pocket's own residues. The honest ceiling is therefore 0.816, not 0.85, and it sits 0.016 above the 0.80 goal
rather than 0.05 above it. It is also, to within rounding, the same 0.825 that Phase 331a measured for the ranking route, so both routes
cap in the same place.

Two further readings that lower the expected value of tier 1, recorded now rather than after it runs:

1. `oracle_greedy` reaches its number using a median of 2 of the pocket's residues, chosen because they are near the labelled site.
   That is the degenerate direction this scope's own guards were written against, so the +0.129 is a loose upper bound and not a
   forecast. The mechanism-faithful oracle is `oracle_site`, centring on the site residues the pocket actually contains, and on strict
   it recovers only 0.474 of the near set (median 8.5 A, still outside the rule).
2. The near-set pockets typically hold about a quarter of the site (median fraction 0.23 strict, 0.25 CV) and 0.16 of them hold exactly
   one site residue. So a real share of the near set is a pocket grazing the site rather than a pocket centred wrongly, which is the
   failure mode this phase cannot fix.

Tier 1 remains justified by the gate, with the expectation set by `oracle_site` rather than by `oracle_greedy`: a label-free rule that
captured half of the faithful oracle's strict headroom would land near 0.73, short of 0.80.
