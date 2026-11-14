# Phase 335 tier 1 pre-registration: label-free centre rules

Written and committed before `recentre335.py` was first run. The grid, bars and guards are `scope335.md`'s, unchanged, with the
precheck result and this scope's own correction already recorded there (the honest ceiling is 0.816 on strict, not the 0.85 this
scope first claimed, and the mechanism-faithful oracle recovers only 0.474 of the strict near set).

## What changes, and what cannot

A predicted pocket is a residue set plus a centre. Tier 1 changes only the centre. The groups come from the adopted Phase 327
configuration (grow, K = 30, d = 12) untouched, and a pocket's score stays its summed residue probability, so the ranking and the
identity of the top three pockets are bit-identical across every arm. The site centre, the 8 A rule and the labels are untouched.

Consequence used as a correctness check rather than assumed: overlap@3, mean top-3 pocket size, pooled site precision and site-residue
recall must come out identical in every arm. The script asserts this; if it fails, an arm is not a re-centring arm and the run is void.

## Arms

| arm | centre |
| --- | --- |
| base | probability-weighted mean of every member (Phase 327, the comparator) |
| top3, top5, top8 | probability-weighted mean of the n most probable members |
| medoid | the member minimising its probability-weighted summed distance to the other members |
| peak | the most probable member's centroid |
| sub6, sub8 | the group's highest-summed-probability sub-cluster, grown at 6 or 8 A, weighted mean of it |

`head`, the localization head's predicted centre, is reported on CV only and as a diagnostic, not as an arm. Reason recorded in
advance: the head predicts one centre per chain rather than one per pocket, and no predicted centre is stored for the 98 benchmark
cryptic chains, so it would cover only 16 of the 114 strict proteins.

## Guards

Phase 327's two are inherited and, per the identity above, hold by construction: mean top-3 pocket size <= 25 residues, pooled site
precision over the top-3 pocket residues >= 0.8 x the top-20 residue list's precision.

The guard that does real work here, because this phase's degenerate solution is a centre pinned to one or two residues:

- CENTRE SUPPORT: a reported centre must lie within 6 A of at least three residue centroids of its own pocket, for at least 0.95 of
  the top-3 pockets. An arm below that is disqualified before selection, however well it scores.

## Selection, bar and reporting

Selection on the CV 760 only: among arms passing the centre-support guard, the one with the best CV success@3. Adopt bar +0.02 CV
success@3 over base, the bar Phases 331b and 334 used. Reported once afterwards on the 114 strict and the 166 test other, with a paired
protein bootstrap (2000 draws, seed 0) on the strict difference against base. Headline question, separately: does strict reach 0.80.

Prospective check, pre-registered as part of this tier rather than as a follow-up: the selected rule is also reported on Phase 333's 65
prospective proteins, whose predictions and apo structures are already on disk and whose base success@3 is 0.50 to 0.57. A rule that
gains on the benchmark and not prospectively is benchmark fitting and is to be labelled as such in the write-up.

## Expectation, recorded before the run

From the precheck's faithful oracle: a rule capturing half of `oracle_site`'s strict headroom lands near 0.73. Tier 1 is expected to
improve on 0.693 and not to reach 0.80.
