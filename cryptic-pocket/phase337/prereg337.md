# Phase 337 pre-registration, stage 1

Fixed before `exists337.py` was run. Nothing here was chosen after seeing a number.

## Instrument

The strict 114 (Phase 325 test16 plus csb98), with the 760 CV chains reported beside them as the development set. Pockets,
grouping and the hit rule are the Phase 327 code, imported from `pockets327.py` rather than copied, exactly as `succ334.py`
does it. A hit is a pocket centre within 8 A of the site centre. Existence means any pocket in the pool hits, at any rank.

## Arms, all generated without retraining

* `grown30`  the shipped configuration, grow over the 30 most probable residues at d = 12
* `grown100` the same at K = 100, which is the pool Phase 331a measured the 0.825 ceiling over
* `p2rank`   P2Rank 2.5.1 apo pockets from `p2k`, all of them, unweighted centres
* `union`    `grown100` and `p2rank` together

## Endpoints

* PRIMARY: union existence on the strict 114, against `grown100` existence on the same chains, with a 95% paired bootstrap
  interval over proteins (2000 draws).
* Reported beside it and not decisive: the same on CV, P2Rank existence alone, mean pool size per arm, and the share of
  `grown100` misses that P2Rank covers.

## The standard the route has to meet, derived before running

Selection currently converts existence into top-3 at 0.693 / 0.825 = 0.840 on strict. Holding that conversion, reaching the
project's goal of 0.80 needs existence of about 0.95. That is the bar for the route as a whole, not for stage 1.

## Gate for stage 2

Stage 2 (P2Rank on the Phase 321a siblings and the Phase 322a AlphaFold model) runs only if union existence on the strict 114
is at least 0.875, which is recovery of about a third of the 0.175 miss mass by the first and weakest member of the generator
family. The reasoning, recorded in advance: if the family cannot take a third of the misses with its first member, two more
members will not take it from 0.825 to 0.95.

## Kill criterion

If union existence on strict is below 0.875, the independent-generator route closes with the other four, the conclusion is that
the apo representation and not the candidate machinery is the binding constraint, and the project stops running experiments and
writes up what it has. This is pre-registered so that a small positive cannot be read as encouragement after the fact.

## Also recorded in advance

A union is a strictly larger pool, so its existence cannot fall. The number that matters is therefore the size of the gain
against the pool growth that buys it, and pool size is reported for every arm for that reason. An existence gain of a point or
two bought by tripling the pool is not a route, because selection has to find the answer among the extra candidates and
selection is the thing four phases could not improve.

## Stage 1 result

```
strict (114 chains)
  grown30   existence 0.702 | success@3 0.693 | pool   3.0 pockets
  grown100  existence 0.825 | success@3 0.693 | pool   8.5 pockets
  p2rank    existence 0.553 | success@3 0.456 | pool   4.2 pockets
  union     existence 0.930 | success@3 0.693 | pool  12.7 pockets
  union minus grown100 existence +0.105 [+0.053, +0.158]
  grown100 misses 20, of which P2Rank covers 12 (0.600)
cv (760 chains)
  union     existence 0.883 vs grown100 0.828, +0.055 [+0.041, +0.072]
  grown100 misses 131, of which P2Rank covers 42 (0.321)
strict conversion existence -> top-3 is 0.840, so 0.80 needs existence 0.952
GATE strict union existence >= 0.875: 0.930 PASS
```

The ceiling was an artefact of generating candidates from the probability map. Apo P2Rank, the member of the family this set is
selected against, covers 60% of the strict misses on its own.

## Amendment, recorded before stage 1b ran and before stage 2

Stage 2 and stage 3 are swapped, and stage 3's cheap label-free form is run first as stage 1b. The reason is in the stage 1
numbers, not in a preference: `grown30` converts existence 0.702 into success@3 0.693, and `grown100` converts existence 0.825
into the same 0.693, so an extra 0.123 of existence has already bought nothing. Existence has stopped being the binding term
and realizability has become it. Stage 2 buys more existence, which is the term that is no longer scarce, so it is the wrong
thing to buy next. Stage 1b costs minutes against stage 2's hours, and it cannot bias stage 2, whose endpoint is existence and
is unaffected by how the pool is ranked.

# Phase 337 pre-registration, stage 1b

Fixed before `rank337.py` was run. Question: can any label-free rule convert the union pool's 0.930 existence into top-3
success? No training, no GPU, the Phase 327 pockets and hit rule throughout.

## Pool and de-duplication, identical in every arm

The stage 1 `union` pool. Pockets whose residue-index Jaccard is at least 0.5 are merged, the higher-scoring one kept, so that
two sources proposing the same site cannot spend two of the three slots on it.

## Arms, all label-free

`psum` sum of model p over the pocket (the Phase 327 rule applied uniformly to both sources), `pmean` its mean, `ptop5` the mean
of the 5 highest p in the pocket, `pmax` the single highest, `p2mean` the mean P2Rank residue probability `p2r` and nothing from
the model, `mix` the within-chain normalised sum of `psum` and `p2mean`, `pprod` the product of `pmean` and `p2mean`.
`p2mean`, `mix` and `pprod` are the only arms carrying information the model does not already have.

## Instrument and bar

Selected on the 760 CV chains, then reported once on the strict 114, which is the Phase 327 discipline. The reference is the
shipped configuration, CV 0.695 and strict 0.693. An arm is a candidate only if it beats the reference by at least +0.02 on CV
success@3, the bar used in Phases 331b, 334, 335 and 336.

## Guard, with base measured first

Phase 327's own guard: mean top-3 pocket size at most 25 residues, and pooled site precision over the top-3 residues at least
0.8 times the precision of the plain top-20 residue list. Phase 335 set a guard threshold without measuring base and it
disqualified the shipped rule, so base's size and precision are printed beside every arm and an arm is only judged against a
guard the reference itself passes.

## Kill criterion

If no arm clears +0.02 on CV, the realizable part of the +0.105 is zero by every label-free rule available, stage 2 is not run
(it buys more of a term that cannot be converted), and the remaining option is a trained scorer over the union pool, which is
Phase 331's method over a pool that now contains the answer 0.930 of the time rather than 0.825. That would be a GPU phase and
is not authorised by this scope.

## Stage 1b result

```
base   cv success@3 0.695 size 10.1 precision 0.330 (guard needs <= 25 and >= 0.304) passes
  psum    success@3 0.687 (-0.008) @1 0.518 size  22.3 precision 0.228 guard out
  pmean   success@3 0.682 (-0.013) @1 0.482 size  18.4 precision 0.255 guard out
  ptop5   success@3 0.684 (-0.011) @1 0.504 size  21.1 precision 0.242 guard out
  pmax    success@3 0.674 (-0.021) @1 0.472 size  20.7 precision 0.241 guard out
  p2mean  success@3 0.526 (-0.169) @1 0.313 size  16.1 precision 0.210 guard out
  mix     success@3 0.650 (-0.045) @1 0.487 size  20.7 precision 0.228 guard out
  pprod   success@3 0.612 (-0.083) @1 0.429 size  18.2 precision 0.233 guard out
arms clearing the bar with the guard: none
```

Not one of the seven beats the reference, and every one fails the precision half of the guard that the reference passes, because
the added P2Rank pockets are larger and dilute the top-3 residue list. The three arms carrying information the model does not
have (`p2mean`, `mix`, `pprod`) are the three worst, so the independent signal is not merely unhelpful, it is actively worse
than the model's own probabilities at saying which candidate is the site.

The kill criterion fired. Stage 2 was not run, correctly: it buys more of the term that stage 1b just showed cannot be
converted. What remains is a trained scorer over the union pool, which is a GPU phase and is not authorised by this scope.
