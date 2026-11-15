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
