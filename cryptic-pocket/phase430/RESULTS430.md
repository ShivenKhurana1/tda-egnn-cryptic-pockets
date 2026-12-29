# Phase 430 results — a better residue map, crossed with the guard-legal pocket stage

Pre-registered in `prereg430.md`. No GPU, nothing trained. **All six gates passed. Z1, Z2 and Z3 are all
refuted; Z4 holds and nothing is adoptable.**

```
GATE A PASSED -- 4 arms, 733 oof, 281 ext, revision 08e4846e5371, n_tune 6
GATE B PASSED -- joined with equal residue counts on every population
GATE C PASSED -- Phase 412a's published per-seed reach ladder, 24 figures across K=30/40/120
GATE D PASSED -- the size limb is Phase 327's own: MEAN top-3 pocket size (size3) <= 25
GATE E PASSED -- every paired test reconciles with its own success@3
GATE F PASSED -- per-seed figures computed at both pre-specified cells
```

All figures are **arm T against arm F on the same chains**, as pre-registered. This is the 650M
single-encoder model, which scores 0.51-0.54 on the clean 37 where the shipped stack scores 0.6216; the
shipped pipeline is not the comparator here and is not presented as one.

## 1. The result, in one table

Clean-37 **reach** against clean-37 **success@3**, across the whole 15-cell grid and both arms:

| cell | F reach | T reach | F success@3 | T success@3 |
|---|---|---|---|---|
| K=30, any m | 0.5405 | 0.5135 | 0.5405 | 0.5135 |
| K=40, any m | 0.5946 | **0.6216** | 0.5405 | 0.5135 |
| K=60, any m | 0.6486 | **0.7297** | 0.5135 | 0.5135 |

**Clean-37 reach spans 0.5405 to 0.7297 — a seven-chain swing — and clean-37 success@3 takes exactly two
values across all thirty arm-and-cell combinations: 20/37 or 19/37.** Truncation does not move it. K does
not move it. The better encoder does not move it. At K=60 arm T puts a site residue in the candidate pool
for **27 of 37** chains and converts **19**, the same 19 the frozen arm converts from a pool of 24.

This is Phase 409's finding and Phase 428's finding, now reproduced a third time on a *different
featurizer* and a *different model*. Reach is not the binding constraint, and adding it is not progress.

## 2. The predictions

**Z1 refuted.** T does not beat F on reach at every cell: on the clean 37 at K=30 the **seed-mean** gives
T 0.5135 against F 0.5405, even though both of T's individual seeds beat both of F's in Phase 412a's
published per-seed table. Averaging two probability vectors changes which residues enter the top K, so a
seed-mean arm is not bounded below by its seeds. Worth recording, because every phase in this project
that uses a seed-mean inherits it.

**Z2 refuted, and this is the interesting one.** At the adopted configuration arm T beats arm F on CV
success@3 by **+0.0259** — above the +0.02 threshold I fixed in advance, which I had predicted it would
not reach. But it is **not significant** (+76/−57, n = 133, **p = 0.1182**) and it is **worse on both
cryptic instruments**: strict 114 falls 0.6316 to 0.5789, clean 37 falls 0.5405 to 0.5135. The
fine-tuning buys non-cryptic performance and loses cryptic performance, which is the same direction
Phase 412a reported for reach ("visibly smaller on the cryptic populations than on CV") and is now
confirmed on success@3.

**Z3 refuted, on the non-cryptic instrument only.** T converts its reach strictly better than F at 18 of
the 60 arm-cell-population combinations — **16 of those 18 are `testother166`**, and the other two are CV
at K=60. On the clean 37 it never converts better, at any cell. So the one place a better map does
convert is the place that was never the problem.

**Z4 held.** Nothing is adoptable: no cell clears +0.02 on CV *and* the guard *and* "not worse on any
cryptic instrument". The two cells where arm T passes both guard limbs are `K30|m8` and `K30|m10`, and
both are worse on the cryptic instruments.

## 3. A correction to this phase's own pre-registration

Section 0 of `prereg430.md` motivates the phase with "fine-tuning lifted clean-cryptic reach at K=120
from 23/37 to **31/37**". That sentence is `RESULTS412.md`'s, and **it mixes estimators**: 31/37 is arm T
**seed 0** (0.8378) and 23/37 is arm F **seed 1** (0.6216). The per-seed figures are F 22 and 23, T 31
and 29. GATE C v1 inherited the mixture and failed on its own expectation rather than on the computation;
it was replaced with a check of the **whole published per-seed ladder — 24 figures at K = 30, 40 and 120
on CV and the clean 37 — all reproduced exactly**, which is a far stronger gate than the one it replaced.

The motivation survives the correction: T really does reach 31/37 on its better seed at K=120, and the
pre-registered question was whether a guard-legal configuration could convert that. The answer is no.

## 4. What this closes

The hypothesis "the residue map is the bottleneck, so a better map will convert" is now **tested and
false as stated**. A measurably better map — more reach at every budget on CV, +0.0259 of CV success@3 —
converts **nothing** on cryptic chains, and is worse on them. The bottleneck is not the map's ranking of
residues in general; it is specifically that **on cryptic chains the site residues are not among the top
few, and raising the budget to include them does not let the pocket stage find them**.

What remains untested is a map that is better *on cryptic chains specifically*, which fine-tuning on a
mostly non-cryptic training set does not produce. That points back at the training distribution —
Phase 427's pairing machinery — rather than at the encoder or the pocket stage.
