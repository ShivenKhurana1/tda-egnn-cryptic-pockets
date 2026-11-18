# Phase 346 pre-registration: does the shipped pocket confidence mean what it says on data released after training?

Written before any number in this phase is computed.

## Why this and not another route

Eight routes to 80% strict top-3 are closed (Phases 331 to 345), and Phase 345 showed the last of them, co-folding, is
harmful when switched on by confidence. What Phase 345 did establish, on 150 chains whose bound structures postdate both
this model's and Boltz-2's training data, is that the calibrated pocket confidence separates outcomes: top-3 success
0.891 at or above 0.45 against 0.806 below, and top-1 0.756 against 0.484. Phase 339 saw the same separation on the 65
strictly cryptic prospective chains at a cut chosen after the fact.

Separating outcomes is not the same as being calibrated. The tool hands a user a number and the README calls it a lower
bound without saying how loose. Phase 329 measured a calibration error of 0.036, but on CryptoBench test pockets, which
are in-distribution and predate training. Nobody has asked whether the number survives out of distribution. That is a
question about the released tool rather than about the ceiling, it is answerable from predictions that already exist,
and the answer changes what the tool should tell a user.

## The claim under test

The shipped `confidence` for a candidate pocket is an isotonic map from the pocket's summed probability to the share of
cross-validation pockets at that score whose centre lay within 8 A of the labelled site (Phase 329, as released). The
claim is that this remains a probability on new data: among pockets carrying confidence c, about a fraction c hit.

## Instrument

Two frozen, non-overlapping populations, both released after the model's training cutoff, both already scored:

- **A, strictly cryptic**: the 65 prospective chains of Phase 333 (`phase333a_manifest.json`), predictions
  `k333d_allavg.pt`, 8-seed mean of the apo probability.
- **B, borderline cryptic**: the 150 held-out chains of Phase 345 (`instrument345.json`), predictions
  `phase345b_heldout_preds.pt`, the same 8-seed apo mean.

Pockets come from `group_pockets` with the shipped defaults and confidences from `calibrate(score, "pocket")`, the
released code in both cases. A pocket hits when its centre lies within 8 A of the true site centroid in apo
coordinates, the criterion used throughout the project. Every pocket a chain produces is scored, not only the top three,
because the claim is about pockets.

## Endpoints

**Primary.** The expected calibration error of the shipped confidence over all pockets, computed on A and on B
separately: the pockets are placed in the fixed bins [0, 0.1), [0.1, 0.2), ... [0.9, 1.0], and the error is the
bin-size-weighted mean of |observed hit rate minus mean claimed confidence|. Chain-level bootstrap, 20,000 draws,
resampling chains rather than pockets because pockets within a chain are not independent.

**Pre-registered decision.** If the error exceeds 0.10 on either population, three times the 0.036 that Phase 329
measured in distribution, the shipped number is miscalibrated out of distribution. In that case the tool's user-facing
guidance is replaced by the measured curve, and the correction is fitted on one population and evaluated on the other,
never on the population it is read from. If the error is at or below 0.10 on both, the shipped number stands and the
README gains the measured reliability table as confirmation.

**Secondary, declared now.** Per-chain reliability, the observed top-1 and top-3 success by top-pocket confidence bin on
A and on B. Direction of any bias, that is whether the confidence is systematically low or high. Transfer of an isotonic
correction fitted on A and tested on B and the reverse. Whether the confidence orders pockets correctly inside a chain,
measured as the share of chains whose highest-confidence pocket is the one that hits, among chains where some pocket
hits.

## What would make this phase useless

If the two populations disagree about the direction of the bias, no single correction serves a user who does not know
which population their protein resembles. That outcome is reportable: it would say the confidence cannot be made to mean
one thing across crypticity levels, and the honest fix is to publish two curves selected by the tool's own open/closed
call rather than one number.

# Result

Run 2026-11-18, all on CPU from predictions that already existed. Stage 1 `score346.py` rescored every candidate pocket
of both populations with the released `group_pockets` and `calibrate`, reproducing the known numbers exactly: population
B gives success@1 0.700 and success@3 0.873, the Phase 345 values, and population A gives 0.431 and 0.569, inside the
0.50 to 0.57 range Phase 333 reported. 198 pockets on A, 446 on B, 3.0 per chain in both.

## The primary: the shipped number survives out of distribution

    A strictly cryptic (65)      198 pockets   ECE 0.043 [0.030, 0.110]
    B borderline cryptic (150)   446 pockets   ECE 0.084 [0.063, 0.125]

Neither point estimate exceeds the pre-registered 0.10 line, so by the rule fixed above the shipped confidence stands
and no recalibration ships. On the strictly cryptic population the error is 0.043 against the 0.036 that Phase 329
measured in distribution on CryptoBench test pockets, which is to say the calibration transfers to proteins whose bound
structures were released after training with essentially no loss. Both intervals reach past 0.10, so this is a
"survives" rather than a "proven tight" result, and the honest statement is that the number is accurate to roughly five
to ten points of probability, not to one.

## Where it is wrong, and in which direction

On A the number is almost exactly right in aggregate, claiming 0.247 against an observed 0.242. On B it is
**underconfident by 0.076**, and the miss is concentrated at the top of the range:

    confidence bin   A claimed / observed      B claimed / observed
    0.0-0.1          0.050 / 0.056             0.060 / 0.087
    0.1-0.2          0.147 / 0.127             0.149 / 0.181
    0.2-0.3          0.255 / 0.281             0.254 / 0.233
    0.3-0.4          0.307 / 0.143             0.307 / 0.421
    0.4-0.5          0.455 / 0.385             0.459 / 0.510
    0.5-0.6          0.570 / 0.656             0.566 / 0.787

So on easier, borderline-cryptic proteins a pocket carrying 0.57 hits 0.79 of the time. That is the safe direction of
error for a user: the tool promises less than it delivers. The 0.3 to 0.4 bin disagrees between populations, +0.114 on B
against -0.164 on A, on 38 and 14 pockets, which is the one place the curve is not trustworthy.

The pre-registered correction was therefore not shipped, and the pre-registration's own "what would make this phase
useless" clause is what happened: an isotonic map fitted on one population does not transfer to the other. Fitted on A
and read on B the error goes 0.084 to 0.087, and fitted on B and read on A it goes 0.043 to 0.112, worse than shipping
nothing. The populations disagree about the direction of the bias because they differ in difficulty, so one curve cannot
serve both and the released curve, fitted on cross-validation data, is already the better compromise.

## What a user can actually be told

The per-chain reading is the useful one, because a user has one protein and one top pocket. By the top pocket's
confidence, with 5,000-draw intervals:

    A strictly cryptic (65)
      0.2-0.3   n= 11   top-1 0.091 [0.000, 0.273]   top-3 0.364 [0.091, 0.636]
      0.3-0.4   n=  7   top-1 0.143 [0.000, 0.429]   top-3 0.286 [0.000, 0.714]
      0.4-0.5   n= 10   top-1 0.300 [0.000, 0.600]   top-3 0.400 [0.100, 0.700]
      0.5-0.6   n= 32   top-1 0.656 [0.500, 0.812]   top-3 0.781 [0.625, 0.906]
    B borderline cryptic (150)
      0.3-0.4   n= 10   top-1 0.500 [0.200, 0.800]   top-3 0.800 [0.500, 1.000]
      0.4-0.5   n= 32   top-1 0.531 [0.375, 0.719]   top-3 0.812 [0.688, 0.938]
      0.5-0.6   n=104   top-1 0.798 [0.721, 0.875]   top-3 0.904 [0.846, 0.952]

Half of the strictly cryptic prospective chains, 32 of 65, land in the top bin, and on those the top-3 success is 0.781.
This is worth stating precisely because it is easy to overclaim. It is **not** the project's 80% target. That target is
unconditional strict top-3 on the benchmark instrument, which stands at 0.693 and is unmoved by this phase. This is a
conditional statement on a different population, with an interval from 0.625 to 0.906, and it is selected by exactly the
quantity whose calibration the primary endpoint just qualified. What it does say, and what the tool should say, is that
the confidence is good enough to split a user's proteins into a half where three guesses usually contain the site and a
half where they usually do not.

## The ordering result

Among chains where some candidate pocket does hit the site, the highest-confidence pocket is the hitting one 0.737 of
the time on A (38 chains) and 0.789 on B (133 chains). Every one of those B chains and 36 of the 38 A chains offer more
than one pocket, so this is a real choice rather than a default. Read against Phase 337, this is the selection problem
measured from the inside: once the site is among the candidates, the confidence picks it about three times in four, and
the project's eight closed routes were all attempts to improve that fraction by other means.

## Conclusion

The shipped pocket confidence means roughly what it says on proteins released after training, it errs toward
understatement on easier targets, and no correction fitted on either population transfers to the other, so the released
calibration is kept as it is. The tool's README gains the measured per-chain table in place of its post-hoc 0.40 rule of
thumb. This phase changes no model and claims no ceiling movement; it makes the number the tool already prints
defensible, and it is the first phase since Phase 333 whose pre-registered endpoint came out confirming rather than null.
