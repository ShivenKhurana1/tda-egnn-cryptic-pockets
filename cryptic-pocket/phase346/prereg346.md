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
