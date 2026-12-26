# Phase 413 pre-registration — can ANY ranking rule convert the tuned encoder's K=120 coverage?

Written before any code for this phase exists and before any number is computed.

## 0. Why this, and why now

Phase 412a produced the largest coverage movement this project has recorded, and it produced it
without moving the figure that matters. On the 37 homology-clean cryptic chains, at K = 120, the
tuned encoder (arm T) puts a site residue in the candidate pool for **31 of 37 chains** against
**23** for the frozen encoder (arm F) — reach 0.8378 / 0.7838 against 0.5946 / 0.6216 — while
**success@3 is 0.4865 for all four arms, identical to four decimals**. On CV the same shape: reach
0.7872 / 0.7763 against 0.7231 / 0.7176.

So the candidates exist and the ordering does not find them. The ordering has been one rule since
Phase 327 — summed residue probability — and on the *stack's* probabilities Phase 409 already swept
the Phase 381 rule family at high K and found nothing: beyond K = 40 reach climbed 16.6 points while
success@3 fell 2.4. Phase 410 then swept the *representation* and found nothing.

What is new, and the only reason this phase is worth running, is that **the probabilities
themselves are different now**. Every earlier ranking sweep ordered pockets built from the frozen
stack. Nothing has tested whether the tuned encoder's probability landscape is more rankable than
the frozen one, and one observation says it might be the reverse: **arm F has the higher residue
ROC-AUC (0.8564 / 0.8569) while arm T has the higher reach.** That is the signature of a better
ranker paired with a better generator, and it is directly testable.

## 1. What is computed

Nothing is trained. No model runs. The Phase 412a dump
(`phase412a_preds_v3.pt`, all four arms at `folds_done = 4`) supplies the probabilities; the Phase
327 code builds the pockets; this phase only **re-orders** them.

**The rule family is lifted out of `phase381/sweep381.py` by text and `exec`'d**, exactly as Phase
410 lifted Phase 382's featurizer, so it cannot drift from the published family: 16 label-free
candidates (`sum`, `mean`, `max`, `median`, `sum_n025/050/075`, `top3sum`, `top5sum`, `top3mean`,
`sumsq`, `count_top20`, `rg`, `sum_rg`, `burial`, `sum_burial`) plus 2 references (`p2r_sum`,
`oracle_dcc`).

**Three rules are ADDED by this phase** and are labelled as additions, not as part of the published
family. They are the cross-arm rules the Phase 412a ROC/reach dissociation implies: a pocket set
generated from one arm's probabilities, ordered by the *other* arm's probabilities over the same
residues.

- `cross_sum`   — sum of the partner arm's probability over the pocket's residues
- `cross_mean`  — the same, averaged
- `geo_sum`     — sum of the elementwise geometric mean of the two arms' probabilities

These are label-free (they use predictions only, never `y`). They cost a second encoder at inference,
which is a cost question and not a validity question.

**Grid**: arms F_s0, F_s1, T_s0, T_s1 x K in {30, 40, 120} x depths {1, 3, 6, 12} x populations
{CV 733, strict 114, clean 37}, geometry `("grow", K, 12.0, min_size 3)` — the adopted geometry with
only K varied, as in Phase 412a's own ladder. DCC cut 8 A.

## 2. What may NOT be concluded

Carried forward verbatim from `prereg412.md` section 2, and it binds this phase too: **no absolute
figure from these arms may be compared to any published project figure.** These are single-encoder
linear probes; the shipped system is four encoders, geometry and an EGNN head. Nothing here may be
set beside 0.6947, 0.7118, 0.6216 or any other published number. **Only within-phase contrasts are
readable**: rule vs rule, arm vs arm, at the same K.

**And no cell in this phase is adoptable, however good.** Phases 409 and 411 established that every
K >= 40 cell fails the Phase 327 guard's precision limb. The guard is reported per cell for the
record, against both Phase 408's published thresholds and each arm's own p20, but the question here
is whether the coverage is convertible *in principle*, not whether a cell ships.

## 3. Hard gates — if any fails, no ranking figure is reported

- **GATE A (reproduction).** For the `sum` rule this script must reproduce
  `phase412/out/phase412a_scored.json` exactly — reach, s1, s3 for all four arms, all three
  populations, all three K — to within 1e-12. The `sum` rule is `pockets()`'s own order, so any
  difference means the re-ordering machinery is not inert where it must be.
- **GATE B (pool invariance).** Re-ordering cannot change which pockets exist. Pool reach and pocket
  count must be identical across all 21 rules, at every K, arm and population, to within 1e-12.
- **GATE C (oracle sanity).** `oracle_dcc` ranks the closest pocket first, so its success@1 must
  equal the pool reach exactly, everywhere.
- **GATE D (family integrity).** The text block lifted from `sweep381.py` must yield exactly the 16
  published candidates and 2 references, by name.
- **GATE E (join).** 733 CV and 114 strict chains joined per arm, every probability in [0, 1], every
  vector the record's length — the Phase 412a join, re-asserted.

## 4. Verdicts, predicted before running

- **V1 — no published rule converts.** No rule from the Phase 381 family lifts arm T's success@3 at
  K = 120 on CV by >= +0.02 over the `sum` rule. *Predicted best gain: +0.000 to +0.015.*
- **V2 — the oracle gap stays open.** The best label-free rule closes less than **25%** of
  (reach - sum success@3) at K = 120 on CV.
- **V3 — the cross-arm rule helps but does not clear the bar.** `cross_sum` on arm T's pockets
  ordered by arm F's probabilities beats arm T's own `sum` at depth 3 on CV, by **more than 0.000
  and less than +0.02**. This is the one genuinely open question in the phase; I expect the sign to
  be positive because F is the better ranker by ROC-AUC, and the magnitude to be small because two
  probes of the same encoder family are highly correlated.
- **V4 — the extra coverage arrives low-ranked.** The ranking gap (reach - success@3) at K = 120 on
  CV is larger for arm T than for arm F, i.e. unfreezing adds candidates that the ordering buries.

## 5. Decision rule

If any label-free rule — the published 16 or the 3 additions — lifts CV success@3 at K = 120 by
**>= +0.02 over the best `sum`-rule cell among these same arms**, then the convertibility question
reopens and the next step is to test that rule inside the full stack at high K.

If none does, then the K = 120 coverage is **not convertible by re-ordering**, the Phase 409 and 410
nulls extend to a second, independently-trained featurizer, and the bottleneck is located not in the
ranking rule, not in the pocket representation and not in the encoder, but in **what a pocket
candidate is** in this pipeline — a connected component of high-probability residues, scored by a
function of those same probabilities, which cannot distinguish a cryptic site from any other
compact high-probability blob.

## 6. Limits stated before the result

- CV is the selection instrument; the clean 37 is the reporting instrument and at n = 37 a single
  chain moves success@3 by 0.027, so clean-37 differences below ~0.08 are not resolvable.
- Two seeds per arm. Phase 397's reseed spread is up to 0.0263 at rank 1, and Phase 412a's
  within-arm spread on CV reach was 0.0041 (F) and 0.0014 (T). A rule-vs-rule difference below
  0.005 on CV is not resolvable here.
- A negative result closes re-ordering **of this pocket family** — connected components of the top-K
  residues. It does not close pocket generation schemes this project has not built.
