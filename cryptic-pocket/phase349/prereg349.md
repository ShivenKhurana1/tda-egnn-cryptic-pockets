# Phase 349 pre-registration: read the two heads for the two different questions they answer

Written before any arm is trained. Phase 349 is the follow-up Phase 348's result pointed at, built on Phase 348's own
notebook with the loss and the pocket read changed.

## What Phase 348 established

On a class-1 signal covering only 2.4% of residues, because the 8 A same-site rule removed 54% of CryptoBench's annotated
non-cryptic pockets, the factorised arm:

- moved pocket success@1 from 0.4566 and 0.4592 to 0.4947 and 0.5013, **+0.040 on both seeds with no overlap**,
- raised per-chain ROC-AUC on both seeds, 0.8488 and 0.8450 to 0.8529 and 0.8528,
- cut the share of chains whose top pocket lands on an annotated other site, 0.0579 and 0.0618 to 0.0500 and 0.0566,
- and failed the guard, pooled PR-AUC -0.0248 against a -0.01 limit.

Pooled PR pools every residue of every chain into one ranking, so it measures cross-chain comparability; per-chain AUC
measures within-chain ranking and it improved. The product of two sigmoids is not trained to be comparable between
proteins, which explains both halves of that pattern.

## The change

Stop multiplying the heads into the reported map. One trunk, two heads, read for different purposes:

- the **main head keeps Phase 322b's loss exactly**, BCE against the cryptic labels, so the residue probability the tool
  reports is the same quantity as today and the guard is satisfiable by construction rather than by hope,
- the **cryptic head** is trained as an auxiliary, cryptic against annotated non-cryptic on residues with binding
  evidence and only on chains carrying an annotation, as in Phase 348,
- candidate pockets are grouped on the main head's probability, which is what the tool does now, and then **ranked** by
  the auxiliary, which is the question "which of these real sites is the cryptic one".

Arms, all on the Phase 348 notebook:

- `base`: the unchanged single-head path, re-run for the paired comparison.
- `aux`: the design above, pockets ranked by the sum over pocket residues of p_main x p_cryptic.
- `aux_mean`: the same trained model, pockets ranked by the mean of p_cryptic over the pocket, with the summed main
  probability as the tie-break. Same weights, a different read, so it costs no extra training.
- `tri_split`: Phase 348's `tri` loss retained, but pockets grouped on the site head and ranked by the product, which
  tests the other half of the diagnosis, that the loss was fine and only the read was wrong.

4 seeds per arm, up from 2, since Phase 348's full run took 18 minutes.

## The endpoint changes, and this is the reason

**Primary: pocket success@1**, paired by seed against `base`. Phase 348 pre-registered success@3 and that was the wrong
choice, made before the mechanism was located. Top-3 is mostly an existence question, and Phase 337 showed existence is
already 0.93, so there is little room there. The decomposition acts on which pocket comes **first** among several real
sites, which is top-1. Changing the endpoint between phases is a real liberty, so it is stated here plainly, before the
run, with its justification and with the previous endpoint retained as a guard.

**Guards.** Pocket success@3 must not fall by more than 0.01 against `base`. Pooled PR-AUC of the reported residue map,
which for `aux` and `aux_mean` is the main head, must not fall by more than 0.01 against `base`.

**Secondary.** Per-chain ROC-AUC; the share of chains whose top pocket lands on an annotated other site, which is the
error being targeted; the auxiliary head's own AUC at separating cryptic from annotated non-cryptic residues, which says
whether it learned the distinction at all; and `aux` against `tri_split`, which says whether the loss or the read was
the problem.

**Decision.** Promote to an 8-seed run and the strict instrument only if the primary improves with the paired interval
excluding zero and both guards hold. If the primary improves while a guard fails, the finding is reported as a
pocket-ranking improvement that costs residue-level quality, and neither is adopted without the user deciding which
output matters more.

## What would make this phase useless

If the auxiliary head's own AUC at separating cryptic from annotated non-cryptic residues is near 0.5, it learned
nothing and any ranking change is noise. That number is therefore reported first, before the primary.
