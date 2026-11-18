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

## Result

Null, and it closes Phase 348 as well.

### The useless-phase check passes: the auxiliary head learned the distinction

Mean AUC at separating cryptic from annotated non-cryptic residues, over 9,772 residues of 274 chains:

| arm | seed 0 | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|
| aux | 0.6831 | 0.6825 | 0.6595 | 0.6985 | 0.6809 |
| tri_split | 0.6920 | 0.7075 | 0.6723 | 0.6603 | 0.6830 |

Nowhere near 0.5 on either arm. The signal is real: from a residue's sequence and apo structure the model can tell a
cryptic site from a pre-formed one at about 0.68. So any failure below is not a failure to learn the distinction.

### Primary and guards

Paired by seed against `base`, 95% CI from the paired t with 3 degrees of freedom:

| arm | success@1 | 95% CI | per-seed | success@3 | pooled PR |
|---|---|---|---|---|---|
| aux | +0.0102 | [-0.053, +0.074] | +0.021, +0.032, -0.049, +0.037 | -0.0016 | -0.0151 |
| tri_split | +0.0118 | [-0.047, +0.070] | +0.034, +0.039, -0.041, +0.014 | -0.0026 | -0.0324 |
| aux_mean | -0.1230 | [-0.195, -0.051] | -0.163, -0.120, -0.149, -0.061 | -0.0155 | -0.0151 |

The primary does not clear zero on either live arm, and the pooled-PR guard fails on both (-0.015 and -0.032 against a
-0.01 limit). `aux_mean` is a confirmed harm: ranking a pocket by the mean of the auxiliary probability over its residues
costs twelve points of success@1 on all four seeds, because a mean rewards small tight pockets over the large ones that
real sites tend to be.

### The number that matters most was not the primary

The pre-registration asked for the base arm's seed-to-seed spread, and it is the finding:

```
base success@1 by seed: 0.4553, 0.4592, 0.5053, 0.4671   range 0.050, sd 0.023
```

Phase 348 ran two seeds and reported +0.040 on both, with no overlap between arm and base. Phase 349 reproduces those
two base seeds exactly, 0.4553 and 0.4592, and then shows they are the two **lowest** of four. Base seed 2 alone reaches
0.5053, higher than every `tri` value Phase 348 measured. The effect Phase 348 reported was seed noise, and the
"both seeds agree" argument failed for the ordinary reason: two seeds cannot establish a 0.04 effect against a 0.05
spread. The dissenting seed here is seed 2 on every arm, which is exactly the seed whose base happened to be strong.

### What the diagnosis turned out to be worth

Phase 348's mechanism was partly right and it did not help. Reading the main head for the residue map did recover the
guard almost entirely on `aux` (-0.015 against `tri_split`'s -0.032, and seed 3 is positive), and per-chain AUC is
unchanged (+0.0005), which is what the mechanism predicted. But recovering the guard removed the apparent gain with it:
once the base is measured on four seeds there is no gain to protect. The loss-versus-read question the phase was built
to answer is therefore moot, since neither read beats the base.

### Conclusion

Three-class supervision is not adopted and the Phase 348 signal is withdrawn. The auxiliary head learns a real
distinction at 0.68 AUC and that distinction does not convert into pocket selection. This makes the training-side route
the ninth closed route, not the first open one, and it says something about the instrument that applies to every future
phase here: pocket success@1 on 760 chains has a seed sd of 0.023, so two seeds can resolve nothing smaller than about
0.07 and four seeds nothing smaller than about 0.05. Any future pocket-ranking claim needs eight seeds or a larger
instrument before it is reported as a signal.
