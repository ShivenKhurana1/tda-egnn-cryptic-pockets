# Phase 432b pre-registration — reweighted training, with the weighting chosen after 432a refuted its first candidate

Written after `locate432.py` reported and before any line of the kernel. Stage (b) of Phase 432.

## 0. What 432a changed about this design

`prereg432a.md` section 5 committed in advance to one of two paths. The path it took is the
second: **B1 and B2 are both refuted**, so the openness story is wrong and this document must
say what the weighting is instead, and why, before the kernel exists.

```
T1 cavity, PRED vs SITE (misses)   median +1.014  +8/-6   p 6.70e-01   (B1 predicted positive and clearing)
T2 packing, PRED vs SITE (misses)  median +32.52  +10/-4  p 7.85e-02   (B2 predicted negative and clearing)
B5 site packing  miss 235.5 vs hit 236.8  p 0.183  -> REFUTED
```

The missed sites are **not** more collapsed than the places the model points at instead — by
median they carry slightly *more* local alpha-sphere volume (7.02 against 6.55) — and they are
**not** more packed than the sites we hit. Two consequences, both binding on this design:

1. **Packing is not the weight.** 432a section 5's conditional is spent; `pack` does not
   identify the chains we fail on, so weighting by it would be weighting by noise.
2. **Phase 431's `crypt_apo` finding must be held much more loosely than I stated it.** The two
   cavity instruments disagree on the same chains: `6tx0_B` has Phase 300 voxel count **0** and
   the **highest** alpha-sphere score in the miss table (14.00); `3ly8_A` has 0 and 9.00;
   `7o1i_A` has 0 and 8.67. A perfect 6-against-6 separation that a direct alpha-sphere
   measurement contradicts on half its own rows is not a finding to build on. It is a candidate
   to test, which is what this phase does.

What survives 431 and 432a together is narrow and negative: the chains we miss are not
distinguishable from the chains we hit by any *input-side structural* descriptor either phase
measured — chain length, site size, site fraction, burial, radius of gyration, segment count,
local packing or local cavity volume. The only reliable separator is the model's own output
(`p_site_mean` 0.166 against 0.661; `rank_best` 32.5 against 1).

## 1. So the weighting is chosen two ways, deliberately in tension

Because no input feature identifies the hard chains, there are exactly two honest families:

- **Hard-example weighting**, which uses the model's own residual rather than an input feature.
  Standard, needs no proxy, and is the one family the 431/432a evidence positively supports.
- **Crypticity weighting**, which uses Phase 300's voxel count as a per-chain training weight.
  Its validity is in doubt after 432a, and that is the point: on the *training* pool the count
  covers **747 of 760** CV chains (its sparseness on the clean 37, 12 of 37, is a property of
  the test instrument, not of the pool), so it is cheap to test and the test is informative
  either way.

Both act on `p`, the only stage Phase 431 leaves with headroom.

## 2. Arms

Baseline and four candidates, **8 seeds each**, on Phase 394b's stack3 training exactly as
published (673 train / 60 val / 182 test after the Phase 386 finetune exclusion; node dim 2638;
`pos_weight` 20.73). Measured cost from 394b's own log: **1.3 min per seed, 10.7 min for 8**,
so five arms is about 55 minutes on a T4.

| arm | change to the published training | nothing else differs |
|---|---|---|
| **G0** | none — the reproduction control | — |
| **W2** | focal loss on the residue BCE, gamma = 2 | — |
| **W4** | focal loss, gamma = 4 | — |
| **C1** | per-chain weight `1 + 1*[crypt_apo <= 414]` (2x on closed-site chains) | — |
| **C3** | per-chain weight `1 + 3*[crypt_apo <= 414]` (4x) | — |

`TC = 414` is Phase 300's own fitted threshold, not refitted here. A train chain with no stored
count keeps weight 1, and the count of such chains is reported.

## 3. Selection, and the line this phase will not cross

Phase 431 showed CV success@3 and clean-37 success@3 are driven by different things, so
selecting on the plain CV would again select for non-cryptic performance. Selecting on the
clean 37 would be selection on a test instrument. Neither is allowed. The rule, fixed here:

- **Selection instrument**: out-of-fold per-chain residue AUC on the **cryptic-enriched subset
  of the CV pool** (`crypt_apo <= 414`), plus the published val PR, both computed inside the
  kernel. One arm is named the candidate on this basis, before any clean-37 figure is read.
- **Guard**: the candidate must still satisfy Phase 327's guard on all four populations, with
  the size limb on `size3` (the MEAN top-3 pocket size <= 25, Phase 328's own field; **not**
  `shown3`, the defect Phase 428 found in Phase 423).
- **Reported endpoint**: clean-37 success@3 for the named candidate, reported **once**, with the
  paired McNemar against the shipped pipeline, baseline first (`mcnemar(ref, alt)` — the
  argument order Phase 428 found reversed in Phase 423).
- **Adoption bar**: the standing +0.02 on CV success@3 (`NULLS.md` section 0), unchanged.

Every arm's figures on every population are reported whether or not it was the candidate, so
the selection is auditable and no arm is quietly dropped.

## 4. Gates

- **GATE R** — G0 reproduces Phase 394b's published per-seed val PR to 0.01 on all 8 seeds
  (0.4757, 0.4676, 0.4669, 0.4754, 0.4614, 0.4980, 0.4477, 0.4741). Without this the arms are
  not comparable to anything.
- **GATE S** — the split sizes and node dim match 394b exactly: train 673, val 60, test 182,
  node dim 2638, `pos_weight` within 0.01 of 20.73.
- **GATE W** — the weighting is inert when it should be: with gamma = 0 the focal loss equals
  the published BCE to 1e-6, and with all weights 1 the C-arm loss equals it to 1e-6. Asserted
  numerically inside the kernel, not by inspection.
- **GATE T** — the per-chain weights are what section 2 says: the count of train chains with
  `crypt_apo <= 414`, the count with no stored count, and the realised mean weight, printed and
  asserted against the arm's definition.
- **GATE D** — predictions are saved after every arm, not at the end (Phase 412's lesson).

## 5. Predictions, recorded before the kernel exists

- **D1** G0 reproduces (GATE R passes). If it does not, nothing else in this phase is readable.
- **D2** No arm clears +0.02 on CV success@3. I expect the standing bar to go unmet again.
- **D3** The focal arms (W2, W4) move CV success@3 by less than 0.01 in absolute value: hard-
  example weighting on a training set whose hard examples are not the cryptic ones should do
  very little.
- **D4** The crypticity arms (C1, C3) raise cryptic-enriched CV AUC but **not** clean-37
  success@3 — the same dissociation Phase 430 found for the fine-tuned encoder.
- **D5** No arm reaches 30/37 on the clean 37. Stated plainly because that is the target, and I
  do not expect a loss reweighting to find seven chains.

## 6. What a null here licenses

If D2 and D5 hold, the two cheap training-side levers are spent, and the remaining lever is
new cryptic training data through Phase 427's pairing machinery — which needs weeks and a fresh
egress decision from the user for 100 to 220 sequences to `api.colabfold.com`. This phase is
what makes that cost defensible or unnecessary, so it is worth its 55 minutes either way.

---

## 7. Amendment to section 3, written before the kernel exists and before any figure

Section 3 named the selection instrument as "out-of-fold per-chain residue AUC on the
cryptic-enriched subset of the CV pool". Building it exposed a problem section 3 did not
anticipate, so the design is fixed here rather than bent later.

Phase 394b's published `fit_es` trains on `splits["train"]` (673) and **early-stops on
`splits["val"]` (60)**. There is no out-of-fold prediction in that path at all, and the val
split cannot serve as the selection instrument either, because early stopping has already
consumed it — selecting an arm on the same 60 chains that chose its stopping epoch is not a
held-out measurement.

The fix, fixed here:

- **Stage 1, GATE R only.** G0 on the published path exactly: `fit_es`, 8 seeds,
  `splits["train"]` and `splits["val"]`. Its only job is to reproduce the published per-seed
  val PR and so tie this kernel to the literature. No arm is compared on this path.
- **Stage 2, every arm including G0.** 4-fold cross-validation over the 733 CV chains that
  carry a CryptoBench fold (the same 733 Phase 412a produced out-of-fold predictions for),
  with **fixed epochs and no early stopping**, so no fold needs a validation set and nothing
  is selected on data it was stopped on. The epoch count is **10**, the median of 394b's own
  eight published early-stopping epochs (10, 9, 10, 11, 11, 11, 11, 11), chosen here before
  any arm is run and not tuned.
- **GATE X**, added here: G0's fold-path CV success@3 must fall within Phase 397c's measured
  reseed variance (0.0263) of the published 0.6947. This is what ties the fixed-epoch fold path
  to the shipped figure; without it a fold-path arm is comparable only to other fold-path arms.
- **Seeds**: 4 per arm on the fold path (5 arms x 4 seeds x 4 folds x ~1.3 min is about 105
  minutes), 8 on the published path for G0. Arms are compared on the seed mean, and every
  per-seed figure is saved so a seed-level paired test is possible later.

Everything else in section 3 stands: the candidate is named on the cryptic-enriched
out-of-fold AUC before any clean-37 figure is read, the guard is checked on `size3`, the
clean-37 endpoint is reported once with McNemar baseline-first, and the adoption bar is the
standing +0.02 on CV success@3.

### 7a. One measured detail of the focal arms, recorded before the run

Focal loss changes the magnitude of the loss, not only its shape. Measured locally on CPU with
the published `pos_weight` of 20.73: the raw focal loss is **0.414x** the BCE at gamma = 2 and
**0.219x** at gamma = 4, so at a fixed learning rate the W arms would have been training at an
effectively lower rate, confounding reweighting with a smaller step. The kernel therefore
normalises the modulation to mean 1 per batch, which leaves gamma = 0 exactly equal to the
published BCE (GATE W) and brings the scale to **1.384x** and **1.615x**.

The residual is not zero and is not claimed to be: the modulation is positively correlated with
the per-residue loss, so no reweighting of this family can change relative emphasis while
holding the mean fixed. Two things bound it. The direction is now *upward* rather than a
four-fold shrink, and the optimiser is AdamW, which normalises updates by gradient magnitude,
so a near-uniform rescale of the loss largely cancels in the step. GATE W prints both ratios so
the record carries the number rather than the claim.
