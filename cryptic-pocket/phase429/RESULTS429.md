# Phase 429 results — the holo oracle on success@3, and the amendment it forces

Pre-registered in `prereg429.md`. No GPU, nothing trained. **All four gates passed. My own prediction
Y2 is refuted, and the pre-registered decision rule says the Boltz closure must be amended.**

```
GATE J PASSED -- 180 chains joined, 0 unjoined, 0 residue-count mismatches
GATE H PASSED -- clean cryptic holo_struct-apo_re AUC +0.0366 (published +0.0366), rest +0.0067
GATE K        -- apo_re's clean-cryptic success@3 is 0.3333 (4/12); NOT asserted equal to the
                 shipped pipeline's 0.6216 (23/37), which is a different model and a different set
GATE L        -- per-seed figures computed alongside the seed-mean
```

## 1. The result

On the homology-clean cryptic cohort (n = 12), handing the model the true holo structure:

| quantity | gain over `apo_re` | 95% CI | chains |
|---|---|---|---|
| residue AUC *(Phase 384, reproduced)* | **+0.0366** | [−0.0188, +0.0959] | 9 up / 12 |
| **success@3** | **+0.1667** | [+0.0000, +0.4167] | **2 up, 0 down** |
| success@3, `y_main` labels | +0.1667 | [+0.0000, +0.4167] | 2 up, 0 down |

**The oracle converts to success@3 4.6× more than it converts to residue AUC.** `apo_re` gets 4 of 12;
`holo_struct`, `holo_3di` and `holo_all` all get 6 of 12.

**This refutes Y2 and meets O1**, the bar I fixed in advance at +0.08 — the same threshold Phase 384
used for AUC. Y6 held: I predicted the relative gain would be larger on a thresholded metric, and it is.
The pre-registered consequence of O1 being met is that **`BOLTZ.md` section 3's argument does not hold
as written**, and it has been amended rather than left standing.

## 2. Three things that bound it, all of which must be read with the number

**It is two chains.** 4/12 to 6/12. The bootstrap interval's lower bound is exactly **+0.0000** because
no chain moves the other way, so O3 is also met: the interval does not exclude zero.

**Only 2 of 8 individual seeds improve** — this is what GATE L was for. The per-seed differences are
`+0.000, −0.083, +0.083, +0.083, +0.000, +0.000, +0.000, +0.000`, a mean of **+0.0104**, sixteen times
smaller than the +0.1667 the seed-mean ensemble gives. The gain is an ensembling effect at the decision
boundary: no single run moves more than one chain, and one run moves one chain the wrong way. The
seed-mean is Phase 384's own estimator and this project's published one, so +0.1667 is the figure the
pre-registered rule is read against — but reporting it without the per-seed line would misrepresent it.

**The baseline is 0.3333, not 0.6216.** This dump is Phase 312's single stack3 run, which gets 4/12 on
these chains where the shipped pipeline gets 23/37 on the clean 37. **Headroom measured at 0.33 does not
transfer to 0.62.** GATE K exists to keep that visible, and it is the single largest reason not to read
+0.1667 as the shipped pipeline's headroom.

## 3. What is not met

**O2 is NOT met.** +0.1667 is below the **+0.178** needed to close the clean 37's gap from 0.6216 to the
0.80 target. Even taken entirely at face value, and even granting a *perfect* conformer, the oracle does
not reach the target on its own.

## 4. The control cohorts behaved as predicted

- **Y4 held** — the non-cryptic `rest` cohort gains **+0.0352** on success@3 (108/142 to 113/142), five
  times less than the cryptic cohort, and with 5 of 8 seeds positive it is the better-supported of the
  two despite being far smaller.
- **Y5 held** — `holo_all` is within 0.03 of `holo_struct` on the clean cryptic cohort; both give 6/12.
- `apo` and `apo_re` are identical on every cohort, so the apo re-run reproduces the apo run exactly at
  the success@3 level.
- The **leaked** cryptic chains gain more than the clean ones under `holo_all` (+0.2500 against +0.1667),
  the same direction Phase 384 found for AUC: leakage inflates the apparent ceiling.

## 5. Where this leaves the conformer route

Not closed, and not shown to reach the target. The honest status is **open and bounded**: a perfect
conformer is worth somewhere between nothing and about +0.17 of success@3 on a weak baseline, resting on
two chains, with only two of eight runs reproducing it. That is a materially different claim from the one
I wrote in `BOLTZ.md`, which said the route was closed on a measurement that was *4.6× too small because
it was the wrong metric*.

What would settle it is the same oracle on the **shipped** pipeline rather than Phase 312's run: the
pocket stage is cheap, but the holo-informed probabilities are not — they need the Phase 312 kernel
re-run against the shipped stack, which is GPU work. Until then the closure stands amended, not restored.
