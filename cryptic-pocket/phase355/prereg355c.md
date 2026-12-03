# Phase 355c pre-registration: is 355b's +17.4% residue-level information, or capacity?

Written and committed before the kernel runs. 355b's primary passed at +0.0572 pooled PR (+17.4%, 95% chain
bootstrap [+0.0415, +0.0722]), and its Result section named two controls that the pre-registration should have
contained and did not. This phase runs the first of them. The second, memorisation, needs the Phase 333 prospective
set and is a separate phase.

## The threat

`both` has 1664 columns where `esm` has 1280. Three distinct things could produce a gain that looks like structural
insight:

1. **Capacity.** A linear probe with 384 more columns fits more, whatever is in them.
2. **Chain-level statistics.** The Boltz features might carry a per-chain signal, for example "this chain is
   pocket-rich" or "this chain is well folded", with no per-residue content. Pooled PR is computed across all
   residues of all chains at once, so a per-chain offset alone raises it.
3. **Residue-level information**, which is the only reading that justifies stage 2.

## Arms

Six, all probed on 355b's completed 186 chains, with 355b's instrument unchanged: linear head, training-fold
standardisation, epoch chosen by pooled PR on an 8 percent carve, 4 folds, 5 seeds, 4000 chain bootstraps.

| arm | columns | what it is |
|---|---|---|
| `esm` | 1280 | the reference, as in 355b |
| `both` | 1664 | ESM concatenated with the chain's own trunk features, as in 355b |
| `noise` | 1664 | ESM concatenated with 384 columns of standard Gaussian noise. Pure capacity. |
| `shuffle_within` | 1664 | ESM concatenated with the chain's OWN trunk features, rows randomly permuted within the chain. Chain-level statistics are preserved exactly, residue correspondence is destroyed. |
| `mismatch` | 1664 | ESM concatenated with trunk rows drawn with replacement from a DIFFERENT chain. Both correspondence and chain identity are destroyed, the feature marginals of a real chain are kept. |
| `boltz` | 384 | the trunk alone, as in 355b, carried along for continuity |

`esm` and `both` are recomputed rather than copied, so every comparison in this phase is paired within one run.

## Gate, fixed now

355b's result survives only if `both` beats **every** one of `noise`, `shuffle_within` and `mismatch` by at least
+5% relative with the 95% chain bootstrap excluding zero. All three, not the mean of the three, and not two of
three.

Three readings are possible and each has its own consequence, written down before the numbers exist:

- **All three controls near zero and `both` clears all three.** 355b's gain is residue-level. Stage 2 is justified
  and the memorisation control becomes the next question.
- **`noise` near zero but `shuffle_within` large.** The gain is chain-level, not residue-level. That is a far weaker
  result: it would mean the trunk is a per-chain quality signal, which cannot rank pockets within a chain, and
  since every pocket-ranking question in this project is within-chain it would close the route. Phase 350's
  openability signal failed in a related way.
- **`noise` itself large.** The instrument rewards columns as such, which would retrospectively weaken Phase 353a
  and 354 as well, since both compared representations of differing size. That would be the most consequential
  outcome of the three and the one most worth knowing.

## What this phase cannot do

It cannot address memorisation. Every control here is built from the same trunk features, so if those features
encode a remembered holo complex, all six arms encode it and the comparison is blind to it. Nothing here licenses a
claim that the trunk generalises to proteins Boltz has not seen.

It also cannot say anything about strict top-3, which stays 0.693 until features enter the real pipeline.

## Cost

No Boltz time. 355b's trunk extraction is mounted as a kernel source. Six arms times five seeds times four folds of
a linear probe, which Phase 354 measured at 1.6 to 3.1 min per fit for a comparable size, so well under an hour.

## Result, 355c

Ran 2026-12-03 as `blackpearls1/phase355c-trunk-controls`, version 3. **All three gates pass.** 355b's gain is
residue-level: it is not capacity, not chain-level statistics, and not the feature marginals of a real chain.

| arm | columns | pooled PR | ROC |
|---|---|---|---|
| `esm` | 1280 | 0.3292 | 0.8464 |
| `both` | 1664 | 0.3863 | 0.8836 |
| `noise` | 1664 | 0.3219 | 0.8401 |
| `shuffle_within` | 1664 | 0.3256 | 0.8457 |
| `mismatch` | 1664 | 0.3151 | 0.8412 |
| `boltz` | 384 | 0.3369 | 0.8743 |

The gate, `both` against each control:

| comparison | delta | relative | 95% chain bootstrap | gate |
|---|---|---|---|---|
| `both` vs `noise` | +0.0644 | +20.0% | [+0.0498, +0.0795] | **PASS** |
| `both` vs `shuffle_within` | +0.0608 | +18.7% | [+0.0468, +0.0746] | **PASS** |
| `both` vs `mismatch` | +0.0712 | +22.6% | [+0.0563, +0.0857] | **PASS** |

The diagnostic, each control against `esm`, which is where the phase actually earns its keep:

| control | delta vs `esm` | 95% chain bootstrap | reading |
|---|---|---|---|
| `noise` | **-0.0073** | [-0.0116, -0.0030] | 384 extra columns of noise make the probe WORSE, and the interval excludes zero |
| `shuffle_within` | -0.0036 | [-0.0106, +0.0033] | null: permuting the rows within a chain destroys the whole gain |
| `mismatch` | -0.0140 | [-0.0205, -0.0081] | worse than noise: plausible but wrong features mislead more than nonsense does |
| `boltz` alone | +0.0080 | [-0.0269, +0.0407] | as in 355b |

### What this settles

**Capacity is refuted, and refuted in the strong direction.** The instrument does not reward columns, it mildly
penalises them: `noise` is 0.0073 below `esm` with the interval excluding zero. This retrospectively strengthens
Phases 353a and 354, both of which compared representations of differing size and could have been accused of the
same confound.

**Chain-level statistics are refuted.** `shuffle_within` keeps every per-chain column mean exactly and reorders only
the rows, and it lands at -0.0036, statistically indistinguishable from `esm`. So essentially none of 355b's
+0.0572 is a per-chain quality or pocket-richness signal. The information is attached to specific residues. This is
the reading that matters for the project, because every pocket-ranking question here is within-chain, and a
chain-level signal could not have ranked anything.

`mismatch` landing below `noise` is a small bonus observation: real trunk features from the wrong chain are more
harmful than Gaussian noise, which is what one expects if the probe learns to trust those columns and they then lie.

### What remains

Memorisation, untouched and now the only surviving threat. Boltz-2 trained on the PDB and these are PDB chains
whose holo complexes are in it, so every arm in this phase shares whatever the trunk remembers and the comparison
is blind to it. Phase 342 is the precedent that makes this more than a formality: retrieved homolog sites did find
binding sites and did not pick the right one, so a signal can be real, residue-level and still fail to convert.

Strict top-3 is still 0.693. Nothing has entered the shipped pipeline.
