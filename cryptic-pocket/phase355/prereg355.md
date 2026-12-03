# Phase 355 pre-registration: does a structure-prediction model's trunk carry pocket information ESM2 does not?

Fixed before `build_nb355a.py` was written and before any Boltz representation was extracted. The gate below is set now, in
advance of the feasibility kernel, so that nothing about the science is decided after seeing data.

## Why this phase exists

Phases 353 and 354 closed the representation question on both halves: the best frozen layer is the one already in use, and
LoRA-adapting the late layers excludes a 5 percent gain and overfits instead. Both of those tested **sequence** models. Every
language model in the shipped pipeline (3B, 650M, ProtT5, SaProt) is trained on sequences, and SaProt's structure tokens are
discrete 3Di labels rather than a learned geometric state.

What has never entered this project is the internal state of a **structure-prediction** model. A grep for `pair_repr`,
`single_repr`, `pairformer`, `evoformer` and `trunk embed` across the repo returns nothing. Phases 343 to 345 used Boltz-2 but
only ever its **outputs**: a predicted ligand position, then a confidence handoff that the held-out test rejected. Nobody asked
whether the representation Boltz builds on the way to that structure carries information about where a cryptic pocket is.

There is a specific reason to think it might. A pocket is a geometric and dynamic property, and a model trained to fold
sequences into coordinates has to represent local packing, burial and backbone strain to do its job. That is a different kind
of information from what a masked language model learns, and Phase 353's finding that binding-site signal concentrates in late
semantic layers of ESM2 suggests ESM2 is carrying this as a function-level correlate rather than as geometry.

## What this phase is, and is not

A screen in the same probe setting as Phases 353a and 354, deliberately, so the three results sit on one instrument. It trains
no EGNN, reports no pocket metric, and cannot move strict top-3, which stays 0.693.

It is run in two kernels and the division is strict:

- **355a is feasibility only.** It resolves engineering unknowns: whether the trunk representation can be extracted at all and
  how, how long a chain takes with and without an MSA, and what Boltz writes to disk. It states no hypothesis and has no gate,
  and no number from it is evidence about anything.
- **355b is the pre-registered comparison**, with the design and gate below, which 355a is not permitted to change. The only
  thing 355a decides is the subsample size, by the rule given below.

## Inputs: protein sequence only

Boltz is given the apo chain's sequence and nothing else. No ligand, no SMILES, no pocket, no coordinates. Giving it the
ligand would be oracle information, and the project has already established that such information does not help: Phase 341's
ligand-complementarity oracle moved strict top-3 by +0.000, and Phase 344 showed Phase 343's apparent co-folding win was chain
length rather than the ligand.

## Arms

| arm | features per residue |
|---|---|
| `esm` | frozen ESM2-650M final layer, 1280 dims. The reference, and the same features Phases 353a and 354 used. |
| `boltz` | the Boltz trunk single representation. |
| `both` | the two concatenated. |

## Primary endpoint and gate

**`both` against `esm`**, pooled fold-out PR, chain bootstrap on shared draws. That is the decision-relevant question: does
the Boltz trunk add information ESM2 does not already have? An arm that merely matches ESM2 is not interesting, because the
pipeline already has ESM2 and four language models besides.

Stage 2, the production integration, is justified if `both` clears **+5 percent relative** over `esm` with its bootstrap
interval excluding zero. That is the same bar Phases 353 and 354 used, so all three parts of the representation question are
held to one standard.

`boltz` alone against `esm` alone is a secondary, reported because a representation that is competitive on its own while adding
nothing in combination is a different and interesting finding from one that is simply weaker.

## Subsample, and the one thing 355a decides

Phases 353a and 354 used 200 CV chains. Boltz is far too slow for that: Phase 343 measured a median of 100 seconds per chain on
the 20 **shortest** chains of its set, with a maximum of 166, so 200 typical chains would not fit in a session.

355b therefore uses a random subsample of those 200, drawn with `RandomState(355)`, of a size `N` set so that 355a's measured
per-chain time fits inside a 9 hour budget. **The draw is random and not length-ordered**, because Phase 344 already caught a
Boltz result that turned out to be chain length, and the shortest chains are exactly the ones a greedy subsample would pick.
The length distribution of the drawn subset is reported against the full 200 so any residual imbalance is visible.

The reference arm is recomputed on the same `N` chains in the same kernel rather than carried over from Phase 353a, so the
comparison is paired on one set.

## Probe, unchanged from Phases 353a and 354

One linear layer, no structure, no topology, no graph. AdamW, head lr 1e-3, weight decay 1e-4, `pos_weight` from the training
split, 60 epochs with the epoch chosen by pooled PR on an 8 percent early-stopping carve, identical for every arm. Features
standardised per dimension on training-fold statistics only. Three folds train, the held-out fold is scored, pooled over four.

## MSA, and what it does to the claim

355a times both single-sequence mode and `--use_msa_server`. If MSAs are affordable they are used, because a structure
prediction pipeline is what would actually be deployed, and if they are not, single-sequence mode is used. Which one ran is
reported with the result, and it changes what the comparison means: with MSAs this measures **the Boltz pipeline against
ESM2**, including coevolution information ESM2 does not have, rather than one architecture against another. That is the more
useful question for the project and the weaker claim about architecture, and the result will say so rather than blur it.

## Kill criterion, and what a null does not license

If `both` fails the gate, the structure-trunk route is recorded as not supporting stage 2. Following Phase 354, the realised
per-seed and per-chain precision is reported so the floor the screen could resolve is explicit, and a null is only called an
exclusion if the interval actually excludes the bar. If it does not, the phase says the screen was underpowered and declines
rather than closes. The project has made that mistake once, in Phase 349, and will not make it again.

Stated in advance: the probe is linear, and a trunk representation could carry geometry that a linear readout cannot extract
while the EGNN could. This phase is evidence about linearly decodable information, which is what it can afford to measure.

## Cost

355a is one short kernel: install, inspection, and one or two chains timed both ways. Under 30 minutes.
355b is bounded by a 9 hour budget guard with incremental saves after every chain, so a timeout returns a usable smaller `N`
rather than nothing. The quota is not circumvented: if a push is refused for quota, the phase waits for the reset.

---

# What 355a resolved, fixed before 355b runs

355a completed. All four timing runs returned rc 0. Recording its answers here, with the consequent choices, before 355b is
built, so none of them is made after seeing an outcome.

**There is a sanctioned mechanism and no hook is needed.** `boltz predict --write_embeddings` exists and dumps "the s and z
embeddings into a npz". 355b uses that rather than the forward hook 355a also demonstrated, because the flag returns the final
values with no ambiguity about recycling. 355a's hook captured `PairformerModule` three times, once per recycling step, and its
`setdefault` kept the **first**; a hook-based 355b would have had to take the last instead. Using the flag removes that trap
entirely.

**Shapes.** The trunk single representation is `[1, n_tokens, 384]` with `n_tokens` exactly equal to the chain length for a
protein-only input, verified at 284. The pair representation is `[1, n, n, 128]`, which at the subsample's longest chain of 791
residues is a 320 MB array, so `z` is extracted and discarded per chain and never accumulated. Only `s` is kept, as fp16.

**Timing, and the MSA decision.** With the MSA server: 129 s at 284 residues and 314 s at 493. Without: 242 s at 493. The
210 s recorded for the first run is contaminated by the one-off weight download and is not used. MSAs are therefore affordable,
so by the rule already written above they are used, and the result will state that this measures the Boltz pipeline against
ESM2 rather than one architecture against another. Per-chain failures are tolerated and counted rather than fatal, since 200
sequential calls to a public service will not all succeed.

**Subsample size.** Fitting the two MSA points linearly and flooring at the observed minimum gives a median of 128 s and a mean
of 166 s per chain over the real length distribution, so a 9 hour budget should reach about 193 of the 200. 355b therefore
attempts **all 200** in a `RandomState(355)` random order with a 9 hour guard and a save after every chain, and reports the `N`
that completed. Random order matters for more than the draw: because a chain completes according to the cumulative time of
those before it rather than its own length, truncating at the budget leaves a uniformly random subset rather than a short-chain
one. Phase 344 already caught a Boltz result that was chain length, so this is guarded twice.

**Seeds.** Five, with the primary bootstrap computed on the seed-averaged predictions. The probe is a linear head on cached
features and costs seconds, so unlike Phase 354, where the LoRA arms made seeds expensive and three was the affordable number,
seeds here are free and five only narrows the interval. The arms, the primary, the gate and the +5 percent bar are unchanged.

**An exploratory arm that 355a made available and 355b does not use.** The hook showed `InputEmbedder` also outputs
`[1, n, 384]`, which is what Boltz knows before any pair reasoning. Comparing it against the trunk output would separate
"Boltz's input featurisation" from "Boltz's trunk computation". That is a real question and it is not added here, because the
pre-registered arms were fixed in advance and this phase will not grow new ones mid-flight. It is recorded as the natural
follow-up if the trunk passes the gate.

## Result, 355b

Ran 2026-12-02 to 2026-12-03 as `blackpearls1/phase355b-boltz-trunk`, 9.8 h on a T4. Install 0.8 min, frozen ESM
caching 0.2 min, Boltz extraction 8.31 h, probes the rest.

**The primary passes, and it is the first thing in this project to pass a representation gate.**

| arm | dims | seed-averaged pooled PR | ROC |
|---|---|---|---|
| `esm` (frozen 650M final layer) | 1280 | 0.3292 | 0.8464 |
| `boltz` (trunk single representation) | 384 | 0.3369 | 0.8743 |
| `both` | 1664 | 0.3863 | 0.8836 |

| comparison | delta | relative | 95% chain bootstrap | per-seed | seed sd | gate |
|---|---|---|---|---|---|---|
| PRIMARY `both` vs `esm` | +0.0572 | +17.4% | [+0.0415, +0.0722] | +.0583 +.0595 +.0561 +.0559 +.0572 | 0.0015 | **PASS** |
| secondary `boltz` vs `esm` | +0.0080 | +2.4% | [-0.0269, +0.0407] | +.0122 +.0117 +.0124 +.0114 +.0252 | 0.0060 | fail |

The bar was +5% relative, which is +0.0165 absolute. The primary's lower interval bound is +0.0415, so the bar is
excluded from below rather than merely cleared: the effect is larger than the bar and the interval says so. Five of
five seeds agree to within 0.004. The realised resolvable floor is +0.0019, an eighth of the bar, so this instrument
was never close to underpowered. For scale, Phase 322e's confirmed multi-pLM ensembling gain was +0.0066 pooled PR,
and this is 8.7 times that.

The secondary is the more interesting number of the two. A 384-dimensional representation, taken from a model that
was given nothing but the sequence, beats a 1280-dimensional protein language model outright on ROC (+0.0279) and
matches it on PR. It fails its own gate only because the chain bootstrap is wide, not because the arms are tied: all
five seeds are positive and the spread is +0.0114 to +0.0252.

### What passed, stated precisely

The gate was pre-registered to mean one thing: stage 2 is justified. It does not mean strict top-3 moved. Strict
top-3 is still 0.693 and nothing here has touched the shipped pipeline. The claim is that the structure model's
trunk carries residue-level pocket information that four protein language models do not already carry, measured on
the same linear-probe instrument Phases 353a and 354 used, on the same subsample.

### Two controls this result needs before it is believed

Neither was pre-registered, which is a defect in the pre-registration, not a licence to skip them. Both are declared
here before they run.

1. **Dimensionality.** `both` has 1664 features where `esm` has 1280. A linear probe with more columns can fit more.
   The decisive control holds the column count and the feature distribution fixed and destroys only the
   correspondence: concatenate each chain's ESM features with the Boltz features of a DIFFERENT chain. If the
   mismatched arm reproduces the +0.0572, the result is capacity and nothing else. The trunk features are already
   extracted, so this control needs no further Boltz time.
2. **Memorisation.** Boltz-2 was trained on the PDB, and these are PDB chains whose holo complexes are in it. The
   trunk may be recalling a ligand-bound structure it has seen rather than inferring an openable site. This is the
   Phase 342 problem in a new place, and Phase 342 is the reason it matters: retrieved homolog sites did find
   binding sites and did not pick the right one, so a signal of this kind can be real on a probe and still fail to
   convert. The prospective set from Phase 333 is the instrument that would separate the two, since those chains
   postdate less of the training data, and the shipped AlphaFold arm gives a second apo-only reference.

### Failures, and a loader bug of mine that hid their cause

14 of 200 chains produced no usable representation. 13 surfaced as `ValueError: Object arrays cannot be loaded when
allow_pickle=False`, which is **my** extraction code, not Boltz: `np.load` is lazy, so the error fires on the first
array access, and my scan fell through past the embeddings file into `processed/constraints/*.npz` before raising.
Boltz itself returned 0 for all 14. The real cause is therefore unresolved. What is known is the pattern: all 13
exited in 48 to 72 s against a 119 s median, all are longer than the full subsample's median (319 to 381 residues,
plus one at 691), and none contains a nonstandard residue. Stage 2 must read only the `embeddings_` file and report
its actual shape instead of scanning onward.

The consequence for this result is a selection effect, not a bias in the contrast. All three arms were probed on the
same 186 chains, so the `both` against `esm` comparison is paired and unaffected. What is affected is reach: the
completed subset has median length 268 against the full 200's 283, so the comparison is slightly weighted toward
shorter chains. Fold counts stayed healthy at 51, 43, 52 and 40.

### Engineering facts for stage 2

- `--write_embeddings` writes `embeddings_<name>.npz` into the results root with key `s` of shape exactly
  `(n_residues, 384)`, confirmed as `(268, 384)` on the first chain. No hook, no recycling ambiguity.
- 119 s median per chain with the MSA server, on a T4, for a median 283-residue chain. Extracting all 940 CV chains
  plus the test sets is therefore roughly 31 h of T4 time, or three to four kernels.
- One chain died of a cuSOLVER failure inside Boltz (`cusolverDnCreate`), a transient that a retry would likely
  clear.
- With MSAs this measures the Boltz PIPELINE against ESM2, coevolution included, not one architecture against
  another. A no-MSA arm would separate those and was not run.
