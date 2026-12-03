# Phase 353 pre-registration: is the final layer the wrong layer?

Fixed before `build_nb353a.py` was written and before any embedding other than the final layer was extracted.

## Why this phase exists

An audit of the representation turned up something no phase has ever tested. Every protein-language-model embedding in this
project is taken from `last_hidden_state`: 61 occurrences across the repo, zero alternatives, and no layer sweep anywhere. The
shipped model uses **four** language models and all four are pinned to their final layer:

| stream | model | layers | dims | where it enters |
|---|---|---|---|---|
| main | `esm2_t36_3B` | 36 | 2560 | baked into `phase48_cryptobench_graphs_esm3b.pt` as `x[:, 27:2587]` |
| `plm` | `esm2_t33_650M_UR50D` | 33 | 1280 | computed in-kernel, zero-initialised `plm_proj` |
| `plm2` | `prot_t5_xl_half_uniref50-enc` | 24 | 1024 | computed in-kernel, zero-initialised `plm2_proj` |
| `plm4` | `SaProt_650M_PDB` | 33 | 1280 | computed in-kernel, zero-initialised `plm4_proj` |

The final layer of a masked language model is the layer most specialised for token reconstruction, and for structural tasks it is
routinely not the most informative one. The project has invested heavily in representation *diversity* across model families,
which Phase 322e confirmed was worth +0.0066 pooled PR, and has never once varied *depth* within any of them.

This matters because of where the project says its constraint is. Phase 334 concluded the ceiling "needs better residue
probabilities not a new objective". Phase 337 showed existence on the union pool is 0.930 against a realised 0.693, so selection
is the wall. Then eleven selection and training routes failed in a row, every one of them fed probabilities from a representation
that was chosen by default rather than measured.

## What this phase is, and is not

This is **stage 1 only**: a layerwise linear probe. It trains no EGNN, produces no pocket metric, and cannot move the headline.
Its entire job is to decide whether the expensive stage 2 is worth GPU time. Strict top-3 stays 0.693 whatever it returns.

Stage 2 is deliberately not specified here beyond its cost, because its design depends on which model passes. The asymmetry is
large and is the reason stage 1 probes two models:

- If **650M** (or another in-kernel stream) passes, stage 2 is nearly free. Those projections are zero-initialised and absent
  from `pretrain266_full_seed{seed}.pt`, which `fit_es` loads with `strict=False`, so changing which hidden state feeds them
  costs no re-ingestion, no re-pretraining and no checkpoint mismatch. It is the same per-fit cost as Phase 352.
- If **3B** passes, stage 2 is expensive. The main stream is baked into the blob and the pretrained trunk expects final-layer
  statistics in those columns, so an honest test needs re-extraction and eight new pretrainings.

## Instrument

The 760 train+val CryptoBench chains are the gate instrument everywhere in this project. The probe uses a fixed random subsample
of **200 of them**, drawn with `RandomState(353)` before any embedding is extracted, with the CryptoBench union labels from
Phase 291 and the same four folds from `folds.json`. The probe is fit on three folds and evaluated on the held-out fold, pooled
over all four, so no residue is scored by a probe that saw its chain.

Chains are subsampled, never residues, so pooled PR and ROC keep their usual meaning on the subset and the fold structure is
preserved. 200 chains is about 61,000 residues at roughly 5 percent positives.

## The probe

One linear layer on the raw per-residue embedding, nothing else: no structure, no topology, no dihedrals, no graph. That is the
point, because it isolates what the representation carries from what the EGNN can reconstruct. Trained in torch on the GPU with
identical hyperparameters for every layer and every model, fixed before the run: AdamW, lr 1e-3, weight decay 1e-4, 60 epochs,
`pos_weight` from the training split, batch 8192, no early stopping and no per-layer tuning. Any tuning per layer would let the
best layer win on its hyperparameters instead of its content.

Features are standardised per dimension using the training folds' mean and standard deviation, computed inside each fold and
never across the held-out one. This is not a tuning choice but a fairness requirement: different layers of a transformer have
very different activation scales, and without it a single fixed learning rate would favour whichever layer happens to be scaled
conveniently.

## Layers

Nine per model, at fixed relative depths 0.25, 0.375, 0.5, 0.583, 0.667, 0.75, 0.833, 0.917, 1.0 of the stack. `hidden_states`
index 0 is the embedding output, so relative depth 1.0 is the final layer and reproduces current practice exactly.

- 3B (36 layers): 9, 14, 18, 21, 24, 27, 30, 33, 36
- 650M (33 layers): 8, 12, 17, 19, 22, 25, 27, 30, 33

## Primary endpoint and the multiplicity problem

Picking the best of nine layers and then testing it against the last layer is a biased comparison, and this project does not get
to make that mistake after Phase 349. So the primary is a **layer chosen before the run**: relative depth 2/3, which is 3B layer
24 and 650M layer 22, the depth the literature most often reports as best for structural tasks. Its pooled PR against the final
layer's, with a 2000-fold bootstrap over chains, is the primary.

The argmax over all nine is reported as well, as an explicitly exploratory secondary, with its interval Bonferroni corrected
across the nine comparisons. Reporting both is what keeps the pre-specified test honest while still letting the sweep show its
shape.

## Gate for stage 2

Stage 2 runs if, for either model, **either** the pre-specified layer clears +5 percent relative pooled PR over the final layer
with a bootstrap interval excluding zero, **or** the argmax clears +5 percent relative with its Bonferroni-corrected interval
excluding zero. Five percent relative is set against Phase 322e's +0.0066 absolute on a base of about 0.49, which is about +1.3
percent relative and was worth confirming; a depth effect smaller than four times that is not worth eight pretrainings.

## Kill criterion, and what a null does not license

If no layer clears the gate, the depth question is closed for the probed models **at the level of linear decodability**, and the
representation branch is recorded as closed with that qualifier attached.

Stated in advance because it is the limitation that matters: the EGNN consumes these embeddings nonlinearly and in a geometric
context, so a layer that probes no better could still train better, and a probe null is weaker evidence than a training null.
This phase does not claim otherwise. What it does claim is that a probe null makes stage 2 a bad bet, which is the only decision
it was built to inform.

## Cost

One GPU kernel. 650M over 200 chains is about 1.5 minutes of forward pass by Phase 322b's measured 7.2 minutes for 942 chains;
3B is roughly five times that per chain. Nine layers held in fp16 is about 1.4 GB for 650M and 2.8 GB for 3B, and the two models
are processed one at a time and freed. Probe fits are seconds each on GPU. Estimated well under one GPU hour in total.

650M is probed **first** and its results are saved before 3B is attempted, because 3B has never been downloaded inside these
kernels and Phase 322a recorded Kaggle egress throttling on large fetches. If the 3B download fails the phase still returns a
complete 650M answer, which is also the cheaper half of the stage 2 decision. The quota is not circumvented: if a push is
refused for quota, the phase waits for the reset.

---

# Result

Two kernels, about 23 GPU minutes in total. 200 CV chains, 60,782 residues, 3,647 positives (6.000%), the Phase 291 union
labels and the four `folds.json` folds. Nine layers per model, fold-out predictions pooled, 4000 shared chain bootstraps.

## ESM2-650M (33 layers)

| hidden_states | relative depth | probe PR | probe ROC | relative to final |
|---|---|---|---|---|
| 8 | 0.24 | 0.1498 | 0.7064 | -52.9% |
| 12 | 0.36 | 0.1947 | 0.7439 | -38.6% |
| 17 | 0.52 | 0.2059 | 0.7494 | -35.0% |
| 19 | 0.58 | 0.2175 | 0.7524 | -31.4% |
| **22** | 0.67 | 0.2340 | 0.7720 | **-26.2%** (pre-specified) |
| 25 | 0.76 | 0.2611 | 0.7896 | -17.7% |
| 27 | 0.82 | 0.2719 | 0.7997 | -14.3% |
| 30 | 0.91 | 0.3055 | 0.8295 | -3.7% |
| **33** | 1.00 | **0.3173** | **0.8338** | current practice |

Pre-specified layer 22: -0.0832 (-26.2%), 95% [-0.1053, -0.0618]. Argmax layer 30: -0.0117 (-3.7%), Bonferroni 95%
[-0.0317, +0.0086]. **Both gates fail.**

## ESM2-3B (36 layers)

| hidden_states | relative depth | probe PR | probe ROC | relative to final |
|---|---|---|---|---|
| 9 | 0.25 | 0.1495 | 0.6926 | -48.5% |
| 14 | 0.39 | 0.1674 | 0.7157 | -42.3% |
| 18 | 0.50 | 0.1907 | 0.7272 | -34.3% |
| 21 | 0.58 | 0.2163 | 0.7516 | -25.5% |
| **24** | 0.67 | 0.2060 | 0.7556 | **-28.8%** (pre-specified) |
| 27 | 0.75 | 0.2335 | 0.7687 | -19.4% |
| 30 | 0.83 | 0.2657 | 0.7886 | -8.3% |
| 33 | 0.92 | 0.2923 | 0.8107 | +0.8% |
| **36** | 1.00 | 0.2904 | 0.8057 | current practice |

Pre-specified layer 24: -0.0836 (-28.8%), 95% [-0.1110, -0.0572]. Argmax layer 33: +0.0022 (+0.8%), Bonferroni 95%
[-0.0173, +0.0215]. **Both gates fail.**

## Verdict

**Stage 2 is not justified and does not run.** Both models are close to monotonically increasing in depth, the final layer is
the best or is statistically tied with the layer below it, and no alternative layer comes near the +5% gate. The project's
default, chosen without measurement, was the right choice. 3B layer 33 is the only layer anywhere above its final layer, by
+0.8% with an interval spanning zero, which is not a reason to re-extract embeddings and re-pretrain eight checkpoints.

The prior that motivated this phase is simply wrong here. Mid-depth advantage is reported in the literature for secondary
structure and contacts; the target here is cryptic ligand-binding sites, which track function and conservation rather than
local geometry, and function-level information in a masked language model concentrates late. That is a hypothesis this phase
suggests and does not test.

## An observation this phase did not set out to make

650M probes **better** than 3B: 0.3173 against 0.2904 pooled PR at the final layer, on the same chains, folds and residues.
The 1280-dimensional auxiliary stream is more linearly informative about cryptic sites than the 2560-dimensional main stream
the architecture is built around. No interval is given because per-residue predictions were not retained across the two
kernels and no paired cross-model bootstrap was computed, so this is an observation and not a result. It is worth a cheap
check later, since the two streams enter the model very differently: 3B through the pretrained trunk, 650M through a
zero-initialised 16-dimensional projection.

## What this closes, and what it does not

Closed: selecting a better frozen layer. For both probed models, at the level of linear decodability, there is nothing to pick.

Not closed, and explicitly outside this phase: fine-tuning or LoRA on the language model, which adapts the representation to the
task rather than selecting among frozen ones, and using a structure-prediction model's internal trunk representations as node
features, which the repo has never done (Phases 343 to 345 used Boltz-2's outputs, not its representations). This phase is
evidence about layer choice, not about whether the representation is sufficient.

## Error recorded

The first run passed `facebook/esm2_t36_3B` as the 3B repo id, which is the string the project's filenames and dataset slugs
use; the HuggingFace id is `facebook/esm2_t36_3B_UR50D`. HuggingFace rejected it and the 3B arm was skipped with its exception
captured. The pre-registered ordering, 650M probed and saved before 3B is attempted, meant the failure cost nothing but a
second 12 minute kernel. The 3B rerun was given its own slug, `phase353a-layer-probe-3b`, so the 650M output stayed
retrievable rather than being replaced by a new version of the same kernel.

## Caveat found while building Phase 354, recorded here rather than left implicit

HuggingFace's `EsmEncoder` appends `all_hidden_states[i]` as the *input* to layer `i` for `i` below the stack height, and the
final entry is the output of the last layer **after** `emb_layer_norm_after`. So in the tables above the final layer is the only
one that is layer-normalised; the other eight are raw layer inputs. Per-dimension standardisation inside the probe removes mean
and scale differences but not the per-token normalisation, so the final-against-others comparison is not perfectly matched.

This does not change the verdict. Among the eight mutually matched, un-normalised layers the trend is monotone on its own
(650M 0.1498 at depth 0.24 rising to 0.3055 at depth 0.91; 3B 0.1495 rising to 0.2923), so "deeper is better" holds without
relying on the final layer at all. The only quantity the mismatch could affect is the last step, which is -3.7% for 650M and
+0.8% for 3B, both already inside the gate's rejection region. Phase 354 caches at a layer input and reconstructs the normalised
output itself, so it is not exposed to this.
