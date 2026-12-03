# Phase 354 pre-registration: can adapting the representation beat selecting from it?

Fixed before `build_nb354.py` was written and before any adapter was trained.

## Why this phase exists

Phase 353 closed one half of the representation question and sharpened the other. Selecting a better **frozen** layer is dead:
both 650M and 3B are near-monotone in depth and the final layer is best or tied, so there is nothing to pick. That says nothing
about whether the frozen representation is *sufficient*, only that its best slice is the one already in use.

Everything this project has ever trained is a roughly 500,000-parameter EGNN, `h=128, L=4`, sitting on top of language-model
features that are never updated. Four language models contribute 6144 frozen dimensions per residue and not one gradient has
ever reached any of them. That is the largest untouched lever in the project and the last one with a plausible mechanism:
adapting a representation to a task is a different operation from choosing among fixed views of it, and Phase 353's own finding
that the task-relevant signal concentrates in the late layers says where to adapt.

## What this phase is, and is not

A **screen**, run in the probe setting rather than in the production model, deliberately. It answers one question: does
LoRA-adapting the late layers of 650M make the representation measurably more informative about cryptic sites than the frozen
representation, under an identical linear readout? It trains no EGNN, touches no pocket metric, and cannot move strict top-3,
which stays 0.693.

Stage 2, if this opens it, is the production integration: the language-model forward pass moves inside the training loop,
pretraining has to be redone, and kernels get much slower. That is a large spend and the only reason this screen exists.

## Instrument, identical to Phase 353a on purpose

The same 200 CV chains drawn with `RandomState(353)`, the same Phase 291 union labels, the same four `folds.json` folds, the
same 4000 shared chain bootstraps, the same pooled fold-out PR. Reusing the instrument means the frozen arm here should
reproduce Phase 353a's 0.3173, which is a built-in control on the whole pipeline.

## Arms

| arm | what it does |
|---|---|
| `frozen` | linear head on frozen `last_hidden_state`, 60 epochs. Should reproduce Phase 353a. |
| `frozen_plus` | `frozen` then 6 further head-only epochs. The control for the extra training the LoRA arms get. |
| `lora6` | `frozen` then 6 epochs updating LoRA adapters on the top **6** layers jointly with the head. |
| `lora12` | the same with the top **12** layers, so a null cannot be blamed on adapting too little. |

Every arm begins from a fully converged 60-epoch head on frozen features, so the LoRA arms differ from `frozen_plus` only in
whether gradients reach the language model. That is the contrast, and `frozen_plus` is what makes it clean.

## LoRA, fixed in advance

Rank 8, alpha 16, on the query and value projections of the targeted layers. `A` is initialised small and random, `B` at zero,
so at step 0 a LoRA arm is **bit-identical** to the frozen model and any movement is adaptation rather than reinitialisation.
Base weights stay frozen. Language-model learning rate 2e-4, head 1e-3, AdamW, gradient accumulation over 8 chains, autocast
fp16 compute over fp32 weights, no per-arm tuning. 245,760 trainable adapter parameters for `lora6`.

Standardisation is computed once from the frozen training-fold features and then held fixed for every arm, including while the
features underneath are changing. A standardisation that moved with the adapter would let an arm win by rescaling.

## Efficiency, and why it is also the right design

Phase 353 found the signal concentrates late, so adapting late layers is where the mechanism is. It is also about four times
cheaper: the hidden state at the first adapted layer is cached once under `no_grad` and the forward and backward pass only
covers the layers above it. Caching uses the full token sequence including the terminal tokens, because the remaining layers
attend over them, and the terminal tokens are stripped only at the end.

Before any training the reconstruction is verified numerically: continuing the stack from each cache point with adapters
disabled must reproduce the full model's `last_hidden_state`. The phase asserts this and prints the deviation, because a
partial-stack forward is exactly the kind of thing that can be silently wrong.

## Epoch selection

Eight percent of each training fold is held out as an early-stopping set, the epoch is chosen by pooled PR on it, and the
held-out fold is then predicted once. This mirrors `fit_es`, the production fit semantics, and is applied identically to all
four arms. Training-fold PR is reported beside held-out PR so overfitting is visible rather than inferred.

## Primary endpoint and gate

Pooled fold-out PR, each LoRA arm against `frozen_plus`, paired per seed, with a chain bootstrap on shared draws. Three seeds.
Stage 2 is justified if either LoRA arm clears **+5 percent relative** with its bootstrap interval excluding zero, the same bar
Phase 353 used, so the two halves of the representation question are held to one standard.

## What a null does and does not mean, stated because of Phase 349

Three seeds is a screen. If the result is null, this phase **declines to open stage 2** and does not close the route. It will
report the floor it could resolve, computed from the realised per-seed spread, so a later powered run can size itself. The
project has already recorded one route as closed on an instrument its own pre-registration called inadequate and that will not
happen twice.

A positive result also carries a caveat fixed here: the production EGNN already sees structure, topology and four language
models, so it may already recover whatever the adapter learns. A win in this screen is evidence that adaptation adds
information to the representation, not yet that it adds information to the model.

## Cost

Caching is one frozen pass over 200 chains, about 2 minutes by Phase 353a's measured rate. `lora6` is roughly 4 minutes per
fold and `lora12` twice that, so three seeds of both is about 2 to 2.5 GPU hours; the frozen arms are seconds. Results are
saved after every arm and seed and a wall-clock guard stops the run before the session limit, so a timeout still returns
whatever finished. The quota is not circumvented: if a push is refused for quota, the phase waits for the reset.
