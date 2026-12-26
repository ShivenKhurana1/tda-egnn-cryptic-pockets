# Phase 412 pre-registration — unfreeze the encoder

Written before any code for this phase exists. GPU, Kaggle.

## 0. Why this is the remaining lever

Every route tested since Phase 379 rearranges the output of a **frozen** featurizer, and all of them
are now closed: grouping (380), ranking rules (381, 409), a learned scalar scorer (382, 409), the
candidate budget (408), the pocket representation (410), the displayed-pocket cap (411), and the
P2Rank union (337). The binding term is **coverage at a fixed budget**: 14 of 37 homology-clean
cryptic chains have no candidate pocket at the site at K = 30, and no downstream stage reaches them.

Coverage at K = 30 is decided by exactly one thing — whether any site residue is among the 30 most
probable. Phase 408 measured where they sit on the chains we miss: the median rank of the best-ranked
site residue is **31** on CV and **32** on the clean 37, against a budget of 30. They are just outside.

Unlike every expansion route, a coverage gain from better probabilities needs **no guard relief at
all**, because K does not change and the residues shown do not grow. This is the one lever that
improves the shipped metric without touching the constraint that killed Phases 337, 408 and 409.

The stack runs **four frozen language models** — ESM-2 3B, ESM-2 650M, ProtT5, SaProt 650M — each
projected by a zero-initialised linear layer and added into the EGNN hidden state. Only the head has
ever been trained. The strongest published CryptoBench result fine-tunes ESM-2. Unfreezing has never
been tried in this project.

## 1. Stage 412a, which is what this pre-registration governs

A deliberately small, paired experiment that isolates the encoder from everything else.

**Architecture, both arms identical.** `facebook/esm2_t33_650M_UR50D` at revision
`08e4846e537177426273712802403f7ba8261b6c` (the HEAD sha established by the Phase 407 survey; the
weights there are byte-identical to their first upload), a per-residue linear head on
`last_hidden_state`, nothing else. No geometry, no topology, no second encoder, no EGNN.

- **Arm F (frozen)** — encoder in `eval()` with `requires_grad=False`; only the linear head trains.
- **Arm T (tuned)** — the top **6** of 33 transformer blocks plus the final layer norm are trainable at
  LR 1e-5; the head trains at 1e-3, as in arm F. Everything below block 27 stays frozen. Six blocks
  rather than all 33 because the optimiser state for a fully unfrozen 650M does not fit the GPU
  alongside activations, and because the task is a shallow readout.

Both arms: the same CryptoBench 4-fold partition used by Phases 322b, 394b and 397c, held out by
fold; the same residue labels the stack uses; the same fixed epoch count with no early stopping, which
is this project's convention; the same seeds; the same data order; the same head initialisation per
seed. **The only difference between F and T is whether six encoder blocks receive gradient.**

**What the kernel emits.** Per-residue probabilities for all 1,040 chains (CV 760, strict 114,
test-other 166) under both arms, as `phase412a_preds.pt`, scored locally afterwards with
`pockets327.py` exactly as Phases 396, 408, 409 and 411 did. No scoring logic is written twice.

## 2. The comparison that is valid, and the one that is not

**Valid: T against F.** Same architecture, same data, same schedule, paired by chain.

**Not valid: either arm against the shipped stack.** A linear probe on one encoder will be far worse
in absolute terms than four encoders plus geometry plus topology plus an EGNN. Nothing in 412a may be
compared to 0.6947, 0.7118 or any published figure, and no figure from it may be reported as a
project result. Stage 412a answers "does unfreezing change the representation", not "is the stack
better". Whether a gain survives inside the stack is stage 412b's question and nothing here
pre-empts it.

## 3. Gates

- **G1** — the fold partition is the one Phases 322b/394b/397c used: same chain-to-fold map, verified
  by chain key against the pinned `folds.json` (`5s93p?revision=1`, sha256
  `ced97a50b55504007216165167a1b3995312434ee50f7f93f8728fca3c6ac67d`), and the same per-fold sizes.
- **G2** — arm F's encoder weights are bit-identical before and after training, and arm T's are
  changed in exactly blocks 27-32 plus the final layer norm and **nowhere else**. Checked by
  per-parameter tensor comparison, not by a global norm.
- **G3** — the label vectors and chain sets match the stack's: 1,040 chains, the per-population counts
  760 / 114 / 166, and the positive rate per population recorded before training.
- **G4** — the two arms consume the same chains in the same order in every epoch, verified by a hash
  of the per-epoch index sequence; and the head initialisation for a given seed is identical across
  arms, verified by a parameter hash before the first step.

## 4. Verdicts, with predictions stated before running

- **V1 — does unfreezing improve the representation?** Pooled residue PR-AUC, T minus F, on CV
  out-of-fold. Expectation: **+0.02 to +0.08**. Fine-tuning reliably helps a pooled residue task, and
  this is the prediction I hold most confidently.
- **V2 — does it improve coverage, which is the only thing that matters?** Pool reach at K = 30 on CV,
  computed from each arm's own probabilities. Expectation: **+0.01 to +0.05**.
- **V3 — which moves more?** Expectation: the residue-level gain exceeds the reach gain, because reach
  is a coarse top-30 set-membership property and a probability can improve a lot without crossing the
  rank-30 boundary on any new chain.
- **V4 — does it overfit 673 chains?** Expectation: **yes, visibly** — the tuned arm's advantage is
  smaller on the cryptic populations than on CV, because they are out-of-distribution relative to the
  training folds in a way the held-out CV folds are not.

## 5. Decision rule, fixed now

If **reach at K = 30 on CV rises by at least +0.02** in arm T over arm F, stage 412b runs: the full
stack head trained on the tuned encoder's embeddings against the same head on frozen embeddings, which
is the only way to learn whether the gain survives the other three encoders and the EGNN.

If it does not, the encoder route is closed **at this scale and with this recipe** — six blocks, one
encoder, a linear head, 673 training chains — and that is a narrower statement than "fine-tuning does
not help". The remaining untested route would then be test-time conformer generation, scoped in Phase
383 and never run.

A residue-level gain with no reach gain does **not** satisfy the rule. Phase 409 is the precedent: a
real improvement on a proxy that does not reach the shipped metric is not an improvement.

## 6. Limits, stated before running

One seed per arm unless the GPU budget allows two. Phase 397 measured reseed variance of up to 0.0263
in success@3 on the cryptic set, so a single-seed difference in a *set-membership* endpoint like reach
is weakly powered; the residue-level endpoints are paired over ~290,000 residues and are not. If reach
moves less than the reseed noise, I will say the experiment could not resolve it rather than reporting
the sign.

This phase cannot improve the ranking. Phases 409 and 410 closed that, and better probabilities do not
fix a stage that cannot tell a site from a decoy. The claim under test is strictly about coverage.

---

## Amendment, after the v1 run ran out of memory (added before v2 was pushed)

The v1 kernel (`kernelId 154956571`) passed every gate, completed arm F seed 0 and arm T seed 0
folds 0-2, then died with `CUDA out of memory` at arm T seed 0 fold 3 epoch 0 on a 14.56 GiB T4.
The cause was a defect in my training loop, not in the experiment: `train_one` ended with
`del model, enc; torch.cuda.empty_cache()` but never released the AdamW optimizer, which held the
six tuned ESM-2 blocks in `param_groups` and two moment tensors each in `.state` -- roughly 1.4 GiB
stranded per arm-T fold, so the fourth fold could not allocate 20 MiB. Arm F was unaffected because
its optimizer holds only the 1,280-parameter head, which is why all four of its folds ran.

Three changes, none of which touch the experiment:

1. `opt.state.clear(); opt.param_groups.clear()` and `del opt, ..., before` before
   `torch.cuda.empty_cache()`.
2. The dump is written after EVERY fold, carrying `folds_done`; v1 saved only after a complete
   arm and so discarded three finished arm-T folds. Local scoring must refuse any arm with
   `folds_done < 4`.
3. A per-fold `torch.cuda.max_memory_allocated()` print and a `peak_gib` diagnostic, so a future
   failure is diagnosable from the log.

Unchanged: the model, revision, `N_TUNE = 6`, `EPOCHS = 10`, `SEEDS = (0, 1)`, both learning rates,
the folds, the labels, the data order (`RandomState(1000 * seed + fold)`), the head initialisation
and all four gates. The four cells spliced from 394b are byte-identical to v1's. I floated trimming
to one seed when I reported the failure; I am NOT doing that, because per-fold saving removes the
reason for it -- the loop finishes both arms of seed 0 before seed 1 starts, so a late failure now
leaves a complete paired comparison on disk -- and because two seeds is what the pre-registration
specifies and what makes a reach difference resolvable against Phase 397's reseed variance.

Nothing in the v1 log is a result. Arm F seed 0's CV out-of-fold residue ROC-AUC 0.8541 /
PR-AUC 0.3257 is recorded here only as the figure v2 must reproduce if the fix is inert with
respect to arm F; arm T produced no retained prediction at all, so V1-V4 were not evaluable.
Arm T's training loss fell 1.0729 -> 0.0415 across ten epochs against arm F's 1.1724 -> 0.9103,
which is consistent with V4's predicted overfitting but is training loss, not held out, and is
not evidence for or against any verdict.

---

## Second amendment, after the v2 run ran out of memory at the same place

v2's per-fold save worked (arm F seed 0 complete, 733 out-of-fold chains; arm T seed 0 three of
four folds, 545 chains, both preserved) and v2's peak-memory diagnostic then showed that my v1
diagnosis was only part of the story. Peak allocation per fold:

| fold | arm F | arm T |
|---|---|---|
| 0 | 2.59 | 6.80 |
| 1 | 5.07 | 9.74 |
| 2 | 7.56 | 12.68 |
| 3 | 7.47 | OOM |

**Arm F grows too**, by 2.49 GiB a fold -- which is ESM-2 650M in fp32 (652M x 4 B = 2.43 GiB), not
optimizer state, and arm F's optimizer holds only a 1,280-parameter head. So the retained object is
the encoder itself. Arm T's 2.94 GiB a fold is that plus gradients for the 118M tuned parameters
(0.47 GiB): 2.90 against 2.94 observed. v2's `opt.state.clear()` did work -- the moment tensors are
gone from the arithmetic -- but it was not the dominant term, and in v1 I had no per-fold
measurement, so "arm F completed all four folds" was consistent with the optimizer story without
establishing it. That inference was underdetermined and I should have said so.

`nn.Module` graphs are reference cycles. CPython's refcounting never frees a cycle and
`torch.cuda.empty_cache()` only returns blocks that are already free, so neither released the
encoder; arm F's drop at fold 3 (7.56 -> 7.47) is the generational collector running on its own.
The fix is `gc.collect()`, twice, before `empty_cache()`, with `prm.grad = None` to drop the
gradient term deterministically.

**GATE 5, new in v3**: after the free, the residual allocation must be within 0.5 GiB of the
baseline captured before any model was built, asserted at every fold. If the encoder is still held,
the run now dies at the first fold, about 18 minutes in, rather than after 2.4 hours.

Unchanged again: the model, revision, `N_TUNE`, `EPOCHS`, `SEEDS = (0, 1)`, both learning rates,
the folds, the labels, the data order, the head initialisation and gates 1-4. The four cells
spliced from 394b are byte-identical to v1's and v2's. Arm F seed 0's CV out-of-fold residue
ROC-AUC 0.8541 / PR-AUC 0.3257 reproduced exactly between v1 and v2, which is the evidence that
these are memory-management changes and not changes to the computation; v3 must reproduce it again.
