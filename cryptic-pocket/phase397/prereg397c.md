# Phase 397c pre-registration — run variance on the CV 760, the instrument the bar is applied on

**This is a post-hoc extension of Phase 397, written after seeing its result.** Phase 397 measured
8-vs-8 run variance on the cryptic 114 and test-other 166 and then had to concede that the adopt bar is
**+0.02 on the CV 760** (`NULLS.md` §1), which neither arm scored. The thresholds below were fixed
before this kernel ran, but after the Phase 397 numbers were in hand — a weaker guarantee than
`prereg397.md` §§1–5 carry, and this file says so rather than reading as though it were planned.

## 1. What is reseeded, and why it is the right arm

Phase 322b is the CV instrument: stack3 on the **published Phase 266b checkpoints**,
`for seed in range(8): for f in range(4)` — 8 seeds x 4 folds, inner early stopping, 25.5 min published.
Its `phase322b_cv_preds.pt` is the `cv` group in `p327_records.pkl`, so it is the source of every CV
figure the ~20 refuted arms were judged on.

Reseeding its finetune to **seeds 8–15 while loading `pretrain266_full_seed{seed % 8}.pt`** is the exact
analogue of Phase 397 arm A — finetune-only variance on the published protocol — on the population where
the bar actually lives. Arm B has no analogue here and is not attempted: a fresh pretrain would change
the checkpoints every refuted arm shared.

Note that `rs = np.random.RandomState(1000 * seed + f)` reseeds the **inner early-stopping split** as
well, so this measures the protocol's whole seed dependence, not just weight initialisation. That is
the published protocol's own behaviour and is left exactly as it is.

## 2. Verdicts

CV 760, out-of-fold, Phase 327 geometry `("grow", 30, 12.0, 3)`, depth 3, paired chain bootstrap.

- **V1 (primary)** — |success@3(seeds 8–15) − success@3(seeds 0–7)| on the CV 760.
  - **>= 0.02 ⇒ the +0.02 adopt bar sits at or inside run noise on its own instrument**, and the ~20
    arms refuted in Phases 331–358, plus Phase 379's +0.017 and Phase 381's +0.0040 near-misses, are
    underpowered in a way no phase has accounted for.
  - **< 0.02 ⇒ the bar survives where it is applied**, and Phase 397's concern does not transfer from
    the eval sets to the selection instrument.
- **V2 — churn.** The count of chains that flip either way, which Phase 397 showed is the stable
  quantity where the net is not. Reported beside V1 and not used to decide it.
- **V3 — is the flip direction asymmetric?** Phase 397 found both arms moved test-other *down* on all
  four metrics, their shared factor being the seed draw 8–15. If CV shows the same asymmetry, the net is
  a real seed-draw effect rather than cancellation; if flips are balanced, the net is cancellation.
- **V4 — pooled held-out PR-AUC per seed**, against the published 0.3870–0.3905 apo and ~0.4033–0.4243
  all-structure range, as a protocol-level sanity check independent of the pocket stage.

## 3. Gates

- **G1 (hard)** — the pretrain template must still name `pretrain266_full_seed`, asserted at build time,
  and all eight published checkpoints must resolve at run time.
- **G2 (hard)** — seeds are **8–15**, asserted in the notebook (`range(8, 16)` present, `range(8)`
  absent from the training loop), and the dump is written as `phase397c_cv_preds.pt` so nothing
  overwrites Phase 322b's.
- **G3 (hard)** — the CV set must be unchanged: 760 chains, 4 folds, and the kernel's own
  `assert n_cov == 490` sibling-coverage check must still hold.
- **G4 (hard)** — scoring the **published** dump through this phase's code path must reproduce
  CV success@3 **0.6947368421052632** and success@1 **0.5223684210526316**, which Phase 380's sweep and
  Phase 395's benchmark agree on exactly. Any drift means the comparison is between code versions.
- **G5** — the shortcut gate from Phase 397: `p` reconstructed from a dump must reproduce the stored
  `p` of a real `records327.py` rebuild at max |dp| 0, or the records are rebuilt instead.

## 4. The expectation I am held to

Two readings of Phase 397 pull in opposite directions and I will not hide behind the range:

- **Cancellation** says the net shrinks with n. At 5–11% churn, ~40–85 CV chains flip; if flips were
  balanced the net would be roughly sqrt(60)/760 ~ 0.010, under the bar.
- **Asymmetry** says it does not. Phase 397's test-other flips were lopsided and consistently downward
  in *both* arms (+2/-7, +1/-7, +7/-12, +4/-15), which is a real property of the seed draw. Scaled to
  760 chains that asymmetry would put the net near -0.04, over the bar.

**I predict the net lands between 0.01 and 0.04, and I lean to it being at or just above the bar rather
than far below it**, because the Phase 397 asymmetry was reproducible across two arms and cancellation
was not what I observed. I expect **churn of 5–12%**, i.e. 38–91 CV chains.

If the net lands **below 0.02**, then the bar survives on the instrument where it is applied, Phase
397's concern does not transfer, and the twenty refutations stand unweakened on this count. I will say
that plainly rather than reaching for the churn figure to keep the concern alive.

## 5. Limits

- One paired difference again: a point estimate of spread, not an interval on it.
- Finetune-only. Pretraining variance on CV is unmeasured and would need fresh 266b checkpoints.
- Within one protocol, with the fold assignment and the 8% inner split rule held fixed.
- This does not re-test any refuted arm; it measures the bar they were judged against.
- The external-pretraining limit stands: ESM2-3B, ProtT5 and SaProt saw homologs of these chains.
