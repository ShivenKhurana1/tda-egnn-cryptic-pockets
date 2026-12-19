# Phase 397 pre-registration — like-for-like run variance on the cryptic instrument

Committed before any model is trained. Phase 396 V4 measured **+0.0789 [+0.0261, +0.1404]** between
disjoint 4+4 seed halves of one run, against this line's **+0.02 adopt bar**. That is an upper bound,
because a 4-seed half is noisier than the 8-seed ensembles every arm used. This phase replaces it with
the real figure.

## 1. The question splits in two, and only one of them governs the nulls

`fit_es` seeds with `torch.manual_seed(seed); np.random.seed(seed)`, and 394b loads
`pretrain394a_full_seed{seed % 8}.pt`. So **seeds 8–15 reuse the same eight pretrain checkpoints** and
vary only the finetune. That is not a limitation here — it is exactly the decomposition needed:

- **Arm A — finetune-only variance.** Every arm refuted in Phases 331–358 was 8 finetune seeds on one
  fixed pretrain set. So **finetune-seed variance is the quantity that governs those refutations**, and
  arm A measures it like-for-like: 8-seed ensemble of seeds 8–15 against the published 0–7, same
  pretrain, same data, same protocol. ~15 min.
- **Arm B — full two-stage variance.** Fresh pretrain seeds 8–15 as well, then a stack on top of them.
  This governs the **headline figure** 0.6491, which carries both stages' seed noise. ~80 min.

Phase 396's 4+4 split measured neither of these: it varied the finetune seed within one run at half
the ensemble size. Both arms here are 8-vs-8.

## 2. Verdicts

All on the cryptic 114 (now fully homology-clean) and the test-other 166, Phase 327 geometry, depth 3,
with a **paired** chain bootstrap, since both runs score the same chains.

- **V1 — arm A.** |success@3(seeds 8–15) − success@3(seeds 0–7)| on the cryptic 114.
  - **≥ 0.02 ⇒ the +0.02 adopt bar sits at or inside finetune-run noise**, and the ~20 arms refuted in
    Phases 331–358, plus Phase 380's +0.017 and Phase 381's +0.004 near-misses, are underpowered in a
    way no phase has accounted for.
  - **< 0.02 ⇒ the bar survives**, and Phase 396 V4's 0.0789 was an artifact of 4-seed halving.
- **V2 — arm B.** The same for the full two-stage retrain, which bounds the headline figure.
- **V3 — is arm B larger than arm A?** Pretraining variance should add, so B ≥ A is expected. If B < A
  the two-stage noise is not simply additive and neither estimate is a clean bound.
- **V4 — does the direction of Phase 396's paired published-vs-retrain contrast survive?** That
  contrast was −0.0439 [−0.1053, +0.0088] with no run-variance term. With arm A and arm B in hand, the
  honest comparison is whether −0.0439 is distinguishable from the run-to-run spread at all.

## 3. Gates

- **G1 (hard)** — arm A must load **the same eight pretrain checkpoints** as the published run:
  asserted at build time that the `locate(...)` line still names `pretrain394a_full_seed{seed % 8}`,
  and at run time that all eight files resolve.
- **G2 (hard)** — the new seeds are **disjoint** from 0–7, asserted in the notebook (`range(8, 16)`
  present, `range(8)` absent), and the prediction dump is written under a new filename so nothing
  overwrites Phase 394's.
- **G3 (hard)** — the scored sets must match Phase 394b exactly:
  `{'train': 673, 'val': 60, 'test': 182, 'pocketminer': 34, 'csb_cryptic': 99}`, and the Phase 386
  finetune exclusion must still drop exactly 27 chains from a 700-chain split.
- **G4 (hard)** — scoring both runs must reproduce Phase 396's published-side figures from the same
  code path: cryptic 114 success@3 **0.6491** and success@1 **0.5351** for seeds 0–7. Any drift means
  the comparison is between code versions, not seeds.
- **G5** — arm B's pretrain must reach the same gates 394a did: pool exactly **6,927**, dataset and
  split both 6,927, protocol identical.

## 4. The expectation I am held to

I expect **arm A in the range 0.02–0.06** — at or above the bar, but well under Phase 396's 0.0789,
because doubling the ensemble size should roughly halve the spread. I expect **arm B slightly larger
than arm A**. I expect **test-other to stay stable** (Phase 396 gave +0.0120 there) because its base
rate is higher and n is larger.

If arm A lands **below 0.02**, my reading of Phase 396 V4 was wrong, the adopt bar is sound, and the
twenty refutations stand unweakened. I will say so plainly rather than reaching for the upper bound.

## 5. Limits

- Two runs give **one paired difference per arm** — a point estimate of the spread, not an interval on
  it. The chain bootstrap quantifies chain sampling, not how typical this seed pair is. Saying more
  would need many runs.
- This measures variance **within one protocol**, holding the 92/8 split at `RandomState(42)` and the
  data fixed. Variance across reasonable protocol choices is larger and unmeasured.
- Nothing here re-tests any refuted arm. It measures the bar they were judged against; re-running them
  is a separate, much larger job.
- The external-pretraining limit stands: ESM2-3B, ProtT5 and SaProt saw homologs of all 114.
