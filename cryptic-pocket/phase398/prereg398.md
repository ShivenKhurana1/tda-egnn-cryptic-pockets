# Phase 398 pre-registration — improving the cryptic instrument by selecting only what replicates

## 0. Why this phase exists, and why it could not have been run before

Phases 379, 380, 381 and 382 each swept one axis of the pocket stage and each measured the result on a
**single training run** (the published 322e seeds 0-7). Three of them produced a near-miss against the
+0.02 adopt bar: Phase 379 at +0.017, Phase 381 at +0.0040, Phase 382 at +0.0175/+0.0263 on strict114
rank 1. Each was recorded as "not adopted" and left there.

Phase 397 then measured what reseeding alone does, and Phase 397c measured it on the instrument the bar
is applied to. Two findings from that work make the old sweeps re-examinable:

1. **On the cryptic 114 the +0.02 bar is worth 2.3 chains and reseeding moves 3** (Phase 397c, ratio
   0.76). So a single-run contrast on the cryptic set cannot support adoption at +0.02 **at all**. Any
   selection on that population has to come from replication across runs, not from one margin.
2. **The run-to-run instability is in the thresholded pocket readout, not the model** (Phase 397c V4:
   pooled held-out PR-AUC reproduces to +0.0004 in the mean while success@3 churns 56 of 760 chains).
   The pocket stage is therefore both where the noise enters and where a configuration change has
   leverage -- it is the right thing to sweep, and the wrong thing to trust one run of.

What is new is the data, not the idea. Four independent prediction dumps over the cryptic 114 now exist,
and two over the CV 760. No earlier sweep had more than one of each. This phase spends no GPU time: it
re-scores dumps.

## 1. The runs, stated precisely

Cryptic 114 and test-other 166:

| id | dump | seeds | pretrain pool | pretrain checkpoints |
|---|---|---|---|---|
| A | `phase322e_all_preds.pt` | 0-7 | 7,004 | Phase 266b |
| B | `phase394b_all_preds.pt` | 0-7 | 6,927 (Phase 386 clean) | Phase 394a |
| C | `phase397a_all_preds.pt` | 8-15 | 6,927 | **Phase 394a, reused under `seed % 8`** |
| D | `phase397bs_all_preds.pt` | 8-15 | 6,927 | Phase 397b_pre, fresh |

CV 760:

| id | dump | seeds | pretrain checkpoints |
|---|---|---|---|
| P | `phase322b_cv_preds.pt` | 0-7 | Phase 266b |
| Q | `phase397c_cv_preds.pt` | 8-15 | **Phase 266b, reused under `seed % 8`** |

**"Independent" is doing limited work here and I will not overstate it.** B, C and D share the same
6,927-chain training set and the same 92/8 split; only seeds differ. B and C share one set of pretrain
checkpoints, so B-vs-C is a finetune-only difference; only D has its own pretraining. So there are
**three independent finetunes and two independent pretrainings**, not three independent runs. P and Q
likewise differ in finetune seed only. A differs from B/C/D in training pool as well as seeds, so it is
not part of the matched set and is reported but never selected on.

## 2. The protocol this phase keeps

The project's rule is: **select on the CV 760, report on the cryptic instrument.** Phase 397c showed the
+0.02 bar is sound on CV (net 0.0105, ratio 1.90) and unsound on the cryptic 114 (ratio 0.76). So
selection stays on CV. Selecting on the cryptic 114 and reporting the same number would be selection on
the reporting set, and this phase does not do it.

- **Stage 1, selection, on CV 760 across P and Q.** Sweep the grid in 4. A cell passes only if:
  - **R1** Delta s3 > 0 on **both** P and Q (sign replication), and
  - **R2** mean Delta s3 over P and Q >= **+0.02** (the adopt bar), and
  - **R3** mean Delta s3 > **0.0105**, the adopted config's own measured run-to-run net on CV
    (Phase 397c V1). A candidate must beat the noise of the thing it replaces, not merely the bar.
  - and the **Phase 327 guard**: mean top-3 pocket size <= 25 and pooled top-3 site precision
    >= 0.8 x p20, evaluated on CV as Phase 327 evaluates it.
- **Stage 2, confirmation, on the cryptic 114 across B, C and D.** For every stage-1 survivor, report
  Delta s3 and Delta s1 on each of B, C, D, and whether the sign replicates on all three. A survivor
  that does not replicate in sign on the cryptic set is reported as **selected but unconfirmed**, not as
  an improvement.
- **Stage 3, NSE, on the shortlist only.** Phase 395's Normalised Search Effort and its lift, on both
  populations, for the adopted config and every stage-1 survivor. NSE is 200 permutations per chain, so
  it is not run over the whole grid.

## 3. The quantity this phase reports that no earlier sweep could

For the same grid, **how many cells clear +0.02 on one CV run alone, and how many of those also
replicate?** Call these N1 and N2. The ratio N1/N2 is a direct measurement of how much selection noise
the single-run protocol of Phases 379-382 admitted. It is reported whatever it is, including if it
shows the old protocol was fine.

## 4. The grid

Phase 380's axes, unchanged, so the cells are comparable to its table:

- `method` in (`link`, `grow`)
- `d` in (4, 6, 8, 10, 12, 14, 16)
- `K` in (20, 30, 40, 60)
- `min_size` in (2, 3, 4)

168 cells, each scored at depth 3, against the adopted cell `("grow", 30, 12.0, 3)`. Ranking stays at
summed residue probability for stages 1-2; Phase 381's 16 ranking rules are swept **only** over the
stage-1 survivors plus the adopted cell, to keep the multiplicity countable.

**Multiplicity is real and is not corrected away.** 168 cells x 2 runs is a large search. R1 and R3
exist to make a pass hard rather than to make a p-value small; no cell is called significant, and the
word is not used about any stage-1 result. The honest description of a survivor is "passed a
replication-gated screen", not "is better".

## 5. Gates

- **G1** The reconstructed `p` for run A must reproduce the published records pickle's own `p` exactly
  (max |dp| == 0), as Phase 397 GATE S did. The scaffold-plus-dump shortcut is only usable if exact.
- **G2** The adopted cell, scored through this phase's code on run A, must reproduce the published
  cryptic figures: success@3 **0.6929824561403509** and success@1 **0.5** at 1e-9.
- **G3** The adopted cell on run P must reproduce CV success@3 **0.6947368421052632** and success@1
  **0.5223684210526316** at 1e-9.
- **G4** Runs must carry the seeds they claim: A, B, P keyed 0-7; C, D, Q keyed 8-15.
- **G5** The three Phase 397c figures must be reproduced from this phase's own code as a cross-check
  that the CV scoring path is the same one: reseeded CV success@3 **0.6842105263157895** and the net
  **-0.010526315789473684**.

If G1-G3 fail, nothing is reported: the comparison would be between code paths, not configurations.

## 6. What I expect, recorded before the sweep runs

- **I expect zero or one cell to pass stage 1.** Grounding: Phase 380 swept these same 168 cells on one
  run and its best CV cell beat the adopted cell by +0.017, below the bar; R3 raises the hurdle above
  the reseed net, and R1 requires it twice. If several cells pass, the adopted geometry was a worse
  choice than Phase 380 concluded and I will say so.
- **I expect N1/N2 >= 5** -- that single-run selection admits at least five times as many cells as
  replication does. If N1/N2 is near 1, single-run sweeping was not meaningfully noisier than
  replication-gated sweeping, my framing in 0 was too harsh, and this file's premise was wrong.
- **I expect NSE to be less run-variable than top-3** on the adopted cell, from Phase 397c V4. Measured
  as the spread of the population mean across B, C, D relative to its value. If it is not lower, the
  V4 implication does not extend to NSE and I will record that.
- **I expect the cryptic 114 to disagree with CV on at least one stage-1 survivor**, because Phase 397c
  put the bar inside the noise on that population.

## 7. Limits, stated now

- **Two CV runs.** R1 on two runs is a weak sign test: a cell has a 1-in-4 chance of passing it by
  coin-flip alone, before R2 and R3. R2 and R3 carry most of the weight; R1 is a filter, not evidence.
- **Three finetunes, two pretrainings, one training set, one split** (1). This measures seed
  replication only. A configuration that is right for *this* training set and wrong for another is not
  detected here.
- **This phase changes no model.** It can only find a better readout of probabilities that already
  exist. Phase 379's finding stands: at the adopted geometry the pocket pool is exhausted by the top 3
  on the cryptic set, so the ceiling on any pure re-ranking is the pool's own reach.
- **Nothing here is adopted by this phase.** A stage-1 survivor confirmed in stage 2 is a candidate for
  adoption with a stated cost; adoption would change the deployed configuration and belongs to a
  separate decision, not to the phase that found it.
- The external-pretraining limit stands: ESM2-3B, ProtT5 and SaProt saw homologs of every chain here.
