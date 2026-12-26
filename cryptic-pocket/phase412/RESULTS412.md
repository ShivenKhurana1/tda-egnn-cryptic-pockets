# Phase 412a results — unfreezing the encoder

Pre-registered in `prereg412.md` (`0022100`, amended `6571bca` and `5635b3d`). Kernel
`blackpearls1/phase412a-encoder-finetune`, `kernelId 154956571`, v3, complete in 315.7 min.
Scored locally by `score412.py` (`0d39cfa`) against `p327_records.pkl` and the Phase 327 pocket
code imported verbatim. Artifact: `out/phase412a_scored.json`; kernel log `out/log_412a_v3.txt`.

## Gates

All passed.

```
GATE 2 (finetune side) PASSED -- all 27 present and removed from a 700-chain split
GATE 1 (finetune side) PASSED -- train is exactly 673
GATE 3 PASSED -- cv 733 (760 minus the 27 Phase 386 drops), cbtest 182, csb 99
GATE 1 PASSED -- fold sizes [172, 186, 187, 188] from the pinned folds.json
GATE 2 PASSED -- arm F's encoder is bit-identical after training and arm T moved exactly the
                 top 6 blocks plus the final layer norm
GATE 4 PASSED -- per-epoch chain order and head initialisation are identical between arms at
                 every seed and fold
GATE 5 (new in v3) PASSED -- residual allocation flat at every fold
```

GATE 5's numbers are the evidence that the two earlier failures were memory management and not the
experiment: peak allocation is now **flat** at 2.59 GiB (arm F) and 4.32 GiB (arm T) across all
four folds of both seeds, against v2's 2.59 / 5.07 / 7.56 and 6.80 / 9.74 / 12.68. Arm F seed 0's
in-kernel CV residue ROC-AUC 0.8541 / PR-AUC 0.3257 reproduced for the third consecutive version.

Arm T leaves a constant 0.469 GiB allocated after each fold's free, against arm F's 0.017 GiB and a
0.008 GiB baseline. It does not accumulate, so it is not a leak and it did not threaten the run, but
it is unexplained and it sat 0.031 GiB inside GATE 5's 0.5 GiB tolerance. Its size matches the 118M
tuned parameters in fp32 (0.44 GiB). Recorded, not diagnosed.

Trainable encoder parameters, arm T: 118,067,200.

## The endpoint

Pool reach at K = 30 — the fraction of chains with at least one candidate pocket within 8 A of the
site centroid, at any depth. Geometry `("grow", 30, 12.0)`, min_size 3, the Phase 327 adopted cell.

| | arm F s0 | arm F s1 | arm T s0 | arm T s1 | T − F (mean) |
|---|---|---|---|---|---|
| **CV 733 reach** | 0.6180 | 0.6139 | **0.6412** | **0.6398** | **+0.0246** |
| CV 733 success@3 | 0.5948 | 0.5921 | 0.6057 | 0.6166 | +0.0177 |
| strict 114 reach | 0.6491 | 0.6579 | 0.6228 | 0.6404 | **−0.0219** |
| strict 114 success@3 | 0.6228 | 0.6491 | 0.5789 | 0.5965 | −0.0482 |
| clean 37 reach | 0.5405 | 0.5676 | 0.5676 | 0.5676 | +0.0135 |
| clean 37 success@3 | 0.5135 | 0.5676 | 0.5405 | 0.5135 | −0.0135 |
| CV residue ROC-AUC | 0.8564 | 0.8569 | 0.8387 | 0.8397 | −0.0175 |
| CV residue PR-AUC | 0.2826 | 0.2829 | 0.2879 | 0.2967 | +0.0095 |

The residue figures here are computed against the records' main label and so differ from the
kernel's own (which scores the official union-of-pockets relabel, 12,918 positives on these 733
chains). Both arms are scored against the same label, which is what makes T − F a valid contrast;
neither figure is comparable to anything published, as section 2 of the pre-registration requires.

## Verdicts

**V1 — REFUTED.** Predicted residue PR-AUC T − F of +0.02 to +0.08 on CV. Observed **+0.0053 and
+0.0138, mean +0.0095** — below the predicted range, about half its lower bound. Residue **ROC-AUC
fell**, −0.0177 and −0.0172. Unfreezing did not make the per-residue prediction better in the way
predicted; it reordered which residues score highly.

**V2 — HELD.** Predicted pool reach at K = 30 on CV of +0.01 to +0.05. Observed **+0.0232 and
+0.0259, mean +0.0246**, inside the range, on both seeds.

**V3 — REFUTED.** Predicted that the residue-level gain would exceed the reach gain. The reach gain
is **2.6 times** the PR-AUC gain (+0.0246 against +0.0095), and the residue ROC-AUC moved the other
way entirely. The prediction had the two endpoints the wrong way round.

**V4 — HELD, and more sharply than predicted.** Predicted the tuned arm's advantage would be
visibly smaller on the cryptic populations than on CV. On strict 114 reach it does not merely
shrink, it **reverses**: −0.0263 and −0.0175, T losing 10 and 11 chains against gaining 7 and 9.
Success@3 on strict 114 falls by 0.0482. The clean 37 gain of +0.0135 is one chain at n = 37.

## The decision rule, and how strong the evidence under it is

Section 5: *"If reach at K = 30 on CV rises by at least +0.02 in arm T over arm F, stage 412b
runs."* Observed +0.0246 mean, and +0.0232 and +0.0259 on the two seeds individually. **The rule
fires.**

The paired evidence behind it is weak and must be read alongside it. Chain by chain on CV at
K = 30, arm T gains 69 and loses 52 (seed 0) and gains 71 and loses 52 (seed 1): binomial
p = 0.1455 and 0.1042. **The gain is not significant at conventional levels on either seed.** What
is solid is its stability: within-arm reseed spread on CV reach is 0.0041 (F) and 0.0014 (T), so
the +0.0246 contrast is roughly six times the seed noise, and both seeds replicate the direction and
the magnitude to within 0.003. Section 6 asked for "could not resolve it" when the move is smaller
than the reseed noise; it is not, so the sign is reported — but 120-odd chains change state to buy a
net 18, and that churn is the honest headline.

On strict 114 and clean 37 the paired counts are 7/10, 9/11, 2/1 and 2/2 — no signal in either
direction at those sizes.

## The result not pre-registered, and the largest one

Reach rises far more at larger budgets than at K = 30, and success@3 does not follow.

| reach | K=30 | K=40 | K=120 |
|---|---|---|---|
| CV, arm F | 0.6180 / 0.6139 | 0.6548 / 0.6521 | 0.7231 / 0.7176 |
| CV, arm T | 0.6412 / 0.6398 | 0.6726 / 0.6685 | **0.7872 / 0.7763** |
| T − F | +0.0246 | +0.0171 | **+0.0614** |
| clean 37, arm F | 0.5405 / 0.5676 | 0.5946 / 0.5946 | 0.5946 / 0.6216 |
| clean 37, arm T | 0.5676 / 0.5676 | 0.6216 / 0.5946 | **0.8378 / 0.7838** |
| T − F | +0.0135 | +0.0135 | **+0.2027** |

At K = 120 the tuned encoder puts a site residue in the candidate pool for **31 of 37** homology-clean
cryptic chains against 23 for the frozen one, a 20-point coverage gain — and clean-37 success@3 is
**0.4865 for all four arms**, identical to four decimal places. The coverage arrives and the ranking
cannot use any of it: Phase 409's finding, reproduced on a different featurizer.

## What this establishes

Unfreezing six blocks of ESM-2 650M moves coverage at a fixed budget, by about the size of the
pre-registered threshold and no more, while making the per-residue ranking slightly worse by
ROC-AUC. The effect is positive on CV, absent on the clean 37 at K = 30, and negative on the strict
114 — so it is not yet a cryptic-pocket improvement, and the clean-37 figure the project reports
would not move.

Stage 412b is authorised by the pre-registered rule. Its purpose is now narrower than when it was
written: the question is whether a tuned encoder's coverage gain survives inside the four-encoder
stack with geometry and an EGNN head, where this probe's absolute numbers do not apply.

## Limits

- One encoder of four, a linear head, 6 of 33 blocks, 10 epochs, two seeds, 673 training chains.
  Nothing here speaks to the other three PLMs or to the stack.
- Arm T's training loss collapses to 0.0415 and 0.0260 against arm F's 0.9103 — heavy overfitting at
  this recipe. The held-out gain arrives despite it, not because the fit is good.
- csb carries 99 entries against 98 records: `csb013_2XB1` and `csb025_2XB1` are two sites on one
  chain, which the records collapse. The scorer keeps the first and this affects no reported figure.
- Two earlier versions of this kernel died of CUDA OOM, the second after my first diagnosis fixed a
  real but non-dominant term. Both logs are kept (`out/log_412a_v1_oom.txt`, `out/log_412a_v2.txt`)
  and the misdiagnosis is recorded in `prereg412.md`.
