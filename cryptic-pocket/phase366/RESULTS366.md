# Phase 366 — why the model fails on genuinely cryptic pockets

Date 2026-12-09. Diagnostic, not an improvement attempt. Prompted by the question of whether the
0.658 on the strictly-cryptic subset can be fixed. All work uses on-disk predictions; nothing here
needed the blocked Kaggle artifact.

## The headline contrast

Same checkpoints, same test split. Main-site labels, matching the external benchmark's protocol.

| group | chains | residues | positive | macro AUC (fusion) | pooled AUC |
|--|--:|--:|--:|--:|--:|
| **strictly cryptic** | 16 | 4,895 | 3.33% | **0.6485** | 0.7448 |
| pre-formed | 111 | 36,497 | 5.23% | **0.9389** | 0.9454 |
| unlabelled | 51 | 12,672 | 3.78% | — | — |

The macro figure the benchmark reports (0.658 for the final model) is an average over 16 chains,
several with 3–7 positives in 300–700 residues. **Pooled over the same residues it is 0.745** — the
macro average is dragged down by the smallest-label chains, which is worth stating whenever 0.658
is quoted.

## 1. The gap is a property of the problem, not of one checkpoint

Every architecture on disk shows it, at nearly the same size:

| arm | cryptic macro | pre-formed macro | gap |
|--|--:|--:|--:|
| 284w1 | 0.6358 | 0.9352 | +0.2994 |
| 284w2 | 0.6218 | 0.9356 | +0.3138 |
| 286 | 0.6294 | 0.9382 | +0.3088 |
| 287base | 0.6314 | 0.9150 | +0.2836 |
| 287gattn | **0.6583** | 0.9177 | **+0.2593** |
| cross-arm fusion | 0.6485 | 0.9389 | +0.2904 |

Five independently trained architectures, gap +0.26 to +0.31. This is not a tuning artifact.

**The Phase 365 fusion gain does not transfer.** Fusion is the best model on pre-formed pockets
(0.9389) and *worse than a single arm* on cryptic ones (0.6485 against 287gattn's 0.6583). Whatever
architectural diversity buys for the headline, it does not buy cryptic-site skill.

## 2. Skill is a smooth function of how open the pocket already is

Per-chain AUC against apo pocket volume, over all 127 labelled test chains (fusion):

| apo_vox | n | mean per-chain AUC |
|--|--:|--:|
| 0 (pocket absent) | 11 | **0.582** |
| 1–30 | 5 | 0.795 |
| 60–120 | 19 | 0.870 |
| ≥ 120 (wide open) | 92 | **0.953** |

**Spearman ρ = +0.404, p = 2.5 × 10⁻⁶.** This is the most informative number in the phase. The
model's accuracy tracks how much of the pocket is already there to be seen, monotonically, across
the whole range. On pockets with literally zero apo volume it scores 0.582 against a chance level of
0.500. The 0.914 headline is substantially a pocket detector being scored on pockets that are open.

## 3. Failure is bimodal, and the bad half is confidently wrong

Per-chain AUC on the 16 cryptic chains (fusion, main-site labels):

| high | | low | |
|--|--:|--|--:|
| 6n5j_B | 0.9925 | 7o1i_A | 0.1595 |
| 3nx1_B | 0.9632 | 7f2m_B | 0.2658 |
| 2w8n_A | 0.9608 | 3ly8_A | 0.2761 |
| 2rfj_B | 0.9459 | 5yj2_C | 0.3462 |
| 3jzg_A | 0.9395 | 1bzj_A | 0.3756 |
| 5b0e_B | 0.9366 | 7x0f_A | 0.4006 |
| 5e0v_A | 0.8932 | 3pbf_A | 0.5756 |

Seven chains at or above 0.89, six at or below 0.41. Nothing in between except 6tx0_B (0.641) and
5tvi_V (0.704). An AUC of 0.16 is not weak prediction — it means the true residues are ranked near
the *bottom*, so the model has confidently chosen a different site. **The cryptic problem is not
"the model is a bit worse"; it is "the model is either right or pointing somewhere else".** That
distinction matters, because a confidently-wrong model cannot be fixed by sharpening a weak signal.

## 4. Label coverage explains one chain out of sixteen

The external benchmark scores with main-site labels. CryptoBench's released labels are the union of
every holo pairing. Rescoring the cryptic chains under union labels:

| | cryptic macro | cryptic pooled |
|--|--:|--:|
| main-site labels | 0.6485 | 0.7448 |
| union labels | 0.6876 | **0.7120** |

Macro rises +0.039; **pooled falls** 0.033, because union labelling adds positives the model does not
rank highly. Of 16 chains, 3 improved and 2 worsened. Almost all of the macro gain is one chain:
**7o1i_A goes 0.1595 → 0.8271**, its main-site label marking 3 residues where the union marks 29 —
a genuine label-coverage artifact, and the model was finding a real pocket. The other five failures
barely move. The hypothesis that this subset is mostly mis-scored is **false**.

## 5. The architecture inversion: a lead, not a finding

287gattn (global attention) ranks **1st of five on cryptic and 4th of five on pre-formed**. The
mechanism is plausible — a closed pocket's evidence must come from long-range context rather than
local geometry. One post-hoc paired comparison against 284w1, the arm that wins overall:

| group | n | 287gattn | 284w1 | diff | 95% CI | p | better on |
|--|--:|--:|--:|--:|--|--:|--|
| cryptic | 16 | 0.6583 | 0.6358 | +0.0226 | [−0.0303, +0.0749] | 0.43 | 9/16 chains |
| pre-formed | 111 | 0.9177 | 0.9352 | −0.0175 | [−0.0256, −0.0096] | <0.0001 | 30/111 chains |

**The cryptic gain is not significant and the pre-formed loss is.** The rank inversion is driven as
much by the significant loss as by the unproven gain. This is post-hoc, not pre-registered, and at
n = 16 it cannot be otherwise. It is worth testing properly; it is not evidence yet.

## 6. pRMSD does not measure crypticity

To weight training toward cryptic examples we need crypticity labels for the 885 training chains.
The voxel labels cover only the test split. CryptoBench ships **pRMSD** (apo–holo pocket RMSD) for
every entry including training, so it was tested as a proxy, with the validation gate written before
the numbers were seen:

| | n | median pRMSD | mean | range |
|--|--:|--:|--:|--|
| cryptic | 17 | 2.410 | 2.988 | 2.020–6.200 |
| pre-formed | 111 | 2.620 | 2.884 | 2.010–6.100 |

**pRMSD as a classifier of cryptic vs pre-formed: AUC 0.4730, Mann–Whitney p = 0.72.** Chance, and
if anything pointing the wrong way. The proxy failed its gate and was not used.

This is a finding about the benchmark, not about us. CryptoBench selects its pairs on pRMSD ≥ 2 Å,
and **within that band pRMSD carries no information about whether the pocket is actually closed in
the apo form.** That is the mechanism behind the headline problem: a benchmark whose inclusion
criterion does not select for crypticity ends up ~9% actually cryptic (17 of 180 labelled), so a
model trained on it learns pocket detection.

## 7. What would actually have to happen

**The binding constraint is measurement, not modelling.** With 16 chains the minimum detectable
effect is roughly 0.19 AUC. Every intervention tested in this phase — fusion, architecture choice,
label definition — produced effects between 0.02 and 0.04, which this subset cannot resolve even in
principle. Building a better model before fixing the evaluation would produce an unmeasurable result.

In order:

1. **Compute voxel crypticity for all 1,107 chains** (885 train + 222 test). Needs ~1,770 apo/holo
   structure downloads and a pocket-volume routine on a voxel grid; the apo/holo pairings,
   pocket selections and chain ids are all already in `cryptobench_dataset.json`. Local work, not
   blocked by Kaggle. Delivers two things: the training-set cryptic fraction — the suspected root
   cause, currently unknown — and labels to train against.
2. **Enlarge the cryptic evaluation set from outside CryptoBench.** 17 cryptic chains is a ceiling
   imposed by the split, not by effort. PocketMiner's 24 cryptic apo structures and CryptoSite are
   the obvious sources; we already score 0.953 on PocketMiner's set under its own labels.
3. **Then intervene**, with a pre-registered criterion: a crypticity-weighted objective, and/or
   scaling the global-attention path that §5 flags. Both need a training run, which is Kaggle-blocked.
4. **Report the dose-response curve, not a single number.** §2 is more honest and more useful than
   any scalar, and it is the figure that makes the field's problem legible.

The one thing that can be said now without any of that: on pockets that are genuinely absent in the
apo structure, this model scores **0.582** against chance at 0.500, and so does every other
architecture tried. The headline 0.914 and this 0.582 are measurements of two different tasks.

## Files

`diag366.py` + `p366_diag.json` (group gaps, dose-response, per-chain), `labels366.py` +
`p366_labels.json` (main vs union), `gattn366.py` + `p366_gattn.json` (architecture inversion),
`prmsd366.py` + `p366_prmsd.json` (the failed proxy).

Run with `/Library/Frameworks/Python.framework/Versions/3.9/bin/python3 -I`, per the Phase 364 note.
