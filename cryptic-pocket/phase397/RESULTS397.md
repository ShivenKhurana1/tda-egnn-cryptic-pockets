# Phase 397 — like-for-like run variance: the churn is stable, the net is not

All gates passed. Three runs, same 114 cryptic + 166 test-other chains, same labels, same pockets,
same code path as Phase 396 (`GATE 4` reproduces 0.6491228070 / 0.5350877193 exactly).

| run | pretrain | finetune | role |
|---|---|---|---|
| ref | 394a seeds 0–7 | seeds 0–7 | the reference, Phase 396's 0.6491 |
| arm A | **394a seeds 0–7 (identical files)** | seeds 8–15 | finetune-only variance |
| arm B | 397b seeds 8–15 (fresh) | seeds 8–15 | full two-stage variance |

## The result, and why the pre-registered statistic was the wrong one

| | net difference vs ref | **chains that flipped** |
|---|---|---|
| arm A, cryptic 114 success@3 | **+0.0263** [−0.0175, +0.0702] | +5 / −2 = **7 of 114 (6.1%)** |
| arm B, cryptic 114 success@3 | **+0.0088** [−0.0351, +0.0526] | +4 / −3 = **7 of 114 (6.1%)** |
| arm A, cryptic 114 success@1 | +0.0000 | +3 / −3 = 6 of 114 (5.3%) |
| arm B, cryptic 114 success@1 | −0.0263 | +3 / −6 = 9 of 114 (7.9%) |
| arm A, test-other success@3 | −0.0301 [−0.0663, +0.0000] | +2 / −7 = 9 of 166 (5.4%) |
| arm B, test-other success@3 | −0.0361 [−0.0723, −0.0060] * | +1 / −7 = 8 of 166 (4.8%) |
| arm A, test-other success@1 | −0.0301 [−0.0843, +0.0181] | +7 / −12 = **19 of 166 (11.4%)** |
| arm B, test-other success@1 | −0.0663 [−0.1205, −0.0181] * | +4 / −15 = **19 of 166 (11.4%)** |

**One chain is 0.0088 on the cryptic 114 and 0.0060 on test-other.** Every net figure above is a small
integer count of chains, and the two arms' nets differ only in how their flips cancel: both flip exactly
7 chains on cryptic success@3, and both flip exactly 19 on test-other success@1.

So **the churn is the stable quantity and the net is a lossy summary of it.** The pre-registered rule
reads the net, and on two arms with identical instability it returns opposite verdicts. That is a defect
in the rule I wrote, not a finding about the arms.

**In this design a starred interval means run variance is real, not that something is wrong.** The
bootstrap is on the paired difference between two runs of one protocol; excluding zero says the two
runs genuinely differ on those chains. Arm B's two test-other contrasts do exclude zero.

## The verdicts as pre-registered, and as they should be read

- **V1 — arm A: 0.0263 ≥ 0.02**, so by the pre-registered rule the adopt bar sits at or inside
  finetune-run noise. It turns on 3 net chains.
- **V2 — arm B: 0.0088 < 0.02**, so by the same rule the bar survives. It turns on 1 net chain.
- **V3 — arm B is *smaller* than arm A** (0.0088 vs 0.0263), where I predicted larger. The churn-based
  reading is that there is **no detectable difference in instability** between them (7 flips each), and
  the net gap is cancellation. V3 was also **confounded by design**: the two arms share finetune seeds
  8–15, so they are not independent draws and their difference is the pretrain stage only.
- **V4 — the two readings disagree and two runs cannot adjudicate.** Phase 396's published-vs-retrain
  contrast was −0.0439 (5 net chains). Against the largest net spread here (0.0263, 3 chains) it is
  outside; against churn of 7 chains it is comfortably inside. Reported both ways; **not settled.**

The robust statement that does not depend on which statistic is chosen: **reseeding one protocol moves
5–11% of chains on every population measured**, so a claimed gain smaller than that churn cannot be
distinguished from a reseed on these instruments.

## The limit that bounds this phase's reach

**The adopt bar is +0.02 on the CV 760** (`NULLS.md` §1), and the CV is the selection instrument. This
phase measured variance on the **cryptic 114 and test-other 166 only**, because 394b and both arms ran
no CV — the `cv` group in the records pickle comes from the published `phase322b_cv_preds.pt` and is
stale for these models. At n=760 one chain is 0.0013, six times finer, and the bootstrap is narrower.

So **V1 does not establish that the bar sits inside noise on CV.** What transfers is the churn rate, a
property of the model rather than of n: at 5–11%, roughly 40–85 CV chains would be unstable, and a net
of 0.02 is 15 chains. That makes the concern substantive, but it is an argument, not a measurement.
**Measuring run variance on the CV 760 is the follow-up this phase does not close.**

## One same-population comparison that needs no transfer argument

Phase 382's learned pocket scorer gained **+0.0175 [−0.0351, +0.0702]** and **+0.0263 [−0.0175, +0.0702]**
at rank 1 on strict114. Reseeding alone moves rank 1 on strict114 by **0.0000** (arm A) and **−0.0263**
(arm B) — the same population, the same metric, the same depth, and the same magnitude. The matching
bootstrap bounds are the quantisation lattice of a net-3-chain difference at n=114, not a coincidence
worth reading into.

Phase 382 was already not adopted, so nothing is overturned. It explains *why* that gain was not
adoptable: it is the size of a reseed on that instrument.

## Scoring method

No records rebuild. `records327.py` bakes an 8-seed mean into `p` and copies the structural fields from
`chain_parse`, which does not depend on the model, so the structural scaffold was taken from the
published pickle once and `p` was reconstructed per run from each dump.

**GATE S** proves the shortcut exact: the scaffold plus the 394b dump reproduces `p394_records.pkl` — a
genuine `records327.py` rebuild of that same dump, already on disk — at **max |dp| 0 across 280 chains**.
**GATE R** likewise reproduces the scaffold's own stored `p` from the published dump at max |dp| 0. This
is also stronger than rebuilding: one shared scaffold means nothing but the model differs between arms.

**GATE 2** reads the seed indices out of the saved dumps: ref and published are keyed 0–7, both arms
8–15. The reseed is verified in the artifact, not just in the console.

## My pre-registered expectations: one of three held

- **Arm A in 0.02–0.06** — held, 0.0263.
- **Arm B larger than arm A** — **failed**; it is smaller, though churn-identical.
- **Test-other stable** — **failed, and in the wrong direction.** I expected stability because n is
  larger and the base rate higher. Test-other is the *least* stable population measured: 11.4% churn at
  rank 1 in both arms, and the only two contrasts that exclude zero are both on it. Both arms also move
  test-other **down** on all four metrics, their shared factor being the finetune seed draw 8–15.

## Limits

- Two runs give **one paired difference per arm** — a point estimate of spread, not an interval on it.
- Arms A and B are **not independent**: they share finetune seeds 8–15.
- Variance is measured **within one protocol**, with the 92/8 split held at `RandomState(42)`.
- Nothing here re-tests any refuted arm; it measures the bar they were judged against.
- The external-pretraining limit stands: ESM2-3B, ProtT5 and SaProt saw homologs of all 114.
