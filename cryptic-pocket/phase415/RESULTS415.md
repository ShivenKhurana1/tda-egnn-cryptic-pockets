# Phase 415 results — the guard was not the blocker, and the union's reach is an artifact

Pre-registered in `prereg415.md` (`ad8878d`); script committed at `8432db5` before any number
existed. Artifact: `out/phase415_union.json`.

Nothing was trained and no model ran. Per cell: build both generators' pockets at
`("grow", K, 12.0, 3)` → concatenate → rank by the **stack's** summed probability (the shipped rule)
→ deduplicate greedily by residue containment → truncate to the `m` most probable residues
(Phase 411's `truncate`, lifted by text) → judge.

## Gates

```
GATE A PASSED -- stack alone against Phase 414's grid, 18 cells
GATE B PASSED -- raw union reach against Phase 414's union diagnostic
GATE C PASSED -- dedup only removes pockets
GATE D PASSED -- truncation is a per-pocket subset, order preserved
GATE E PASSED -- oracle@1 equals pool reach for every generator
GATES ALL PASSED
```

## The reference cell — CV 733, K = 30, dedup 0.8, no truncation

| generator | reach | s1 | **s3** | prec3 | size3 | shown3 | pockets | guard |
|---|---|---|---|---|---|---|---|---|
| **stack** | 0.7149 | 0.5252 | **0.6971** | 0.3337 | 10.0 | 26.7 | 3.04 | size ok, prec ok |
| stack+T_s0 | 0.7626 | 0.5239 | 0.6876 | 0.3342 | 11.8 | 35.2 | 5.86 | size ok, prec ok |
| stack+T_s1 | 0.7653 | 0.5171 | 0.6821 | 0.3321 | 11.9 | 35.5 | 5.86 | size ok, prec ok |
| stack+F_s0 | 0.7585 | 0.5171 | 0.6794 | 0.3294 | 12.2 | 36.3 | 5.78 | size ok, prec ok |
| **stack+rand** | **0.7653** | 0.5252 | 0.6971 | 0.3196 | 9.5 | 28.6 | 7.41 | size ok, prec ok |

## Verdicts against section 4

**V1 REFUTED.** At the pre-registered reference cell the union does not convert part of its reach —
it is **worse**: −0.0095 and −0.0150 against a predicted +0.010 to +0.040. Reach rises 0.0477 and
0.0504 and success@3 falls.

**V2 REFUTED — and this is the first time in five phases.** I predicted the precision limb would
fail, as it did for Phases 337, 408, 409 and 411. **It passes everywhere at K = 30**: 0.3342, 0.3321,
0.3294, 0.3284 and 0.3196 against the threshold 0.3037, the union's precision being if anything
*higher* than the stack's own 0.3337 on one arm. The guard was not the blocker here. **The bar was.**

**V3 HELD.** Mean top-3 pocket size 11.8 and 11.9, inside the predicted 9–14 and far under 25.

**V4 HELD on the letter, and the substance is worse than it anticipated.** The random control gains
exactly **0.0000** at depth 3 in the reference cell, under the +0.005 I allowed. But its *reach* is
**0.7653 on CV — equal to stack+T_s1 and above stack+T_s0** — and on the clean 37 at dedup 0.5 it
reaches **28 of 37 against the tuned encoder's 26** and the stack's 23. **A uniform random residue
ranking adds as much candidate coverage as the tuned encoder, or more.**

**V5 HELD.** No cell clears +0.02 on CV at any output budget.

## Section 2 adoption: CLOSED — 0 of 360 cells

```
    K30|stack+T_s1|dd0.5|m10    s3 0.7012 gain +0.0164  size ok prec ok shown 24.2
    K30|stack+T_s1|dd0.5|m12    s3 0.7053 gain +0.0150  size ok prec ok shown 26.7  OVER
    K30|stack+T_s1|dd0.5|mNone  s3 0.7094 gain +0.0123  size ok prec ok shown 31.4  OVER
```

The top cell is the closest this project has come in many phases: **both guard limbs pass and it
shows 24.2 residues, under the 26.7 budget** — it satisfies every adoption criterion except the
+0.02 bar, missing it by 0.0036.

**It does not survive the second seed.** In the identical cell, `stack+T_s0` gains **+0.0014**
against `stack+T_s1`'s +0.0164 — a spread of 0.0150, three times Phase 413's 0.005 resolvability
floor. Across the four truncations at dedup 0.5:

| generator | m=None | m=15 | m=12 | m=10 | mean |
|---|---|---|---|---|---|
| stack+T_s0 | −0.0014 | −0.0014 | +0.0014 | +0.0014 | **0.0000** |
| stack+T_s1 | +0.0123 | +0.0109 | +0.0150 | +0.0164 | **+0.0137** |
| stack+F_s0 | −0.0068 | −0.0027 | −0.0027 | +0.0014 | −0.0027 |
| stack+F_s1 | −0.0068 | −0.0027 | −0.0055 | −0.0027 | −0.0044 |
| **stack+rand** | +0.0027 | +0.0027 | +0.0014 | +0.0027 | **+0.0024** |

The mean over both tuned seeds is **+0.0068**, against the random control's **+0.0024** and a bar of
+0.0200. One seed of one arm carries the entire apparent effect.

## The clean 37

At K = 30, dedup 0.5, no truncation: stack 23 of 37; stack+T_s0 and stack+T_s1 both **24**;
stack+F_s0 and stack+F_s1 also **24**; stack+rand **23**. One chain, equal for the tuned and frozen
arms, and n = 37 makes one chain 0.027. Reach: stack 23, stack+T 26, **stack+rand 28**.

## What this phase establishes

**The guard is exonerated.** Four phases concluded that expansion fails on the precision limb. At
K = 30 with containment dedup and truncation, a doubled candidate pool passes both limbs inside the
output budget. The obstacle was never the guard; it is that the extra candidates do not carry
information the top three can use.

**Phase 414's union diagnostic does not mean what I said it meant.** I reported CV reach
0.7149 → 0.7735 and the clean 37 23 → 26 as "the first positive coverage number at the shipped
budget" and wrote that "the generators are not nested." The pocket sets do differ — that much is
still true — but the inference that the extra reach reflects complementary *signal* is refuted by the
control this phase added: a signal-free generator reaches as far or farther. **Pool reach at any
depth rises when you scatter more pockets over a protein, whatever built them.** Reach is therefore
not a usable headroom measure for a pooled generator, and Phase 414's union rows should be read as a
property of candidate count. `RESULTS414.md` and the `NULLS.md` entry are corrected in place.

## Limits

- Two seeds per arm, one random seed (415). The random control bounds the candidate-count artifact
  roughly; it is one draw, not a distribution.
- n = 37 on the clean instrument; one chain is 0.027, so every clean-37 difference above is one or
  two chains.
- Merging overlapping pockets into one, rather than dropping the lower-ranked, remains untested; it
  grows pockets and is expected to breach the size limb.
- The records' `r["p"]` comes from a stack trained before the Phase 386 exclusion and the arms from
  after it; each chain's probability from each signal is still out of fold for that chain.
