# Phase 417 results — the geometric union survives at equal output budget, and the paired test says not to act on it

Pre-registration: `phase417/prereg417.md` (`29150fb`, budget constants corrected `85b542a`).
Script: `phase417/union417.py` (`2662317`, hoisted `bcc773e`, GATE B fix `4239f94`).
Post-hoc paired test: `phase417/paired417.py` (`1516497`).
Artifacts: `out/phase417_union.json`, `out/phase417_paired.json`.

## Gates

```
GATE A PASSED -- the shipped reference against the four published success@3 figures,
                 Phase 409's four pool-reach figures, and the §2 budget constants
GATE B PASSED -- 192 untruncated cells against Phase 416 (0 mismatches)
GATE D PASSED -- 20 stack-arm cells against Phase 411's after|K30 truncations
GATE F PASSED -- shown3 non-increasing in m for every arm, cell and population
GATE C PASSED -- truncation is a per-pocket subset with order preserved
GATE E PASSED -- every random draw matches the geometric pocket count per chain
```

GATE B failed in version 1 and caught a real defect: Phase 416 deduped its **union** arm and
did **not** dedup its geometry-alone arm, while version 1's hoisted `prep()` deduped both.
Every one of the 40 stored failures was on the geometry-alone arm (n_pockets 34.48 against
Phase 416's 36.72) and **every union cell reproduced bit-identically**, so the arm under test
was never affected. Fixed by matching Phase 416 per arm. The v1 log is kept at
`/private/tmp/claude-502/s/015024508289/scratchpad/union417_v1_gateB.log`.

The §7 correction also held: two of the four budget constants in §2 were first typed from a
two-decimal printout and were wrong; GATE A now asserts the computed budgets against the
corrected literals and passed.

## The CV table

Shipped 0.6947368421052632, budget shown3 ≤ 26.6986842105263, bar +0.02. Best cell per row.

| m_t | stack | union | rand union | union − rand | gain | prec3 | shown3 | guard / budget |
|---|---|---|---|---|---|---|---|---|
| none | 0.6947 | 0.7237 | 0.6566 | +0.0671 | +0.0289 | 0.2748 | 45.67 | FAIL / FAIL |
| 15 | 0.6961 | 0.7237 | 0.6582 | +0.0655 | +0.0289 | 0.2784 | 43.88 | FAIL / FAIL |
| 12 | 0.6868 | 0.7171 | 0.6718 | +0.0453 | +0.0224 | 0.3166 | 35.69 | ok / FAIL |
| 10 | 0.6816 | 0.7197 | 0.6695 | +0.0503 | +0.0250 | 0.3245 | 29.58 | ok / FAIL |
| **9** | 0.6842 | **0.7184** | 0.6792 | **+0.0392** | **+0.0237** | 0.3301 | **26.51** | **ok / ok** |
| **8** | 0.6855 | **0.7184** | 0.6784 | **+0.0400** | **+0.0237** | 0.3644 | **23.96** | **ok / ok** |

## Verdicts against §4

**Y1 REFUTED.** I predicted the gain would fall below +0.02 at budget, range −0.010 to +0.015.
It is **+0.0237** at `b55_l3_m12_s4`, m=8, with shown3 **23.96** — a tenth *below* the shipped
26.70 — and both guard limbs passing. 36 of 144 cells meet budget. My reasoning was that
truncation costs coverage and the union's whole claim is coverage; it was wrong because the
union's extra candidates are *geometric* pockets of fixed size, and truncating them to 8
residues removes mostly periphery while the stack's own pockets lose the same periphery. The
union pays less for truncation than the stack does.

**Y2 HELD.** 36 cells pass both guard and budget. Neither limb is the blocker, as predicted,
because truncation strictly raises precision (0.2748 → 0.3644) and strictly lowers size.

**Y3 HELD, at the top of the predicted range.** Best cell gap over the matched-random union is
**+0.0400**, inside the predicted +0.000 to +0.040, against Phase 416's +0.2516 for geometry
alone versus random alone. The gap is positive at every truncation level: +0.0671 (none),
+0.0655 (15), +0.0547 (12), +0.0516 (10), +0.0408 (9), +0.0421 (8). **This is the durable
positive result of the phase** — geometry's contribution to a union is real and survives the
count-matched control that destroyed Phase 414's claim, but it is a quarter the size of
geometry's standalone margin, because the stack's own three pockets dominate the top of the
ranked list either way.

**Y4 HELD.** The best in-budget cell's clean-37 gain is **−0.0270**. Truncation removes
residues and cannot add coverage, as predicted.

## The §5 rule says adopt — three cells of 144

| cell | m_t | CV s3 | gain | rand margin | shown3 | budget on all four populations |
|---|---|---|---|---|---|---|
| `b55_l3_m12_s4` | 8 | 0.7184 | +0.0237 | +0.0400 | 23.96 | **all four ok** |
| `b55_l4_m10_s4` | 9 | 0.7184 | +0.0237 | +0.0392 | 26.51 | **breaches** strict114 26.70 > 26.65, clean37 26.73 > 25.76 |
| `b55_l4_m10_s4` | 8 | 0.7158 | +0.0211 | +0.0387 | 23.75 | **all four ok** |

This is the first time in Phases 379–417 that any cell has satisfied every pre-registered
condition. One of the three is adoptable only on CV: it exceeds the output budget on both
cryptic instruments.

## What the three cells do everywhere else

`b55_l3_m12_s4` at m=8, the best of them:

| population | union | vs shipped | vs truncated stack at m=8 | prec3 | shown3 |
|---|---|---|---|---|---|
| CV 760 | 0.7184 | **+0.0237** | +0.0329 | 0.3644 | 23.96 |
| strict 114 | 0.6491 | **−0.0439** | −0.0175 | 0.3580 | 23.96 |
| clean 37 | 0.5946 | **−0.0270** | 0.0000 | 0.2872 | 24.00 |
| test-other 166 | 0.7651 | **−0.0120** | −0.0120 | 0.4101 | 23.98 |

It gains on the selection instrument and loses on all three others, the cryptic instruments
included. The same pattern holds for the other two cells.

## The post-hoc paired test, and why it changes the recommendation

`prereg417.md` sets an **unpaired** bar: a success@3 difference of +0.02. Both configurations
are scored on the **same chains**, so the discordant pairs carry the evidence. `paired417.py`
(declared post-hoc in its own docstring and committed separately) runs an exact two-sided
McNemar test on each of the three selected cells.

`b55_l3_m12_s4` at m=8:

| population | union | shipped | discordant (+/−) | **p vs shipped** | vs truncated stack | p |
|---|---|---|---|---|---|---|
| CV 760 | 0.7184 | 0.6947 | +52 / −34 | **0.0662** | +51 / −26 | **0.0059** |
| strict 114 | 0.6491 | 0.6930 | +3 / −8 | 0.2266 | +4 / −6 | 0.7539 |
| test-other 166 | 0.7651 | 0.7771 | +5 / −7 | 0.7744 | +5 / −7 | 0.7744 |
| clean 37 | 0.5946 | 0.6216 | +1 / −2 | 1.0000 | +1 / −1 | 1.0000 |

Three things follow, and they do not all point the same way.

1. **The CV gain over the shipped configuration is not significant.** p = 0.0662, 0.0567 and
   0.0970 for the three cells. The +0.0237 is 18 net chains out of 760 with 86 discordant.
2. **The gain over the truncated stack at the same m is significant** (p = 0.0059, 0.0025,
   0.0076). But the truncated stack at m=8 scores **0.6855, below** the shipped 0.6947, so
   part of what the union wins against that comparator is recovering what truncation costs.
3. **The cryptic losses are not resolvable either.** strict 114 has 11 discordant pairs
   (p = 0.2266); the clean 37 has **3** (p = 1.0000). The point estimates move down; the
   evidence does not establish harm any more than it establishes gain.

So the pre-registered rule and the paired evidence disagree, and the disagreement is the
finding. The rule's bar was fixed before the run and three cells cleared it fairly; a bar set
on an unpaired difference is simply weaker than the paired test it should have been. I am not
treating 0.0662 as a licence to change the shipped configuration, and **nothing has been
changed**: the adopted configuration remains `("grow", K=30, d=12.0, min_size=3)`, untruncated.

## Honest notes

- **A mixing in how I reported Phase 416.** I gave the union's cross-population figures as
  "+0.0301 on test-other, 0.0000 on the clean 37, −0.0175 on strict 114" alongside the two CV
  gains "+0.0250 and +0.0276". Those three cross-population numbers are all from
  `b55_l3_m10_s4` (the +0.0250 cell); `b65_l3_m10_s4` (the +0.0276 cell) gives +0.0241,
  −0.0270 and −0.0088. The figures were right; attaching them to both cells was not.
- **A post-hoc observation, not a result.** While diagnosing GATE B I found that applying
  dedup to the geometry-alone arm raises its CV success@3 from 0.6961 to **0.7000**, above the
  shipped 0.6947. It is not adoptable — its precision limb fails and Phase 416 showed geometry
  alone loses on all three non-CV instruments — and it was found while fixing a gate, so it is
  recorded here and nowhere else.
- Only the stack ranks, and only the `after` truncation mode is tested (truncate, do not
  re-rank), as in Phases 411 and 415. `before` remains untested.
- One seed. Nothing is retrained, so Phase 397's reseed variance does not apply to the stack
  arm; it does bound how much a single-cell CV difference of ~0.02 should be trusted, which is
  what the paired test was added to settle.

> **[Corrected by Phase 423]** This phase describes its generator as "fpocket-style alpha spheres".
> Phase 423 ran real fpocket 4.2.4 on all 1040 chains and measured the mean rank-1 Jaccard between it
> and `cavity416.py` at **0.1934 on CV** (median 0.0417; 48.7% of chains share no rank-1 residue),
> 0.2801 on strict 114 and 0.3349 on the clean 37. `cavity416.py` is therefore **not** a faithful
> reimplementation of fpocket. What this phase measured stands — a Delaunay alpha-sphere cavity family
> with a LIGSITE buriedness filter — but nothing here may be read as "fpocket was tried and failed".
> Separately, that family ranked by raw sphere count scores 0.5092 on CV against real fpocket's 0.3566.
