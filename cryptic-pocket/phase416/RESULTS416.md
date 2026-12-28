# Phase 416 results — a purely geometric generator ties the stack on CV and beats noise by 0.25

Pre-registered in `prereg416.md` (`447a26b`); generator and sweep committed at `f84c443`, cache fix
`ea80e18`, the omitted X5 at `d9782d0` — all before the figures existed. Artifacts:
`out/phase416_cavity.json`, `out/phase416_overlap.json`.

Nothing was trained and no model ran. Cavities come from atomic coordinates alone
(`cavity416.py`: fpocket-style alpha spheres from a Delaunay tetrahedralization of the heavy atoms,
circumradius filtered to [3.4, 6.2] Å, a LIGSITE-style buriedness filter, single-linkage clustering,
and the `m` residues nearest each cavity centre). The stack's probabilities are used **only to rank**.

## Gates

```
GATE B PASSED -- 200 chains sampled, no atom inside a kept alpha sphere
GATE D PASSED -- cavities bit-identical under reversed probabilities, 40 chains
GATE A PASSED -- the shipped configuration against the four published figures and Phase 409
GATE C PASSED -- every geometric pocket has exactly m residues
GATE E PASSED -- the random control matches the geometric pocket count
GATE F PASSED -- oracle@1 equals pool reach for every cavity set
GATES ALL PASSED
```

GATE D is the load-bearing one for the premise: recomputing every cavity with each probability
vector reversed gives bit-identical pocket sets, so no probability entered the generator. Mean 1,845
alpha spheres per chain across all 1,040 chains.

## The result — CV 760, success@3, stack reference 0.6947

| cell | geom | matched random | **geom − rand** | union | prec3 | shown3 | guard |
|---|---|---|---|---|---|---|---|
| **b55_l3_m10_s4** | **0.6961** | 0.4445 | **+0.2516** | 0.7197 | 0.2887 | 30.0 | size ok, prec FAIL |
| b65_l3_m10_s4 | 0.6934 | 0.3716 | +0.3218 | 0.7224 | 0.2875 | 29.9 | size ok, prec FAIL |
| b55_l3_m15_s4 | 0.6921 | 0.4482 | +0.2439 | 0.7237 | 0.2597 | 45.0 | size ok, prec FAIL |
| b55_l3_m12_s4 | 0.6868 | 0.4487 | +0.2382 | 0.7158 | 0.2770 | 36.0 | size ok, prec FAIL |
| b65_l4_m12_s8 | 0.6184 | 0.2866 | +0.3318 | 0.7092 | 0.2328 | 35.6 | size ok, prec FAIL |

**All 24 cells beat matched noise by more than +0.05 and all 24 lie outside the five-draw random
spread.**

## Verdicts

**X1 REFUTED on CV, and the refutation does not generalise.** I predicted geometry alone would lose
0.03 to 0.12, and the 60-chain probe supported it. On CV `b55_l3_m10_s4` scores **0.6961 against the
stack's 0.6947** — a dead heat, +0.0013. But that tie is CV-only:

| | CV 760 | test-other 166 | strict 114 | clean 37 |
|---|---|---|---|---|
| stack | 0.6947 | 0.7771 | 0.6930 | 0.6216 |
| **geom** (b55_l3_m10_s4) | **0.6961** | 0.7711 | 0.6579 | 0.5676 |
| geom − stack | **+0.0013** | −0.0060 | **−0.0351** | **−0.0541** |

So on the selection instrument a purely geometric enumerator plus the model as ranker equals the
shipped four-encoder pipeline, and on both cryptic instruments it is worse. X1's *direction* was
right where it matters and wrong where it was tested.

**X2 HELD — nothing is adoptable, and the blocker is now the output budget alone.** The union gains
**+0.0250** and **+0.0276** on CV — clearing the +0.02 bar — and two of those cells **pass both guard
limbs**. They fail only the equal-output criterion: **35.1 and 35.3 residues shown against the
adopted cell's 26.7**. And the gain does not survive the move to the cryptic instruments: union minus
stack is **+0.0301 on test-other, 0.0000 on the clean 37 and −0.0175 on strict 114**.

**X3 HELD, and by a margin no previous phase has produced.** Geometry beats a count-matched,
size-matched random pocket set by **+0.2516** at the best cell (0.6961 against 0.4445), by +0.2355 to
+0.3484 across all 24 cells, every one outside the five-draw spread. **This is exactly the test
Phase 415's pooled-probability union failed** — there a random generator matched the real one. The
geometric family carries rankable signal; the pooled-probability family did not.

**X4 HELD.** Size is `m` by construction so the size limb passes in all 24 cells; precision at depth
3 fails in all 24, best 0.2887 against the 0.3037 threshold.

**X5 HELD, but weakly, and the weakness is informative.** On the clean 37 the stack's K=30 pool
misses 14 chains; geometry's pool reaches **12** of them — but the **matched random control reaches
9, 10, 11, 10, 10**. Twelve against ten is one or two chains. Reach complementarity is again mostly
candidate count, exactly as Phase 415 found, while success@3 complementarity is enormous. Geometry's
pool reach is 0.9250 on CV at 36.7 pockets per chain, and that number should not be read as headroom.

## Division of labour, which the sweep makes explicit

Ranking the geometric cavities by **sphere count** — pure geometry, no model at all — gives **0.5092**
on CV against 0.6961 when the stack ranks them. The geometric detector enumerates well and
discriminates badly; the model discriminates well and enumerates no better than geometry. That split
is the phase's cleanest structural finding.

## A defect of mine

**X5 was pre-registered in §4 and `sweep416.py` never implemented it** — the same omission as
Phase 410's GATE 5. I found it while the sweep was running and wrote `overlap416.py` (`d9782d0`)
rather than patching the sweep, so the verdict is computed by code committed separately and the gap
is on the record rather than hidden.

## What is not tested, and it is the obvious next move

**Truncation.** §1 deliberately omitted it because geometric pockets are already size-`m`, and that
was a mistake: the union's only remaining blocker is that it shows 35.3 residues against 26.7.
Phase 411 built exactly the machinery to fix that — truncate each pocket to its most probable
residues after ranking. Whether a truncated union holds +0.025 on CV at or under budget is open, and
the clean-37 column above (0.0000) says not to expect it to matter where it counts.

Also untested: the alpha-sphere radius window (fpocket's defaults, fixed by §6), lining-atom contact
instead of `m` nearest centroids, and a **learned cavity scorer** on geometric features — which §5
names as the next step if X3 holds, and X3 holds.

## Limits

- The probe that fixed the parameter ranges ran on 60 chains and is declared in `prereg416.md` §7,
  including that the shipped configuration beat the probe's best cell there, 0.8500 to 0.800.
- Five random draws; a bound on the matched-count artifact, not a characterisation of it.
- n = 37 on the clean instrument; one chain is 0.027.
- Heavy atoms of the **deposited apo conformation** only. A cryptic site is closed in that
  conformation, which is the premise of Phase 383 and a reason a geometric detector should be
  expected to struggle precisely on the cryptic instruments — as the table above shows it does.

> **[Corrected by Phase 423]** This phase describes its generator as "fpocket-style alpha spheres".
> Phase 423 ran real fpocket 4.2.4 on all 1040 chains and measured the mean rank-1 Jaccard between it
> and `cavity416.py` at **0.1934 on CV** (median 0.0417; 48.7% of chains share no rank-1 residue),
> 0.2801 on strict 114 and 0.3349 on the clean 37. `cavity416.py` is therefore **not** a faithful
> reimplementation of fpocket. What this phase measured stands — a Delaunay alpha-sphere cavity family
> with a LIGSITE buriedness filter — but nothing here may be read as "fpocket was tried and failed".
> Separately, that family ranked by raw sphere count scores 0.5092 on CV against real fpocket's 0.3566.
