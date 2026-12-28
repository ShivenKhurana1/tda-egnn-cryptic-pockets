# Phase 421 results — lining is parsimony, not better residues; and the first arm to pass both guard limbs

Pre-registered in `prereg421.md` (`7c9c72a`), amended mid-run (`7169435`); script committed before any arm was
measured (`069425e`). Artifact: `out/phase421_lining.json`. Nine arms, 6.0 min.

## Gates

```
GATE L  PASSED -- cached spheres equal cavity416.spheres() and all 411,484 contact atoms sit at the
                  circumradius, 60 chains
GATE A2 PASSED -- the adopted configuration against the four published figures
GATE A  PASSED -- C10 against Phase 416's stored geom|stack (24 cells) and C9 against Phase 419's G0
GATE B  PASSED -- every arm but L_trunc9 bit-identical under reversed probabilities, 80 chains
GATE C  PASSED -- C9/C10 exactly m residues, L_pad9 exactly 9, L_trunc9 at most 9
GATES ALL PASSED
```

GATE L is the one that earns its place. My first version checked that lining residues own contact atoms,
which is how they are constructed — a tautology. The version that ran stores **atom** indices and checks the
defining identity: all four Delaunay vertices of a sphere sit at exactly its circumradius from its centre. A
misalignment between the simplex rows and the kept-sphere rows would break that immediately and nothing
downstream would have revealed it.

## The arms

| arm | CV s3 | matched random | strict 114 | clean 37 | test-other | `prec3` | `size3` | `shown3` | guard |
|---|---|---|---|---|---|---|---|---|---|
| C9 (incumbent) | 0.7013 | 0.4390 | 0.6404 | 0.5676 | 0.7771 | 0.2978 | 9.00 | 27.00 | prec FAIL |
| C10 | 0.6961 | 0.4382 | 0.6579 | 0.5676 | 0.7711 | 0.2887 | 10.00 | 30.00 | prec FAIL |
| L | 0.6921 | 0.3873 | 0.7105 | 0.6486 | 0.7410 | 0.2391 | 15.96 | 47.88 | prec FAIL |
| **L_trunc9** | **0.7026** | 0.4184 | **0.6930** | **0.6486** | **0.7831** | **0.3288** | 8.34 | 25.02 | **both ok** |
| L_pad9 | 0.6987 | 0.4390 | 0.6404 | 0.5676 | 0.7771 | 0.3015 | 9.00 | 27.00 | prec FAIL |
| L_t45 | 0.6882 | 0.3846 | 0.7105 | 0.6486 | 0.7771 | 0.2328 | 17.27 | 51.81 | prec FAIL |
| L_t50 | 0.6895 | 0.3860 | 0.6930 | 0.6216 | 0.7530 | 0.2260 | 18.75 | 56.26 | prec FAIL |
| L_mean *(post-hoc)* | 0.6947 | 0.4346 | 0.6930 | 0.5676 | 0.7530 | 0.2923 | 11.64 | 34.93 | prec FAIL |
| L_pad9_mean *(post-hoc)* | 0.6987 | 0.4390 | 0.6404 | 0.5676 | 0.7771 | 0.3015 | 9.00 | 27.00 | prec FAIL |

Published: CV 0.694737, strict 114 0.692982, clean 37 0.621622, test-other 0.777108. CV threshold 0.303684.

```
arms passing BOTH guard limbs: 1 of 9  (L_trunc9)
DECISION (prereg421.md section 4): nothing adoptable -- NULL
```

## W3 held, and it is the finding

`L_pad9` — lining, then padded or trimmed to exactly 9 residues **by distance, not probability** — returns to
the incumbent, and on the cryptic instruments it returns to it *exactly*:

| | vs C9 | |
|---|---|---|
| cv 760 | +10/−12, n = 22 | p = 0.8318 |
| strict 114 | +1/−1, n = 2 | p = 1.0000 |
| clean 37 | **+0/−0, n = 0** | p = 1.0000 |
| test-other 166 | +2/−2, n = 4 | p = 1.0000 |

Zero discordant chains on the clean 37 and two on strict 114. **Lining does not pick better residues than the
centroid rule. Its entire effect is parsimony** — it picks *fewer*. Bare `L`'s apparent cryptic advantage
(81/114 and 24/37 against C9's 73 and 21) survives nothing once the residue count is matched.

A second, independent confirmation of the same mechanism: **`L_pad9` and `L_pad9_mean` are identical to
machine precision on all four populations.** With fixed-size pockets, ranking by summed and by mean residue
probability are the same ordering. That is exactly what the amendment diagnosed, arriving from the other side.

## W1 refuted for bare lining, held for the truncated arm

§1's probe measured a per-cavity mean of 7.4 lining residues and predicted a precision gain. `L`'s `prec3` is
**0.2391**, *below* the incumbent's 0.2978. The cause, recorded in the amendment before the post-hoc arms
ran: pockets are ranked by **summed** residue probability, and a larger residue set has a larger sum, so with
variable-size pockets **the ranker prefers large pockets**. `L`'s top-3 size is 15.96 against a per-cavity
mean of 7.36 — the top three are not a random sample of cavities. Ranking the same cavities by **mean**
probability (`L_mean`, post-hoc) pulls top-3 size from 15.96 to 11.64 and `prec3` from 0.2391 to 0.2923,
confirming the diagnosis without rescuing the arm.

Capping membership instead of re-ranking is what works. **`L_trunc9` is the first arm in this entire
investigation to pass both guard limbs**: `prec3` 0.3288 against the 0.303684 threshold, `size3` 8.34.

## What L_trunc9 is, and what it is not

Counted in chains rather than rates, against the published configuration:

| population | L_trunc9 | published | |
|---|---|---|---|
| cv 760 | 534 | 528 | +6 |
| strict 114 | 79 | 79 | tie |
| clean 37 | 24 | 23 | +1 |
| test-other 166 | 130 | 129 | +1 |

Up or level on every instrument at once, which has not happened before in this investigation, and passing a
guard limb that 24 Phase 416 cells, 10 Phase 419 arm-cells and 36 Phase 420 windows all failed.

**It is still not an improvement.** The CV margin is **+0.0079**, far short of §4's +0.02, and paired it is
+60/−54, n = 114, **p = 0.6398** — indistinguishable from the adopted configuration. The clean-37 gain is one
chain (+3/−2, n = 5, p = 1.0000) and the strict-114 figure is a tie. So **W2 is refuted** — I predicted
precision would be bought at the cost of success@3, and success@3 did not fall — but what replaced the
predicted trade is a tie, not a gain.

The fair statement: L_trunc9 matches the shipped pipeline's success@3 while showing **25.02 residues against
26.70** and clearing the precision guard. That is a cheaper configuration of equal accuracy, not a better one.

**One caveat that belongs beside every L_trunc9 figure**: its membership depends on the residue probabilities
through the truncation, so it is excluded from GATE B by construction. The cavity *generator* remains
probability-free; only the choice of which residues to keep within a cavity uses `p`.

## A defect in my own decision code, found here and corrected

The `cryptic` condition initially read False for L_trunc9. It is an artifact: Phases 419, 420 and 421 all
compared against a hard-coded decimal for the published strict-114 figure, `0.6929824561404`, which is a
13-digit truncation **larger** than the exact 79/114 = 0.6929824561403509 by 4.9e-14. An arm that *ties* the
published figure at 79 of 114 therefore failed a `>=` test against it. L_trunc9 is the first arm in any of
the three phases to tie it.

`fixpub421.py` recomputes all four conditions from integer chain counts and rewrites the decision block,
keeping the original under `decision_v1_truncated_literal`. Exactly one condition changed —
`L_trunc9.cryptic False -> True` — and the decision is unchanged, because margin and paired still fail.

**Phases 419 and 420 were checked and are not affected**: their best arms on strict 114 were 0.6754385964912
(419 G3, m=9) and 0.675439 (420, `r3.2-8.0`), both well below 79/114, so no verdict there could have turned
on the literal.

## Verdicts

- **W1 — refuted for bare lining, held for L_trunc9.** `L`'s `prec3` falls to 0.2391; `L_trunc9`'s rises to
  0.3288 and clears the threshold. The route to the precision limb was real, but it runs through capping
  membership, not through the lining rule's own parsimony surviving the ranker.
- **W2 — refuted.** Success@3 did not fall for L_trunc9 (0.7026 against 0.7013). There is no trade; there is
  a tie.
- **W3 — HELD, and it is the phase's result.** L_pad9 returns to C9 within noise on CV and exactly on the
  cryptic instruments. Lining's advantage is parsimony alone.
- **W4 — refuted on point estimates, unsupported when paired.** Three arms reach 24/37 against the published
  23/37, but paired that is +3/−2, n = 5, p = 1.0000: one chain, no evidence.
- **W5 — HELD.** Nothing adoptable.

## What this closes

The residue-assignment rule was the second of the three things `RESULTS419.md` left open, and it is now
answered: the centroid rule was choosing *too many* residues, not the *wrong* ones, and fixing that buys the
precision guard without buying accuracy. One item remains from that list — G4's architecture at its
pre-registered capacity — plus stage 412b, which needs GPU.

The adopted configuration is unchanged: `("grow", K=30, d=12.0, min_size=3)`, depth 3, ranked by summed
residue probability, untruncated.

> **[Corrected by Phase 423]** This phase describes its generator as "fpocket-style alpha spheres".
> Phase 423 ran real fpocket 4.2.4 on all 1040 chains and measured the mean rank-1 Jaccard between it
> and `cavity416.py` at **0.1934 on CV** (median 0.0417; 48.7% of chains share no rank-1 residue),
> 0.2801 on strict 114 and 0.3349 on the clean 37. `cavity416.py` is therefore **not** a faithful
> reimplementation of fpocket. What this phase measured stands — a Delaunay alpha-sphere cavity family
> with a LIGSITE buriedness filter — but nothing here may be read as "fpocket was tried and failed".
> Separately, that family ranked by raw sphere count scores 0.5092 on CV against real fpocket's 0.3566.
