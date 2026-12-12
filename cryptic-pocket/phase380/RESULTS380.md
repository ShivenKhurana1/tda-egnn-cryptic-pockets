# Phase 380 — the grouping geometry is a live lever, and Phase 379's "no headroom" was geometry-specific

Pre-registered in `prereg380.md` (`33004e4`), before the records pickle was touched. 168 geometry cells x
4 report depths x 5 populations, scored with the Phase 327 grouping code imported verbatim. No model was
run and no retraining happened.

## 1. Gates — all four hard gates passed

```
G1 chain counts {'cv': 760, 'testother166': 166, 'strict114': 114}                      PASSED
G2 strict114     ok | s1 0.5000/0.5  s3 0.6930/0.693  s3_6 0.5263/0.526  o3 0.8509/0.851
                      prec 0.3417/0.342  size 10.3158/10.3  shown 26.6491/26.6
G2 testother166  ok | s1 0.5723/0.572  s3 0.7771/0.777  s3_6 0.5542/0.554  o3 0.8675/0.867
                      prec 0.3767/0.377  size 10.0341/10.0  shown 26.5783/26.6
G3 strict114 (79,19,16) ok | testother166 (129,15,22) ok                                PASSED
G4 reselection over Phase 327a's 18 configs: grow_K30_d12_m3 of 12 guard-passing        PASSED
```

G4 matters most: the rebuilt instrument, handed Phase 327a's own grid, reselects Phase 327's
configuration. The geometry axis is being measured the way Phase 327 measured it.

## 2. The CV disagreement, located (`cvdiag380.py`, `03cc439`)

`p327a.log` prints CV success@3 **0.699**; `p335_precheck.log` prints `cv: n 760 | hit 528` = **0.6947**
for the same configuration and the same chains. Two published artifacts disagree by about 3 chains. The
rebuild gives 0.6947 and agrees with the later one. The three Phase 327a baselines separate the causes,
because none takes a grouping parameter:

| arm | depends on | cv | test other | strict |
|---|---|---|---|---|
| P2Rank own order | `p2k`, `cen`, `y` — not `p` | **exact** | exact | exact |
| top-20 list as one pocket | `p`, `cen`, `y` | **+0.8 chains** | exact | exact |
| P2Rank re-ranked by model | `p2k`, `p`, `cen`, `y` | **+-1 chain** | exact | exact |
| selected grow K=30 d=12 | the above + grouping | **+6.4 on @1, -3.2 on @3** | exact | exact |

So the structures, labels and P2Rank output are bit-identical to Phase 327a's, and so are the strict and
test-other probabilities. Only the **CV probabilities** differ, by about one chain's worth at the
residue-ranking level; grouping then amplifies that to 3-6 chains, because a small change in the top-30
ordering changes which candidate seeds a pocket and so where its centre lands. Across Phase 327a's 18
cells the CV differences scatter in **both** signs (max |diff|: s1 0.0120, s3 0.0088, precision 0.0022),
which is the signature of a few chains' predictions, not of a systematic code change. `rescore_all.sh` is
not the cause — it touches only the Phase 322e test arm and never CV. The provenance cannot be pinned
further from what is on this machine, and the selection decision survives it (G4).

## 3. Both pre-registered mechanisms are confirmed, and they fight each other

**H1 — geometry trades pocket count against pocket size at fixed candidate count.** Confirmed. At K=30,
`grow` d=6 min_size=2 generates **8.2 pockets per chain against the adopted cell's 3.0**, and because its
pockets are small it does this at **higher** precision (0.370 vs 0.330 on CV) and shows **fewer** residues.
Unlike the candidate count, geometry buys pockets without diluting anything.

**H2 — `min_size` deletes what a fine geometry produces.** Confirmed, and it is brutal at the fine end:
at d=4, `min_size=3` leaves **0.35 pockets per chain** on CV (most chains get none at all) and success
collapses to 0.121. Dropping to `min_size=2` restores 3.0 pockets and 0.459. Sweeping `d` without
`min_size` would have strangled fine geometry and wrongly acquitted it.

## 4. Pre-registered verdicts — and the flaw in how I posed them

| verdict | outcome |
|---|---|
| V1 a different geometry beats the adopted one on the clean 37 under the guard | **no** (best `grow_K20_d6_m2` k=12, +0.081, CI lo exactly +0.0000) |
| V2 the adopted d=12 is a grid-boundary artifact | **no** |
| V3 `min_size` is a live lever | **no** |
| V4 geometry raises the pool ceiling at fixed K | **no** |
| V5 the guard binds the geometry axis too | **YES** |

**V2's "no" is a real result and it vindicates Phase 327.** Extending `grow` past its old range makes
things worse at K=30: CV success@3 runs 0.689 (d=10), **0.695 (d=12)**, 0.682 (d=14), 0.668 (d=16). d=12
is an interior optimum, not a boundary artifact. The d>12 region only wins where the guard already fails.

**The other four verdicts are answered exactly as written and they miss the phase's finding.** V2 and V3
interrogate CV at the published depth 3, where no geometry helps at all (best cell `grow_K30_d12_m2` at
+0.004, far under the +0.02 bar). V1 and V4 interrogate the clean 37, where n=37 gives +-0.19. Neither
crosses geometry with depth on CV — and that cross is where the gain lives. Phase 379 swept depth at fixed
geometry; this phase swept geometry at fixed depth; the winner needs both at once. What found it is
prereg section 7's own selection rule: argmax of CV success@3 among guard-passing cells.

## 5. Two candidates, selected on CV under the guard, then reported once

352 of 672 (cell, depth) pairs pass the guard on CV. **The adopted cell ranks 31st of 352.**

**Candidate A — `grow_K30_d6_m2` at depth 12, the CV argmax.** CV 0.7803 (+0.0855 over 0.6947), showing
24.0 residues against the adopted 26.7, at precision 0.334 against 0.330.

| population | n | adopted | A | paired diff [95%] | shown | prec | succ@1 |
|---|---|---|---|---|---|---|---|
| strict114 | 114 | 0.6930 | **0.7544** | +0.0614 [+0.0088, +0.1228] | 24.0 | 0.353 | 0.465 |
| strict_clean | 37 | 0.6216 | **0.7027** | +0.0811 [+0.0000, +0.1892] | 23.6 | 0.272 | 0.405 |
| testother166 | 166 | 0.7771 | **0.8313** | +0.0542 [+0.0181, +0.0964] | 24.0 | 0.387 | 0.361 |
| testother_clean | 144 | 0.7847 | **0.8403** | +0.0556 [+0.0139, +0.0972] | 23.8 | 0.385 | 0.368 |

**Candidate B — `grow_K30_d12_m2` at depth 6: the adopted geometry with `min_size` 2 instead of 3, six
pockets shown instead of three.** It gains less, and it costs nothing at the top of the list:
success@1 is **identical** to the adopted cell on all four populations (0.500 / 0.459 / 0.572 / 0.576),
because `min_size=2` only adds small pockets, which rank low.

| population | n | adopted | B | paired diff [95%] | shown | prec | succ@1 |
|---|---|---|---|---|---|---|---|
| strict114 | 114 | 0.6930 | **0.7281** | +0.0351 [+0.0088, +0.0702] | 28.8 | 0.331 | 0.500 |
| strict_clean | 37 | 0.6216 | **0.6757** | +0.0541 [+0.0000, +0.1351] | 28.4 | 0.255 | 0.459 |
| testother166 | 166 | 0.7771 | **0.8133** | +0.0361 [+0.0120, +0.0663] | 28.9 | 0.363 | 0.572 |
| testother_clean | 144 | 0.7847 | **0.8264** | +0.0417 [+0.0139, +0.0764] | 28.9 | 0.361 | 0.576 |

Candidate A's cost is at the top of the list: success@1 falls from 0.572 to 0.361 on test-other. Eight
small pockets are ranked worse at rank 1 than three large ones, while the right one lands inside the
first twelve. A is the better shortlist; B is the better single guess, and B is free.

> **Refinement (Phase 381).** The headroom measured here is real and it is a **rank-1** problem, not a
> depth problem: the oracle is flat in depth at every geometry (`oracle@1 = oracle@3 = oracle@12 =
> reach`), so one pocket suffices if it is the right one. Phase 381 swept 16 label-free ranking rules and
> none closes it — 7.9% of the gap at `grow_K60_d6_m2`, and nothing beats `sum` at the adopted geometry
> (+0.004 on CV, +0.000 once-reported on both strict populations). So candidates A and B buy recall by
> **enlarging the answer**, which is a substitute for ranking rather than ranking; the same recall sits at
> rank 1 for anything that can tell the pockets apart. See `phase381/RESULTS381.md`.

## 6. This corrects Phase 379, and the correction is mine

Phase 379 concluded, and I reported, that **"there is no ranking headroom. None."** That is true at the
adopted geometry and false in general. Pool reach equals success@3 there only because the geometry
generates 2.89 pockets, so "top 3" is almost "all of them". Change the geometry and the headroom appears:

| CV, guard-passing at depth 3 | pockets/chain | success@3 | pool reach | ranking headroom |
|---|---|---|---|---|
| `grow_K30_d12_m3` (adopted) | 3.03 | 0.695 | 0.712 | +0.017 |
| `grow_K30_d6_m2` | 8.22 | 0.626 | 0.780 | +0.154 |
| `grow_K60_d6_m2` | 15.95 | 0.609 | **0.875** | **+0.266** |

The last row passes the guard at depth 3 (precision 0.309 >= 0.3037). So on CV there is a quarter of a
point of reachable, guard-legal headroom that the current ranker cannot exploit — success@3 *falls* as the
pool enriches, because the extra pockets outrank the true one. On the clean 37 the best guard-passing
reach is 0.811 against success@3 0.568 (+0.243). **Re-ranking is the live lever, and it is the one I
declared dead.** Phase 335's tier-1 re-centring null stands; it was tested only at the adopted geometry
too, so it is a null about that geometry, not about re-centring.

## 7. Limits

- **Selection was over 352 guard-passing pairs**, so candidate A's CV +0.0855 is optimistically biased.
  The protection is the once-reported readout, which was not selected on: three of four populations
  exclude zero for both candidates.
- **The clean-37 interval's lower bound is exactly +0.0000** for both candidates. At n=37 the MDE is
  about +-0.19. The clean readout is consistent with the effect, not a demonstration of it. The
  test-other populations (n=166, 144) are what carry it.
- **`min_size` had never been swept.** Both candidates change it. It is part of the published tool's
  grouping, not a new mechanism, but it has no prior CV history.
- **Nothing is adopted here** (prereg section 7). Both candidates are reported, not installed.
- The sweep holds the hit criterion (8 A to the probability-weighted centre), the ranking rule (summed
  residue probability) and the guard itself fixed. The ranking rule is now the obvious next target.
