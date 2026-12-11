# Phase 361 — pocket extraction: the 11-point gap was mostly my own measurement error

Date 2026-12-08. Follow-up to Phase 360, which reported that ECLIPSE's localization head (DCC@1
0.610) beat its own greedy-grow pipeline (0.500) by 11 points, and read that gap as headroom.

## Headline

**There was no 11-point gain available.** Of the gap:

- **~7.7 points were a defect in my Phase 360 reimplementation** of Phase 327's grouping, now removed.
  This is not a gain; it is a bug I introduced being taken back out.
- **~3.3 points are genuine remaining headroom** (loc head 0.610 vs corrected pipeline 0.577).

The corrected extractor reproduces Phase 327's already-published performance. ECLIPSE was always this
good; the Phase 360 scaffolding was not.

| | pockets/chain | median pocket size | DCC@1 | DCC@3 |
|---|--:|--:|--:|--:|
| **Phase 327, "test other"** (166 CryptoBench test chains, `p327b.json`) | 2.73 | **8** | **0.572** | **0.777** |
| Phase 327, "strict" (114 chains, 98 of them benchmark set) | 2.73 | 8 | 0.500 | 0.693 |
| Phase 360 baseline, r=12 A, no trim | 9.4 | 28 | 0.500 | 0.709 |
| **Phase 361 selected, r=14 A, N=10** | — | ~10 | **0.577** | **0.764** |

## The Phase 360 validation check was a false positive

Phase 360 claimed "the reimplementation reproduces Phase 327" on the grounds that 0.500 / 0.709 fell
inside a reported range of 0.50-0.57 and 0.693-0.777. **It fell inside the wrong end of that range.**
0.500 / 0.693 is the *strict* group: 114 chains, 98 from the benchmark set. The scored population here
is the 182 CryptoBench **test** chains, whose correct comparison is *test other*, 0.572 / 0.777. Against
the right group the reimplementation was 7 points low at k=1, and its 28-residue pockets against Phase
327's median of 8 should have been conclusive on their own.

Matching the wrong subgroup is what let a miscalibrated reimplementation pass as validated and ship in
`529c2a2`. A reproduction check has to name the chain population it is checking against, not just a
range of numbers from the same phase.

> **Confirmed against a homology-clean comparator (Phase 373).** Phase 372 found that 43 of the 166 "test
> other" chains carry a >=30% identity training homolog. On the clean 123 the comparator is **0.569 /
> 0.781**, against the 0.572 / 0.777 this table uses — the bar does not move. And with both groups
> screened the same way, the strict-vs-test-other gap is **larger**, not smaller: +0.281 [+0.080, +0.483]
> at top-3 on clean chains, where the published 166-vs-114 gap of +0.084 never cleared zero. The
> "wrong subgroup" this phase identified was wrong by more than it could show at the time. See
> `phase373/RESULTS373.md` §4-5.
>
> **Revised (Phase 374).** Those flags were screened against 335 chains no checkpoint trained on. On the
> corrected split the comparator is **0.576 / 0.785** on 144 clean chains — this table's figures still
> hold — and the gap is **+0.163 [+0.0002, +0.333]** at top-3, clearing zero by two ten-thousandths. Still
> larger than the published +0.084, but not by the margin the line above claims. The residue AUC gap is
> +0.138 [+0.063, +0.217]. See `phase374/RESULTS374.md` §4.

## Protocol

Fixed in `scope361.md` before any test number existed: tune on the 60-chain val split (disjoint from
test, intersection asserted 0, identical across 3 arms x 8 seeds); select on a single pre-registered
scalar, mean of val DCC@1, DCC@3, Jaccard@1, Jaccard@3; score test **once** for the baseline and the
one selected configuration. Grid: `r` in {8,10,12,14}, `N` in {none,8,10,12,14,16,20}, `w` in
{0,0.05,0.1,0.2,0.4} where ranking is `prob_sum * exp(-w * dist(centre, loc_head))`.

A frame assertion aborts the run unless loc@1 on test reproduces Phase 360's 0.610. It returned 0.610.

## Test, scored once

Selected: **r=14 A, N=10, w=0**.

| k | DCC baseline | DCC selected | diff | Jac baseline | Jac selected | diff |
|--:|---|---|---|---|---|---|
| 1 | 0.500 | **0.577** | +0.077 [+0.022, +0.132] | 0.269 | **0.505** | +0.236 [+0.170, +0.302] |
| 3 | 0.709 | **0.764** | +0.055 [+0.005, +0.104] | 0.352 | **0.648** | +0.297 [+0.220, +0.374] |
| 5 | 0.758 | **0.819** | +0.060 [+0.016, +0.110] | 0.379 | **0.681** | +0.302 [+0.220, +0.385] |
| 10 | 0.830 | 0.852 | +0.022 [−0.027, +0.071] | 0.412 | **0.698** | +0.286 [+0.198, +0.368] |

Read as recovery, not improvement: the DCC column arrives at Phase 327's own numbers.

## Two predictions of mine that were wrong

1. **The loc-head prior is worthless here.** `w=0` was selected and every `w>0` configuration scored
   slightly worse on val. My stated lead hypothesis — that re-ranking candidates by proximity to the
   localization head would recover the 11 points — is **not supported**. The whole effect came from
   extent trimming, the secondary hypothesis. The head localizes better than the pipeline ranks, but
   its centre carries no usable ranking signal over candidates the probability field already found.
2. **Val did not overfit.** I warned that 140 configs on 60 chains would make the val optimum
   optimistic. Val gained +0.183 on the objective, test +0.166: **91% transfer**, essentially no
   shrinkage.

## Boundary check (val only, test deliberately not re-scored)

`r=14` sat on the grid edge, so the radius was extended on val alone:

| r | 8 | 10 | 12 | 14 | 16 | 18 | 22 |
|---|--|--|--|--|--|--|--|
| best val obj | 0.492 | 0.567 | 0.600 | 0.629 | **0.642** | 0.629 | 0.633 |

A plateau from 14 to 22, peaking at r=16 by 0.013 on the objective — under one chain out of 60. The
pre-registered r=14 is inside the plateau. Test was **not** re-scored at r=16; that would be a second
look at test for a difference smaller than the noise.

## What this does to the lacuna comparison (Phase 360)

Paired per chain over all 182, tuned extractor vs lacuna surface-fusion. `*` marks an interval
excluding zero.

| k | lacuna | ECL base | ECL tuned | tuned − lacuna | |
|--:|---|---|---|---|--|
| **DCC** 1 | 0.495 | 0.500 | **0.577** | +0.082 [+0.000, +0.165] | |
| 3 | 0.698 | 0.709 | **0.764** | +0.066 [+0.011, +0.121] | * |
| 5 | 0.769 | 0.758 | **0.819** | +0.049 [−0.005, +0.104] | |
| 10 | 0.808 | 0.830 | **0.852** | +0.044 [−0.011, +0.099] | |
| **Jaccard** 1 | 0.451 | 0.269 | **0.505** | +0.055 [−0.027, +0.143] | |
| 3 | **0.665** | 0.352 | 0.648 | −0.016 [−0.082, +0.055] | |
| 5 | **0.753** | 0.379 | 0.681 | −0.071 [−0.137, −0.005] | * |
| 10 | **0.791** | 0.412 | 0.698 | −0.093 [−0.159, −0.027] | * |

**Verdict: close, with ECLIPSE ahead at low k on DCC and lacuna holding the Jaccard tail.** Only
DCC@3 is statistically clean for ECLIPSE; DCC@1's interval has a lower bound of exactly 0.000 and
DCC@5/@10 contain zero. lacuna's k>=5 Jaccard win survives unchanged. The eyeball reading of the two
tables — "ECLIPSE now wins at every k" — does not survive the paired bootstrap, and is not claimed.

**Phase 360's DCC row understated ECLIPSE** and its "ties at every k" verdict is superseded by the
table above. `RESULTS360.md` carries a pointer here.

Asymmetry that still stands: ECLIPSE is val-tuned here, lacuna ran at its paper defaults. Its authors
tuned those on CryptoBench themselves, so this is not a like-for-like tuning budget in either
direction, and it should be stated wherever this row is cited.

## Where the remaining headroom actually is

Loc head 0.610 @1 against the corrected pipeline's 0.577: **3.3 points**, not 11. Extent is now
calibrated and the ranking prior is a dead end, so capturing that remainder needs something other
than these three knobs. Given Phase 302, Phase 344 and Phase 359 all came back null or sub-threshold,
and Phase 312 caps conformational-ensemble gains at +0.051 [−0.004, +0.113], 3.3 points of extraction
headroom is not where the next real improvement is.

## Files

`scope361.md` (protocol, pre-registered), `extract361.py` (grid + test scoring), `compare361.py`
(boundary check, lacuna head-to-head), `p361.json`, `p361_compare.json`.
