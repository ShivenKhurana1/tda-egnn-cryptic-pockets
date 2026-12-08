# Phase 363 — the candidates are complementary; the scorer cannot exploit it

Date 2026-12-08. Pre-registered in `scope363.md` before any number was computed. Parameter-free by
necessity: lacuna has 0/60 coverage of the val split, so nothing could be tuned and test is a single
clean evaluation.

## Verdict

**The pre-registered success criterion was not met.** It required C − B positive at **both** k=5 and
k=10 with all three bootstrap seeds excluding zero. Actual: k=5 is +0.022 (not significant), k=10 is
+0.088 (significant). One of two.

But the kill switch passed decisively, and the combination of those two facts is the finding:
**ECLIPSE and lacuna do generate complementary candidates, and ECLIPSE's probability field cannot
rank the merged pool well enough to profit from it.** On DCC, adding lacuna's candidates makes things
actively *worse*.

## Kill switch — complementarity is real

Oracle over all candidates, i.e. does the set contain the site at all:

| | ECLIPSE | lacuna | union | union − ECLIPSE |
|---|--:|--:|--:|---|
| DCC <= 8 A | 0.901 | 0.824 | **0.956** | +0.055 [+0.022, +0.093] * |
| Jaccard >= 0.25 | 0.714 | 0.791 | **0.868** | +0.154 [+0.104, +0.209] * |

`*` = all three bootstrap seeds agree. Only **4.2%** of lacuna's candidates duplicate an ECLIPSE one
(Jaccard > 0.5), so the two sets really are near-disjoint, consistent with Phase 360's finding that
19.9% of its pockets sit within 2 A of an alpha pocket.

## Ranked result — the union loses on DCC and wins only at k=10 on Jaccard

A = ECLIPSE/sum (Phase 361 baseline), B = ECLIPSE/mean (scoring control), C = union/mean,
LAC = lacuna alone/mean. **C − B is lacuna's candidate contribution**, with the scoring change
held fixed.

| k | A | B | LAC | C | C − B | |
|--:|--|--|--|--|---|--|
| **DCC** 1 | 0.577 | 0.577 | 0.511 | 0.555 | −0.022 [−0.055, +0.011] | |
| 3 | **0.764** | 0.753 | 0.676 | 0.692 | **−0.060 [−0.115, −0.011]** | * |
| 5 | 0.819 | **0.824** | 0.769 | 0.758 | **−0.066 [−0.121, −0.011]** | * |
| 10 | 0.852 | 0.852 | 0.824 | 0.830 | −0.022 [−0.071, +0.027] | |
| **Jac** 1 | **0.505** | 0.505 | 0.412 | 0.489 | −0.016 [−0.060, +0.027] | |
| 3 | 0.648 | 0.643 | 0.615 | 0.643 | +0.000 [−0.049, +0.049] | |
| 5 | 0.681 | 0.687 | 0.714 | 0.709 | +0.022 [−0.033, +0.077] | |
| 10 | 0.698 | 0.698 | 0.791 | **0.786** | **+0.088 [+0.027, +0.148]** | * |

The scoring control did its job and was nearly inert: B − A is at most 0.011 at any k, because
ECLIPSE's pockets are trimmed to a fixed 10 residues, so mean and sum rank them almost identically.
Every effect in C − B is therefore lacuna's candidates, not the switch from sum to mean. Had I
reported only C − A I could not have said that.

## Why adding good candidates makes it worse

Mean member probability is not comparable across the two generators. lacuna's pockets are drawn from
an NMA ensemble and some score highly on ECLIPSE's field while sitting in the wrong place, so they
displace genuinely better ECLIPSE candidates out of the top 3 and top 5. The union has 27.2
candidates per chain against ECLIPSE's 17.2, and at small k extra candidates are a liability unless
the scorer can rank them. No deduplication was applied — it would have needed a threshold, i.e. a
parameter — and at 4.2% duplication that is not what drove the loss.

## What this reframes

My hypothesis was that ECLIPSE generates poorly and ranks well. The oracle numbers say the opposite
about the bottleneck: ECLIPSE's own candidate set already contains the site on **0.901** of chains by
DCC, and its ranking converts that to **0.577** at k=1 — a conversion rate of 0.64. Generation was
never the binding constraint; **ranking is**, and the union makes ranking harder.

That also prices the remaining headroom properly. If ranking were solved, the union ceiling is 0.956
DCC and 0.868 Jaccard against today's 0.577 and 0.505 at k=1. Phase 361 put extraction headroom at
3.3 points; this says the *ranking* headroom is far larger. It is also the hardest part, and nothing
here shows it is reachable.

## What must not happen next

The obvious move — try other scoring functions on the union until one wins — is **tuning on test**,
because lacuna has no val coverage. Any learned or tuned re-ranker needs either a lacuna run over the
60 val chains (~2 h of ESM-2 compute, plus a 2.5 GB re-download) or K-fold cross-fitting over test,
and a fresh pre-registration. The single significant win here (Jaccard k=10, +0.088) is not a licence
to go looking for more at other operating points.

## Files

`scope363.md` (pre-registration), `hybrid363.py`, `p363.json`. Reads the lacuna reports from
`../phase360/lacuna_reports.tar.gz`.
