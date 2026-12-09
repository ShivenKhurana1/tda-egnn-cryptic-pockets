# Phase 364 — the ranking headroom is not reachable with these features

Date 2026-12-08. Pre-registered in `scope364.md` before any test number existed. Last planned
improvement attempt.

## Verdict: pre-registered criterion NOT met

The criterion was **D1 beats A at both k=1 and k=3 with all three bootstrap seeds excluding zero**.
D1 (the deployable arm: a learned re-ranker over ECLIPSE's own candidates) produced **no gain at all**.

| k | A (Phase 361) | D1 (learned) | D1 − A |
|--:|--|--|---|
| 1 | 0.577 | 0.577 | +0.000 [+0.000, +0.000] |
| 3 | 0.764 | 0.769 | +0.005 [−0.011, +0.027] |
| 5 | 0.819 | 0.819 | +0.000 [−0.016, +0.016] |
| 10 | 0.852 | 0.857 | +0.005 [+0.000, +0.016] |

Not a small effect — a null one. The fitted model reproduces ECLIPSE's existing sum-probability
ordering because its coefficients are dominated by `mean_p` (+1.186) and every ECLIPSE pocket is
trimmed to <= 10 residues, so mean and sum order them near-identically.

**The model learned essentially nothing.** Grouped-by-chain 5-fold CV on val: AUC **0.872 ± 0.014**,
against `mean_p` alone at **0.864** across all candidates and **0.921** within ECLIPSE's own pool.
Five features bought 0.008 AUC over one feature.

## D2 failed by the mechanism predicted in the pre-registration

`scope364.md` said the source indicator would mostly encode the base-rate gap (ECLIPSE candidates hit
5.5% of the time, lacuna's 38.4%) and that a model leaning on it might learn a harmful preference.
It did: `src_lac` took a **+0.529** coefficient, and D2 is worse than A on DCC at every k
(−0.049 / −0.033 / −0.044 / −0.027, none significant). Its sole win is Jaccard@10 (+0.093 *), which
only replicates Phase 363's +0.088.

Standardised coefficients: `mean_p` +1.186, `src_lac` +0.529, `within_rank` −0.503, `max_p` +0.408,
`log_n` +0.170.

## The one real positive: reciprocal rank fusion, parameter-free

RRF was pre-registered in the arms table, with the note "if RRF wins, the learned model is not the
story". It wins, on one criterion only:

| k | A | RRF | RRF − A (DCC) | A | RRF | RRF − A (Jaccard) |
|--:|--|--|---|--|--|---|
| 1 | 0.577 | 0.577 | +0.000 [+0.000, +0.000] † | 0.505 | 0.505 | +0.000 [+0.000, +0.000] † |
| 3 | 0.764 | 0.764 | +0.000 [−0.038, +0.038] | 0.648 | **0.687** | +0.038 [+0.000, +0.082] |
| 5 | 0.819 | 0.797 | −0.022 [−0.066, +0.022] | 0.681 | **0.731** | **+0.049 [+0.005, +0.093] *** |
| 10 | 0.852 | **0.868** | +0.016 [−0.027, +0.060] | 0.698 | **0.819** | **+0.121 [+0.066, +0.176] *** |

**No DCC gain anywhere.** A real Jaccard gain at k=5 and k=10, significant under all three seeds;
k=3 has a lower bound of exactly 0.000 and is not claimed.

† **The k=1 rows are an artifact, not evidence.** With RRF k=60, a rank-1 candidate from either
source scores exactly 1/61, so the two sources tie; Python's sort is stable and ECLIPSE candidates are
appended first, so ECLIPSE wins every rank-1 tie. RRF@1 equals A@1 **by construction**. The
interval of [+0.000, +0.000] reflects that identity, not agreement between methods.

Why RRF works where the learned model does not: interleaving by within-source rank preserves
ECLIPSE's top picks (hence no change at low k) while admitting lacuna's candidates into the tail,
where their better residue-level overlap raises Jaccard. It needs no fitting, which is exactly why it
beat a model fitted on 60 chains.

## Conclusion

The ranking headroom Phase 363 identified — union oracle **0.956 DCC / 0.868 Jaccard** against 0.577
and 0.505 at k=1 — is **not reachable with the features available**. ECLIPSE's probability field is
already near its per-candidate discriminative limit on its own pool (AUC 0.921); lacuna's geometric
descriptors are chance-level (0.471–0.562); its rank carries a little signal (0.609 negated) and
interleaving is the only way found to use it, paying off solely in the Jaccard tail.

Caveats on the one positive: RRF still requires running lacuna at inference (~130 s per chain of NMA
plus the ESM-2 pass), so it is not deployable as ECLIPSE alone, and a Jaccard@10 gain is the least
useful operating point. It is a real, replicated, pre-registered effect, and it is small.

**The next genuine step is not a scoring change.** Every gain found in the grouping layer across
Phases 361, 363 and 364 has been small, illusory, or a correction of my own error. The pattern is
that ECLIPSE is a per-residue model (ROC 0.914) being asked to do pocket-level work by post-hoc
grouping. The principled fix is candidate-level supervision — training to score pockets rather than
residues — which is a new training run, not a re-ranker.

## No further attempts on this feature set

`scope364.md` committed to this in advance: no second model, no feature search, no threshold tuning
on test. D1 and D2 both failed; that conclusion stands as written.

## Reproducibility note

Run these with the python.org framework interpreter explicitly:
`/Library/Frameworks/Python.framework/Versions/3.9/bin/python3 -I`. Two Python 3.9.5 installs are on
PATH here and only that one carries numpy/scipy/sklearn/torch in its own site-packages; `-I` drops
user site-packages, so bare `python3 -I` fails or silently differs depending on PATH. Every earlier
phase in this line ran under the framework build.

## Files

`scope364.md` (pre-registration), `feat364.py` (val feature diagnostic), `rerank364.py` (arms + test
scoring), `rrf_ci364.py` (RRF intervals), `p364.json`, `p364_rrf.json`, `p364_val_feats.json`,
`lacuna_val_reports.tar.gz` (60 val reports, 111 KB, force-added past `.gitignore`).
