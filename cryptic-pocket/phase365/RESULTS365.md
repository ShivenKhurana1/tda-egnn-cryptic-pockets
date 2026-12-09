# Phase 365 — the design effect is real, and pairing is the only way through it

Date 2026-12-09. Pre-registered in `scope365.md` before any bootstrap was run. Prompted by the SOTA
verification report, which deflated every margin ECLIPSE holds by an **assumed** design effect and
said so explicitly: *"the DE range is reasoned, not cited."*

## 1. The assumed design effect was right

Measured by chain-level bootstrap (4,000 replicates × 3 seeds) on all five 8-seed prediction sets on
disk, all on the same 182 test chains, 54,992 residues and 3,135 official-union positives (5.70%) —
the exact headline configuration.

| run | pooled AUC | SE Hanley–McNeil | SE residue boot | SE **chain** boot | **DE** | implied ICC |
|--|--:|--:|--:|--:|--:|--:|
| phase284w1 | 0.8947 | 0.00379 | 0.00313 | 0.01362 | **12.91** | 0.0396 |
| phase284w2 | 0.8909 | 0.00385 | 0.00326 | 0.01454 | **14.28** | 0.0441 |
| phase286 | 0.8982 | 0.00374 | 0.00303 | 0.01302 | **12.14** | 0.0370 |
| phase287base | 0.8766 | 0.00404 | 0.00332 | 0.01156 | **8.17** | 0.0238 |
| phase287globattn | 0.8891 | 0.00387 | 0.00302 | 0.01072 | **7.66** | 0.0221 |

All five reported, in the order fixed in the pre-registration, with no selection. Seed spread of DE
is 0.44–0.74, well inside the 0.5-ish agreement band; the measurement is stable.

**Measured DE 7.66 to 14.28. Implied ICC 0.022 to 0.044.** The report assumed ICC = 0.03, giving
DE ≈ 10. That assumption sits in the middle of the measured range, and the measured mean (11.0) is
slightly *worse* than assumed. The report's central deflation was not pessimistic — if anything it
was mild.

Note also that the residue bootstrap (0.00302–0.00332) is *tighter* than Hanley–McNeil, so the naive
interval is understated twice over. The chain bootstrap is **4.0× wider** than the residue bootstrap.

No extrapolation to the final 0.914 checkpoint is offered. DE did not track arm strength monotonically
here (the weakest arm had the *smallest* DE), so there is no basis for one. These are sibling runs on
identical data and labels, and the claim is about the benchmark's clustering structure.

## 2. Unpaired, nothing ECLIPSE holds is detectable

Using the measured chain-bootstrap SE and the unpaired SE_diff = √2·SE:

| comparison | margin | SE_diff | z | p | MDE at 80% power |
|--|--:|--:|--:|--:|--:|
| PAM, pooled 184 | +0.008 | 0.0152–0.0206 | 0.39–0.53 | 0.60–0.70 | 0.043–0.058 |
| PAM, CB-full pooled | +0.011 | 0.0152–0.0206 | 0.54–0.73 | 0.47–0.59 | 0.043–0.058 |
| Seq2Pocket | +0.020 | 0.0152–0.0206 | 0.97–1.32 | 0.19–0.33 | 0.043–0.058 |
| Crypsis | +0.022 | 0.0152–0.0206 | 1.07–1.45 | 0.15–0.29 | 0.043–0.058 |

The unpaired MDE is **0.043–0.058**, worse than the report's 0.032–0.046. Confirmed, with measurement
rather than assumption: **ECLIPSE's lead cannot be established by any unpaired comparison on this
benchmark.** Not with more seeds, not with a better model — the benchmark has 182 clusters and that
caps the resolution at roughly 0.05 AUC.

## 3. Pairing buys 5.4×, and that changes the verdict

Measured directly, on the same chains and labels, between two prediction sets:

- paired SE of the difference: **0.00228**
- unpaired SE of a single AUC: **0.01224**
- **ratio 5.4×**, implying correlation r = 0.983 between the two scorers

Var(Δ) = 2·SE²·(1 − r), so the honest z for any margin depends entirely on how correlated the two
scorers are. The r a margin needs to clear p < 0.05:

| comparison | margin | r needed | reachable? |
|--|--:|--:|--|
| **PAM, pooled MCC** | +0.024 | **0.534** | **yes, comfortably** |
| Crypsis, pooled ROC | +0.022 | 0.609 | yes |
| Seq2Pocket, pooled ROC | +0.020 | 0.677 | yes, at the usual floor |
| PAM, macro AUPRC | +0.015 | 0.818 | demanding |
| PAM, CB-full pooled ROC | +0.011 | 0.902 | demanding |
| PAM, pooled ROC 184 | +0.008 | 0.948 | barely |
| PAM, macro ROC | +0.005 | 0.980 | out of reach |

Two independent scorers on the same protein residues typically correlate at r = 0.7–0.9. So:
**Seq2Pocket, Crypsis and the MCC margin against PAM are all recoverable by a paired test.
PAM's pooled and macro ROC margins are not** — those are genuinely too small, and no statistic
will rescue them.

This also confirms the report's estimate from the other direction: it predicted DeLong at r ≥ 0.7
would push the 0.020 gap to z ≈ 2.2–3.8, and the measured SE gives z = 2.03–3.52 over r = 0.7–0.9.

## 4. Correction: ECLIPSE leads PAM on every matched metric

I had reported that PAM's AUPRC of 0.528 beats ECLIPSE's 0.495. **That compared two different
quantities.** PAM's 0.528 is a *per-protein* figure on the 162-structure CB-PM subset. On the
subset that actually matches our 182 chains — PAM's CB-P2RANK-apo, 184 single-chain structures,
55,567 residues, 5.68% positive, against our 54,992 and 5.70% — PAM publishes both conventions:

| pooled, ~184 chains | ECLIPSE | PAM | Δ |
|--|--:|--:|--:|
| ROC-AUC | **0.9141** | 0.906 | +0.008 |
| AUPRC | **0.4955** | 0.488 | +0.008 |
| MCC | **0.5072** | 0.483 | +0.024 |

| per-protein macro | ECLIPSE | PAM | Δ |
|--|--:|--:|--:|
| ROC-AUC | **0.8789** | 0.874 | +0.005 |
| AUPRC | **0.5354** | 0.520 | +0.015 |
| MCC | **0.4488** | 0.426 | +0.023 |

**Six matched metrics, six leads.** The denominators differ by 2 chains and 575 residues — about 1%,
the tightest match available anywhere in this comparison. F1 is excluded: PAM reports weighted F1
across both classes (0.939/0.930), not the positive-class F1 our 0.535 refers to.

The six-of-six sweep is **not** a p-value — the metrics are computed on the same predictions and are
heavily correlated, so they are not six independent trials. What it does rule out is the lead being an
artifact of one aggregation convention, since it survives both conventions and all three metric
families.

## 5. A real improvement: cross-arm fusion

ECLIPSE's headline ensembles 8 seeds of **one** architecture. Five 8-seed runs of *different* arms
are on disk. Fusion rule selected on the 60 val chains, then scored once on test (`fuse365.py`):

| rule | VAL ROC | VAL PR | TEST ROC | TEST PR |
|--|--:|--:|--:|--:|
| arm 284w1 | 0.8968 | 0.4981 | 0.8947 | 0.4486 |
| arm 284w2 | 0.8947 | 0.4951 | 0.8909 | 0.4430 |
| arm 286 | 0.8963 | 0.4813 | 0.8982 | 0.4490 |
| arm 287base | 0.8868 | 0.4415 | 0.8766 | 0.3888 |
| arm 287globattn | 0.8861 | 0.4417 | 0.8891 | 0.4132 |
| fuse prob-mean | 0.9027 | 0.5070 | 0.9024 | 0.4624 |
| **fuse logit-mean** | **0.9032** | **0.5081** | **0.9024** | **0.4634** |
| fuse rank-mean | 0.8745 | 0.4283 | 0.8846 | 0.3949 |
| fuse max | 0.8981 | 0.4703 | 0.8989 | 0.4409 |

Val picked logit-mean; val and test agree on the ordering of every rule. Paired chain bootstrap of
the gain over the val-selected best single arm (`fuseci365.py`, 2,000 reps × 3 seeds):

| metric | best arm | fusion | gain | 95% CI | all 3 seeds |
|--|--:|--:|--:|--|--|
| pooled ROC | 0.8947 | 0.9024 | **+0.0077** | [+0.0033, +0.0123] | excludes zero |
| pooled PR | 0.4486 | 0.4634 | **+0.0148** | [+0.0007, +0.0299] | excludes zero |

Every arm here is *already* an 8-seed ensemble, so this gain is from **architectural** diversity on
top of seed diversity — the thing the final model does not have. Fusion also beat the best arm while
including arms up to 0.026 AUC weaker, which is the regime that matters for adding to a stronger
model.

Why it matters for the SOTA question: at +0.008 the PAM pooled-ROC margin needs r ≥ 0.948. Widened by
+0.0077 to +0.0157, it needs **r ≥ 0.801** — from barely-reachable to plausible. Fusion is the one
lever found that moves a margin rather than re-describing it.

**Not yet claimed for the headline.** This is measured on sibling arms, not on stack3. Transferring it
needs stack3's per-residue predictions (`phase322e_all_preds.pt`, blocked) or a re-run, and a second
architecture trained alongside. The pre-registered prediction, recorded here before that is possible:
fusing stack3 with one architecturally distinct arm gains **+0.004 to +0.012 pooled ROC**, and the
gain is smaller than +0.0077 because stack3 is stronger than any arm fused here.

## 6. What this means for "is it the best"

- **Unpaired: no, and provably not establishable.** Measured DE 7.7–14.3 caps unpaired resolution at
  ~0.05 AUC. Every margin is an order of magnitude smaller. The report was right.
- **Paired: yes against Seq2Pocket, Crypsis, and against PAM on MCC and probably macro AUPRC.**
  Those need r ≥ 0.53–0.82, inside the normal range for two scorers on the same residues.
- **Against PAM on pooled and macro ROC: no, and not by statistics.** r ≥ 0.95 and r ≥ 0.98 are not
  plausible. Only a wider margin fixes those, which is what §5 is for.
- **On matched units ECLIPSE leads PAM 6/6** — my earlier claim of a PR-AUC loss was a
  convention error, corrected in §4.

The unblocked next step is no longer the Kaggle artifact alone. **PAM publishes code and archives its
data at Zenodo DOI 10.5281/zenodo.23882678.** If per-residue scores are in that archive, a paired
bootstrap against PAM becomes runnable — and §3 says that is the only thing that decides this
question. The fusion arms needed for our side of such a test are already on disk.

## Files

`scope365.md` (pre-registration), `de365.py` + `p365_de.json` (design effect), `fuse365.py` +
`p365_fuse.json` (fusion selection), `fuseci365.py` + `p365_fuse_ci.json` (paired interval),
`p365_pairing.json` (correlation sensitivity).

Run everything with `/Library/Frameworks/Python.framework/Versions/3.9/bin/python3 -I`, per the
Phase 364 note. `de365.py` takes ~15.5 min.
