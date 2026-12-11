# Phase 369 — Per-chain AUCs for the 98 independent cryptic proteins

Phases 321–324 scored the `csb_cryptic` cohort but stored only aggregates, so the 98 chains could
not be placed on an axis and the per-protein figure carried no interval. This re-runs the released
tool chain by chain on Kaggle and saves per-residue probabilities, so the cohort need not be run
again.

## 1. The Kaggle blocker was a wrong auth mechanism

The project has carried a "`blackpearls1` credentials are broken" blocker for many phases, and
Phase 368 restated it. It was wrong, and so was Phase 368. The token authenticates — with
**Bearer**, not the HTTP Basic scheme the legacy client uses:

| endpoint | Basic | **Bearer** | bogus Basic |
|---|---|---|---|
| `kernels/list` | 401 | **200** | — |
| `competitions/list` | 401 | **200** | — |
| `datasets/list?user=…` | 200 | 200 | **200** (public, proves nothing) |

The earlier "credentials work" claim in Phase 367's correction was also unfounded: it rested on a
public endpoint that returns 200 for any credentials at all. Both errors are now resolved in the
same direction — the token is fine, Basic auth is not.

## 2. All three pre-registered gates passed exactly

Gates were fixed before the run, against the recorded Phase 324 aggregates:

| gate | expected | measured | |
|---|---|---|---|
| residues scored | 21,666 | **21,666** | PASS |
| positives | 1,523 | **1,523** | PASS |
| pooled ROC-AUC | 0.8669 ± 0.005 | **0.8669** | PASS |

Residues and positives match to the unit and pooled ROC to four decimals, so the labels built here
from `site_residues` **are** the labels Phases 322/324 used and the inference path is the same one.

The cohort is 98 and not 99 because `2xb1_A` appears twice among the 99 cryptic entries under two
accessions (Q9BRQ0 and Q86UU0); 99 entries collapse to 98 distinct apo chains. That accounts for
the 98 of the original run exactly.

## 3. The number that did not exist before

**Per-protein ROC-AUC 0.8487, 95% CI [0.8138, 0.8810]** (20,000-sample bootstrap over chains;
recorded figure 0.8483, no interval). Per-chain spread: median 0.925, IQR 0.755–0.972, min 0.144,
max 1.000, with 5 of 98 chains below chance.

## 4. Within genuinely cryptic sites, crypticity severity carries no signal

| comparison | result |
|---|---|
| `apo_voxels` vs per-chain AUC, 98 chains | Spearman **−0.028**, p = 0.787 |
| `apo_voxels == 0` (n=45) | mean AUC **0.8616** |
| `apo_voxels > 0` (n=53) | mean AUC 0.8378 |

The 45 chains with **literally no apo pocket at all** score *higher* than the rest. The range is
narrow by construction (0–30 by the cryptic rule), which limits power to see a gradient inside it,
but the extreme subgroup is the decisive case and it does not suffer.

## 5. The two cryptic cohorts genuinely differ

| cohort | n | mean per-chain AUC | median |
|---|---|---|---|
| csb98 (independent) | 98 | **0.8487** | 0.9255 |
| CryptoBench strict cryptic | 16 | **0.6358** | 0.7179 |

Difference **+0.2129, 95% CI [+0.0622, +0.3677]**, Mann–Whitney p = 0.0118. The interval excludes
zero, so this is established rather than suggestive. Caveat: the CryptoBench per-chain AUCs come
from the project's own 284w1 8-seed arm, since Phases 321–324 stored no per-chain values for those
either; the released stack3 scores that subset slightly higher (0.681 vs 0.658), which would
narrow the gap a little, not close it.

## 6. What this settles

Phase 367 §5 found a strong monotone relationship between apo pocket volume and performance
*within* CryptoBench (Spearman +0.47 to +0.51, quintiles 0.645 → 0.960) and I drew from it that
cryptic sites are intrinsically a ~0.65 problem needing conformational information. That inference
is now refuted on its own terms:

- an independent cohort of 98 proteins, cryptic by the same published voxel rule and
  indistinguishable in severity (apo_voxels median 3.0 vs 0.0, p = 0.231), scores **0.849
  [0.814, 0.881]** per protein;
- **within** the cryptic regime, severity predicts nothing (Spearman −0.028), and the zero-voxel
  extreme scores highest;
- the CryptoBench-16 figure is significantly below the independent cohort, not representative of
  it.

So the Phase 367 gradient is real but is driven by the pre-formed end being easy together with
something specific to those 16 chains — not by crypticity as such. "Truly cryptic sites remain
hard" is not supported at 0.85 per protein on 98 of them. The useful open question is no longer how
to fix cryptic prediction in general but **what is different about CryptoBench's strict cryptic
chains**, which is now a well-posed question with per-chain data on both sides.

> **Correction (Phase 370).** Section 6 over-reads the 0.849. **82 of these 98 chains have a
> >=30%-identity training homolog**; only 16 do not. Within the cohort, clean chains score 0.738
> against 0.870 for chains with a homolog, a difference of -0.133 [-0.226, -0.041] that survives
> adjustment for label density, chain length and crypticity severity (+0.131 [+0.036, +0.230]).
> Against CryptoBench's 16 the homology-clean csb chains differ by only +0.102 [-0.069, +0.275],
> which is not established. So cryptic sites without a training homolog are hard after all, at
> roughly 0.64-0.74, and the claim here that 0.85 refutes a cryptic ceiling does not stand.
> Crypticity severity remains worth nothing (apo_voxels coefficient +0.0002). See
> `../phase370/RESULTS370.md`.
>
> **Correction to the correction (Phase 375).** Those flags over-called leakage: they screened against
> 7,339 pool chains where the checkpoints trained on 7,004. **73 of the 98 are leaked, not 82**, and 25
> are clean, not 16. The clean chains score **0.790, not 0.738**, the within-cohort difference is
> **-0.079 [-0.156, -0.004]** rather than -0.133, and the adjusted coefficient is **+0.071 [-0.014,
> +0.156], which does NOT survive** — so "survives adjustment" above is withdrawn. Homolog-free cryptic
> performance is **0.74-0.79 per protein, not 0.64-0.74**. This section's 0.849 was still an over-read,
> and the gap between it and the homolog-free figure is now about half what Phase 370 claimed. See
> `../phase375/RESULTS375.md` §3 and §5.

## Files

`kernel369.py` (the Kaggle script, v4), `analyse369.py`, `p369_csb98.json` (per-chain AUCs **and
per-residue probabilities** for all 98 chains), `p369_analysis.json`.

Run as the private kernel `blackpearls1/eclipse-csb98-per-chain`; 98 chains in 43 min on a T4.
v1 assumed the dataset mount path; v2 found biopython absent from Kaggle's Python 3.13 image;
v3 lost 19 chains to CUDA OOM because the four language models are reloaded per chain; v4 frees
GPU memory between chains, needed no CPU fallback, and lost none.
