# Phase 370 — What is different about CryptoBench's 16 strict cryptic chains

Phase 369 measured the gap: csb98 scores 0.849 per protein [0.814, 0.881], CryptoBench's 16 strict
cryptic chains score 0.636, difference +0.213 [+0.062, +0.368]. Both cohorts are cryptic by the
same published voxel rule and indistinguishable in severity (apo_voxels median 3.0 vs 0.0,
p = 0.231). This phase finds the cause.

**These hypotheses were generated after seeing the gap, so this is exploratory.** The homology one
is not new to the project — `phase277c_homology.json` has recorded per-chain leak flags for this
exact cohort since Phase 277, and Phases 311 and 326 used them — but the choice to test it here
was prompted by the data, and the covariates were picked the same way.

## 1. The answer: the 16 have no training homolog, and neither do the 16 clean csb chains

`phase277c_homology.json` flags each csb chain for a ≥30% identity, 80% coverage mmseqs2 hit
against anything the project has reported a number on. **82 of 98 csb chains have one. Only 16 do
not.** CryptoBench's test chains have none by construction, since CryptoBench clusters its own
splits.

| cohort | n | mean per-chain AUC |
|---|---|---|
| csb98, all | 98 | 0.8487 |
| csb98, **has a training homolog** | 82 | **0.8704** |
| csb98, **homology-clean** | 16 | **0.7376** |
| CryptoBench strict cryptic (clean by construction) | 16 | **0.6358** |

| comparison | difference | 95% CI | MW p | |
|---|---|---|---|---|
| within csb98: clean vs has-homolog | −0.1327 | [−0.2260, −0.0409] | 0.0034 | **established** |
| csb98 all vs CryptoBench strict | +0.2129 | [+0.0627, +0.3671] | 0.0118 | established |
| csb98 **clean** vs CryptoBench strict | +0.1019 | [−0.0686, +0.2752] | 0.56 | **not established** |

Homology accounts for about half the raw gap, and once it is matched the two cryptic cohorts are no
longer distinguishable. The residual +0.102 is **not** shown to be zero — at 16 against 16 the
interval is ±0.17, so this says no difference is demonstrable, not that none exists.

The properly powered statement is the within-cohort one, and it survives adjustment for everything
else measurable (98 chains, no cohort confound):

| term | coefficient | 95% CI |
|---|---|---|
| **has training homolog** | **+0.1312** | **[+0.0357, +0.2296]** |
| positive rate | +0.7227 | [−0.1161, +1.8397] |
| log(chain length) | +0.0884 | [−0.0124, +0.2134] |
| apo_voxels (crypticity severity) | +0.0002 | [−0.0026, +0.0032] |

A training homolog is worth about **+0.13 ROC-AUC** on a cryptic chain. Crypticity severity is
worth nothing: a coefficient of 0.0002 across the cryptic range.

> **Withdrawn (Phase 375).** This table's flags screened 335 pool chains the checkpoints never trained
> on. Refitting the identical model on the corrected flags — same 98 chains, same covariates, same seed,
> same 20,000 resamples, only 73 rather than 82 coded as having a homolog — gives **+0.0711 [-0.0140,
> +0.1560]**, which does **not** clear zero. So "survives adjustment for everything else measurable" and
> "worth about +0.13 ROC-AUC" are both withdrawn, and neither should be quoted forward. What survives is
> the *unadjusted* within-cohort effect, -0.079 [-0.156, -0.004] (clean 0.790 on 25 chains against 0.869
> on 73). Once label density, chain length and severity are controlled for, the effect is no longer
> demonstrable — at 25 against 73 the adjusted interval is ±0.085 wide, so this is a power statement, not
> a zero. The apo_voxels row stands unchanged at +0.0002. See `../phase375/RESULTS375.md` §5.

## 2. What is NOT the difference, though it looked promising

The cohorts really do differ on label density, and it really does not explain the gap:

| field | csb98 median [IQR] | CryptoBench-16 median [IQR] | MW p |
|---|---|---|---|
| positive rate | 0.078 [0.045–0.118] | **0.034 [0.023–0.060]** | 0.0041 |
| labelled site residues | 15 [10–19] | 10.5 [7–13] | 0.0017 |
| chain length | 188 [139–287] | 302 [160–381] | 0.051 |
| top-10 precision | 0.600 | 0.100 | 0.0075 |
| rank of best labelled residue | 0.000 | 0.063 | 0.0014 |

CryptoBench's cryptic chains are longer with smaller labelled sites, less than half the positive
rate. But matching each CryptoBench chain to its 3 nearest csb98 chains on positive rate and log
length left the gap at +0.2153 against +0.2129 unmatched — **matching removed −1% of it** — and in
a regression across both cohorts the cohort term survived at −0.196 [−0.355, −0.045] while neither
density nor length reached significance. So label density is a real difference and a false lead.

## 3. A secondary candidate, underpowered

7 of the 16 CryptoBench cryptic chains carry more than one annotated ligand site (one has 24,
another 14), where the csb benchmark annotates exactly one per chain by construction. Within the
16, multi-site chains average 0.5632 against 0.6922 for single-site ones. That is consistent with
Phase 326's finding that the model, when it misses the labelled site, is usually ranking a
different real site above it — but at 7 against 9 it is a hint, not a result, and it cannot be
matched across cohorts because the csb side has no multi-site chains to compare.

## 4. Correction to Phase 369 §6

Phase 369 §6 said "'truly cryptic sites remain hard' is not supported at 0.85 per protein on 98 of
them." **That 0.85 is substantially a leakage figure.** The homolog-free cryptic numbers are 0.738
(csb, n=16) and 0.636 (CryptoBench, n=16). Cryptic sites without a training homolog *are* hard, at
roughly 0.64–0.74, so the Phase 369 refutation of Phase 367 went too far in the other direction.

The sequence of three readings, each corrected by the next:

- **Phase 367 §6:** cryptic sites are intrinsically a ~0.65 problem needing conformational
  information. *Over-read: drawn from 16 chains with an MDE near 0.19.*
- **Phase 369 §6:** cryptic sites reach 0.85, so that ceiling is refuted. *Over-read: 84% of that
  cohort has a training homolog.*
- **Phase 370, here:** on cryptic chains, a training homolog is worth +0.13 [+0.04, +0.23]
  adjusted; crypticity severity is worth 0.000; without a homolog, cryptic performance is
  0.64–0.74 and the two cohorts are not distinguishable at n=16 each.

What survives from Phase 367 is the measurement instrument and the within-CryptoBench gradient.
What survives from Phase 369 is the per-chain data and the interval. What is new is that the axis
that matters on cryptic chains is **homology to training data, not how closed the pocket is** —
which also explains why Phase 367's pRMSD proxy and voxel severity carried no signal.

## 5. What this implies

- Reported cryptic performance should be quoted on homology-clean chains only. The headline 0.849
  on csb98 is not a cryptic-generalisation number; 0.738 on its 16 clean chains is, and it rests on
  16 chains.
- The strict-114 instrument (test16 + csb98) used across Phases 325–358 mixes 82 leaked chains with
  32 clean ones. Any conclusion drawn on it is weighted toward leaked chains and is worth
  re-checking on the clean 32.
  **Corrected, Phase 374:** this phase's flags came from `phase277c_homology.json`, screened against
7,339 pool chains where the checkpoints trained on 7,004. Re-screened, 9 of the 82 benchmark flags were
false positives and the csb98 clean group is 25 chains, not 16. The within-cohort homology effect
**halves** to -0.079 [-0.156, -0.003] and stays clear of zero; inside the CryptoBench 16 it **vanishes**
(clean 12 at 0.637 against leaked 4 at 0.632, p=0.95). Homology accounts for **28% of the cohort gap, not
52%**, and the residual is +0.153 [-0.026, +0.338]. This phase's conclusion -- the two cryptic cohorts are
not distinguishable once homology is matched -- survives, but now rests more on low power than on homology
having explained the gap. Pooled homolog-free cryptic AUC is **0.740 across 37 chains**. See
`phase374/RESULTS374.md` §5.

**Done, Phase 371:** top-3 success is 0.531 [0.344, 0.719] on the clean 32 against 0.693 on the
  114; residue AUC 0.709 against 0.828; and the model's margin over apo P2Rank falls from +0.089
  [+0.050, +0.128] to +0.015 [−0.053, +0.085], so it is not established on homology-clean cryptic
  chains. The guard and the ENM openness premise are unaffected. See `phase371/RESULTS371.md`.
- Enlarging the homology-clean cryptic set is now the binding constraint: 32 chains across both
  cohorts, with a ±0.17 interval at that size. **Phase 372 revised this down to 26**: 6 of the 16
  CryptoBench chains assumed clean by construction measure as leaked under this project's own
  mmseqs2 criterion, 4 of them against CryptoBench train itself.

## Files

`cmp370.py` (covariate comparison), `explain370.py` (matching and cross-cohort regression),
`homol370.py` (the homology split), `model370.py` (adjusted within-cohort model). Results:
`p370_cmp.json`, `p370_explain.json`, `p370_homology.json`, `p370_model.json`.
