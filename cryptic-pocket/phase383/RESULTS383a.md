# Phase 383a results — the elastic network cannot reach the open state at the site

Pre-registered in `prereg383a.md`. Local, CPU only, no GPU, no training, no model run. The measurement is
geometry: the apo->holo displacement of each strictly cryptic CryptoBench test chain against the conformers
Phase 350's elastic network would generate.

## Gates

```
GATE A PASSED -- the apo parse reproduces the Phase 327 records (15 chains)
GATE B PASSED -- n, n_map, rmsd_all, rmsd_site against Phase 384's stored rows
GATE C PASSED -- median rho(MSF, burial) -0.825 <= -0.30
GATE D PASSED -- every random draw matches the mode amplitudes
GATE E PASSED -- softest mode at 1.5 A, every mode at its equal-energy amplitude
GATES ALL PASSED
degenerate spectrum, skipped (Phase 350's own guard): ['2rfj_B']
```

GATE B is the load-bearing one: `n`, `n_map`, `rmsd_all` and `rmsd_site` reproduce Phase 384's stored
`cryptic16_rows` to 1e-6 through an independently written fetch, parse, alignment and Kabsch path. The
geometry measured here is therefore the same geometry Phase 312 used for its oracle, not a re-derivation that
might differ. It also establishes, as a by-product, that the Phase 327 records' `y` equals Phase 312's
`y_main` on these chains, since `rmsd_site` is computed from it and reproduces.

`2rfj_B` is skipped by Phase 350's own non-positive-eigenvalue guard. `p350_feats.log` already records it as
one of five degenerate chains, so this is the published behaviour, not a new exclusion. It is one of the four
leaked chains and is absent from the primary population either way.

## The readout

Medians, with `frac` the fractional reduction of the site RMSD toward holo, `1 - rmsd_site/rmsd_site(apo)`:

| population | n | site RMSD | best of 20 | ceiling | frac best | frac rand | **margin** | frac ceiling |
|---|---|---|---|---|---|---|---|---|
| **clean12** | 12 | 2.06 A | 1.94 A | 2.00 A | +0.0640 | +0.0359 | **+0.0282** | +0.0464 |
| cryptic16 | 15 | 2.08 A | 1.83 A | 1.81 A | +0.0645 | +0.0349 | +0.0295 | +0.0648 |

Cumulative overlap of the displacement with the ten softest modes, against the matched-random null:

| | clean12 median | null | ratio | above null | Wilcoxon |
|---|---|---|---|---|---|
| whole chain | 0.493 | 0.106 | 4.67x | 11/12 | p = 0.0010 |
| **site only** | 1.000 | 0.539 | **1.85x** | 11/12 | p = 0.0034 |

A restricted set of eigenvectors is no longer orthogonal, so a site-restricted cumulative overlap can exceed
1. That is why the null matters: the ratio to the null, not the value, is the readable quantity.

Per chain, `clean12`:

```
chain       n site | rm_all rm_sit   best   ceil | fr_best fr_rand  margin |   cumA   cumS
2w8n_A    480   10 |   1.11   3.12   3.10   3.11 |  +0.008  +0.028  -0.020 |  0.077  0.285
3jzg_A    359   12 |   0.71   0.43   0.29   0.34 |  +0.324  +0.000  +0.324 |  0.762  1.206
3ly8_A    323    5 |   1.25   3.56   3.33   3.24 |  +0.064  +0.075  -0.012 |  0.547  1.251
3nx1_B    165   10 |   0.99   2.25   2.04   2.19 |  +0.092  +0.035  +0.057 |  0.291  0.926
3pbf_A    145    6 |   0.80   1.88   1.83   1.81 |  +0.026  +0.072  -0.046 |  0.317  1.212
5b0e_B    104   12 |   2.35   2.70   2.64   2.61 |  +0.024  +0.037  -0.013 |  0.363  0.548
5e0v_A    249   15 |   1.09   1.76   1.52   1.63 |  +0.136  +0.019  +0.117 |  0.544  1.073
5tvi_V     90   16 |   1.56   2.62   2.49   2.47 |  +0.048  +0.055  -0.007 |  0.324  0.715
5yj2_C    302    7 |   0.30   0.22   0.22   0.21 |  +0.000  +0.000  +0.000 |  0.506  0.770
6tx0_B    479    4 |   0.60   3.34   2.86   2.58 |  +0.143  +0.093  +0.049 |  0.671  1.641
7o1i_A    726    3 |   0.66   1.45   1.14   1.53 |  +0.214  +0.186  +0.028 |  0.537  1.284
7x0f_A    446   13 |   0.53   1.18   1.11   1.04 |  +0.064  +0.023  +0.041 |  0.480  0.847
```

## Verdict against the pre-registered rule

`prereg383a.md` section 5: margin `>= 0.25` proceeds, `<= 0.10` closes.

```
DECISION (prereg383a section 5, on clean12): margin +0.0282 -> CLOSED
```

The margin is a tenth of the lower bound. The subspace ceiling is +0.0464 and **exceeds 0.25 on none of the
twelve chains**; the best generated conformer exceeds it on one, `3jzg_A`, whose site moves 0.43 A between apo
and holo and therefore has almost nothing to recover. The ceiling bounds any sampling scheme built on these
modes at any N and any amplitude, because it is the best least-squares fit of the true displacement inside the
ten-mode subspace with unconstrained coefficients. So the finding is not about this conformer set. It is
about the subspace.

## The predictions

- **Z1 HELD.** Whole-chain cumulative overlap 0.493 against a null of 0.106, above the null on 11 of 12,
  p = 0.0010. The instrument behaves: soft modes do capture global conformational change. The fixed-frame
  least-squares fit reduces **global** CA RMSD on **12 of 12** chains, median +0.094 A.
- **Z2 HELD.** The site-restricted overlap ratio is 1.85x against the whole chain's 4.67x. Restricted to the
  residues that matter, the modes fall most of the way back to noise.
- **Z3 HELD, more strongly than predicted.** The prediction was "less than half" of the site displacement. The
  best of twenty conformers recovers **6.4%**, of which a matched-random deformation already supplies 3.6%.
- **Z4 HELD.** The unconstrained subspace fit leaves a median residual site RMSD of **2.00 A** against the
  apo's 2.06 A.

## Post-hoc, declared

Section 5 fixes the margin as a difference of medians, and that is what the decision above uses. The paired
median of the per-chain differences is **+0.0141, positive on 6 of 12 chains, Wilcoxon p = 0.1549** — so the
mode conformers are not distinguishable from matched-random deformations at the site at all. Both statistics
give CLOSED; the paired one gives it more emphatically. This is the Phase 417 lesson applied in the same
direction: a difference of medians is weaker than the paired test on the same chains.

## A defect in version 1, and the diagnostic that caught it

Version 1 compared eigenvectors in the apo frame against a displacement measured in the holo frame. Kabsch
gives `apo @ R.T + t ~ holo`, so a mode displacement `d` becomes `d @ R.T` after superposition and the fit must
run against `Dholo @ R`. The error moved the overlaps (whole-chain median 0.368 -> 0.493) and the ceiling
(-0.0116 -> +0.0464).

It was caught by a diagnostic, not by inspection: **the subspace fit reduced global RMSD on only 6 of 12
chains before the fix and on 12 of 12 after**. A least-squares fit that fails to reduce the quantity it
minimises is not a finding about proteins, so the frame was wrong. The best-conformer and matched-random
figures use `fit_site`, which re-superposes each deformed structure, and were never affected: the
pre-registered decision statistic is identical in both versions to three decimals (+0.0252 then +0.0282, the
difference coming from the control's own re-draw, not from the frame).

Version 1's artefact is preserved at
`/private/tmp/claude-502/s/015024508289/scratchpad/p383a_reach_v1_frameerror.json`.

Version 1 also omitted the overlap half of the control that section 1.7 asks for, supplying only the RMSD
half, so the overlap numbers had no reference until it was added. Same class of omission as Phase 410's G5 and
Phase 416's X5.

## What this closes, and what it does not

**Closed:** the conformer route as `scope383.md` describes it, for any scheme built on this elastic network.
The scope's §2 already recorded two discounts — the ceiling is detection AUC rather than top-3, and ENM
conformers approximate the holo endpoint badly. This stage measures the second discount directly and finds it
larger than the scope assumed: the generator recovers 6% of the site displacement where matched noise recovers
4%, and its subspace cannot exceed 25% on any chain in the population.

**Not closed, and not touched:** a generator that can move side chains. `prereg350.md` named the mechanism —
"sidechains do not rearrange and bond lengths are not preserved" — and this stage confirms it is the binding
constraint rather than a caveat. MD, BioEmu or AF2 subsampling are different generators and this result says
nothing about them, except that whatever they produce still faces Phase 384's +0.0366 [-0.0188, +0.0959]
detection ceiling and Phase 341's +0.000 conversion to top-3.

**Therefore the training-augmentation arm is not run**, as `scope383.md` §6 recommends, and the cheap
test-time arm (b) with control (c) is **not** authorised either: section 5's rule declines it, and the reason
it declines it is that the conformers the arm would score do not reach the state it would score them for.
