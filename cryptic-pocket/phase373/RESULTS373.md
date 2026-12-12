# Phase 373 — the test-other instrument survives the homology screen; the cryptic penalty is larger than published

Pre-registered in `prereg373.md`, committed before any clean-group number was computed. Re-check only:
nothing was fitted and no model was re-run. All numbers from `p373_recheck.json`.

## 1. The split

Phase 372's measured mmseqs2 flags cover all 166 chains of the `test other` group with no misses:
**123 clean, 43 leaked.** Of the 43, 14 have a CryptoBench-**train** witness and 29 rest on a POOL
witness alone.

## 2. Every published conclusion holds on the clean 123

| conclusion | published, 166 | **clean 123** | leaked 43 | clean − leaked | verdict |
|---|---|---|---|---|---|
| T1 top-3 success, DCC ≤ 8 Å | 0.777 [0.711, 0.837] | **0.781** [0.707, 0.854] | 0.767 | +0.013 [−0.129, +0.160] | not established |
| T2 top-1 success | 0.572 | **0.569** [0.480, 0.659] | 0.581 | −0.012 [−0.179, +0.159] | not established |
| T4 residue AUC | 0.894 | **0.884** [0.851, 0.914] | 0.924 | −0.040 [−0.084, +0.004] | survives |
| T5 AUC − apo P2Rank, paired | +0.098 | **+0.086** [+0.059, +0.111] | +0.131 | −0.046 [−0.086, −0.007] | differs; clean level inside the published interval |
| T6 hit@20 | 0.861 | 0.870 [0.805, 0.927] | 0.837 | +0.033 [−0.086, +0.158] | not established |
| T7 top-20 residue precision | 0.433 | 0.424 [0.376, 0.471] | 0.462 | −0.038 [−0.139, +0.061] | survives |
| T8 share far | 0.133 | 0.122 [0.065, 0.179] | 0.163 | −0.041 [−0.166, +0.078] | not established |
| T8 pool ceiling (hit-or-near) | 0.868 | 0.878 [0.821, 0.935] | 0.837 | +0.041 [−0.078, +0.166] | not established |

> **Correction (Phase 379).** "T8 pool ceiling (hit-or-near)" is a **re-centring** ceiling. All three
> Phase 335 classes are defined on the top 3 pockets, so hit-or-near bounds what moving a reported centre
> could reach, not what the candidate pool contains. Phase 379 measures the pool ceiling directly: on the
> clean test-other 144 it is 0.792, against success@3 of 0.785. The row stands under the corrected name.

> **Correction (Phase 383).** Where this file calls the Phase 350 elastic-network correlation a "premise" that holds, that is wrong. The quantity is Phase 350's **gate 0a**, the check that the Hessian is built correctly, which `prereg350.md` states is "a check on the code and not on the hypothesis". Phase 350 tested the hypothesis, all three stage-0 gates passed, and the kill criterion fired: every openability arm lost to the shipped rule (`omax` 0.549, `hinge` 0.563, `pxo` 0.667 against `base` 0.687) and the combinations were anti-additive. The correlation surviving the homology screen means the instrument still works, not that the route is open. See `phase383/scope383.md` section 0.

| T3 Phase 327 guard | holds | **holds** | holds | — | holds in every group |
| T9 median ENM rho | −0.796 | **−0.790** [−0.808, −0.768] | −0.798 | +0.008 [−0.016, +0.045] | survives |

Raw counts: 96 of 123 clean chains succeed at top-3, against 129 of 166 published and 33 of 43 leaked.

**This is the opposite of what Phase 371 found on the strict 114.** There, removing the leaked chains
moved top-3 success from 0.693 to 0.531 and residue AUC from 0.828 to 0.700. Here the same screen moves
top-3 success from 0.777 to 0.781 and AUC from 0.894 to 0.884. The general-difficulty instrument is
robust to the thing that hollowed out the cryptic one.

The clean and leaked halves also **match on the covariates that explained a cohort gap in Phase 370** —
chain length +7.3 [−33, +47], labelled site size −0.6 [−3.5, +2.1], positive rate +0.0001 [−0.013,
+0.012] — so the near-null differences are not a covariate artifact pushing in the opposite direction.

## 3. The one real shift: the margin over P2Rank narrows but stays positive

T5 is the only conclusion whose difference interval excludes zero on a performance quantity. The model's
paired advantage over apo P2Rank is +0.131 AUC on leaked chains and **+0.086 [+0.059, +0.111]** on clean
ones. Homology is worth about 4.6 points of that margin.

What matters is that it stays **clearly positive**. Set against the cryptic side:

| | margin over apo P2Rank |
|---|---|
| test other, clean 123 | **+0.086 [+0.059, +0.111]** — clear of zero |
| strict, clean 26 (Phase 372) | **+0.002 [−0.074, +0.079]** — not distinguishable from P2Rank |

So with no training homolog the model still beats a geometry baseline on general sites, and does not on
cryptic ones. That is a sharper statement of the project's actual position than either phase alone.

**One label in the table is an artifact and should not be read as a finding.** Mean top-3 pocket size
comes out "leakage-driven" (clean 9.68 vs leaked 11.04), but only because the clean level, 9.6816, falls
0.0011 below the published interval's lower bound of 9.6827. The verdict rule is knife-edge there. Pocket
size is a guard input rather than a performance claim, smaller is the favourable direction, and the guard
holds in all three groups.

## 4. T10 — the cryptic penalty is bigger than the repo says, not smaller

> **Overstated, corrected in Phase 374.** On flags screened against the 7,004-chain pool the checkpoints
> actually trained on, the clean groups are 144 and 37 rather than 123 and 26, and the top-3 gap is
> **+0.163 [+0.0002, +0.333]** rather than +0.281 -- clearing zero by two ten-thousandths, which is no
> margin at all. The residue AUC gap holds at **+0.138 [+0.063, +0.217]**. The margin-over-P2Rank gap
> **stops clearing zero**: +0.030 [-0.043, +0.102]. The direction of this section stands -- the penalty is
> larger than the published +0.084 -- but read it as +0.163 and knife-edge. See `phase374/RESULTS374.md` §4.

Phases 360 and 361 treat the strict-vs-test-other gap as a fact about crypticity. Phase 370 showed one
cohort gap to be homology in disguise, so this was the live worry. **It is the reverse: homology was
masking the penalty.** With both sides screened the same way — clean 123 against Phase 372's clean 26:

| | published, 166 vs 114 | **clean 123 vs clean 26** |
|---|---|---|
| top-3 success | +0.084 [−0.023, +0.190], **not established** | **+0.281 [+0.080, +0.483]**, survives |
| top-1 success | +0.072 [−0.048, +0.191] | +0.146 [−0.065, +0.351], not established |
| residue AUC | +0.066 [+0.022, +0.111] | **+0.184 [+0.090, +0.282]**, survives |
| margin over P2Rank | — | +0.083 [+0.002, +0.162], survives |
| top-20 residue precision | — | +0.164 [+0.051, +0.270], survives |
| share far | — | −0.224 [−0.419, −0.038], survives |

As published, the headline cryptic penalty at top-3 **was not statistically established at all** —
+0.084 with an interval straddling zero. Screened, it is +0.281 and clear of zero. The leaked chains in
the strict group were carrying it, because 82 of 114 there are leaked against 43 of 166 here, so the
published comparison was between a heavily leaked group and a lightly leaked one.

This is a point for Phase 367's original reading and against my Phase 369 refutation of it. The sequence
now runs: Phase 367 said cryptic sites are intrinsically hard; Phase 369 said they reach 0.85 and refuted
it; Phase 370 showed 84% of that cohort was leaked; Phases 371–372 put homolog-free cryptic performance at
0.500 top-3 and 0.700 AUC; and Phase 373 shows the cryptic-minus-general gap is +0.28 at top-3 rather
than the +0.08 the repo reports. **Phase 367 was closer to right than any of the three phases that
corrected it.**

## 5. Phases 360 and 361 are confirmed, not corrected

Those phases argue that a method scored on all 182 CryptoBench test chains must be compared against *test
other*, 0.572 / 0.777, and that Phase 360's reimplementation passed validation only by matching the wrong
subgroup. On the clean 123 that bar is 0.569 / 0.781 — **within a fifth of a point of the figures they
used.** The comparator argument survives its own homology screen, and the bar it set does not move.

## 6. A reporting error of mine in Phase 371, corrected

Phase 371's T8/C8 row called the hit-or-near share the "oracle top-3", and my note there claimed
`near_recovered` "is 1.0 by the construction of that class". That is true of my definition and misleading
about Phase 335's. Phase 335 **measured** `near_recovered` — the share of the near set an oracle can
actually bring under 8 Å — at 0.737 on strict and 0.933 on test other, and its published oracle is
hit + near_recovered x near: 0.816 on strict, 0.861 on test other, both *below* hit-or-near.

So Phase 371's clean-32 figure of 0.656 is a **pool ceiling**, not Phase 335's oracle. Like for like it
belongs against 0.860 (the 114's pool ceiling), not against 0.816. `near_recovered` is not stored per
chain, so the clean subsets' true oracle cannot be measured here. Carrying each group's published
recovery rate across gives ≈0.613 on the clean 26 and ≈0.872 on the clean 123 — an estimate under an
assumption, not a measurement, and labelled as such in the JSON. The direction of Phase 371's §5
conclusion is unaffected: the clean cryptic ceiling, by either definition, sits below the 0.693 that was
measured on the mixed 114. I have amended `scope335.md` and `RESULTS371.md` rather than leave the
ambiguity standing.

## 7. Limits

- **The 43 is the limiting group,** not the 123. The clean level is pinned to about ±0.07; a difference
  needs about ±0.14 to show. Every "not established" above means underpowered.
- **29 of the 43 leaked chains rest on a POOL witness alone,** and the pool screened here is 7,339 chains
  while `phase266b-pretrain-3b-clean.log` records training on 7,004. Up to 335 chains' worth of flags may
  be false positives, which would put clean chains in the leaked group and *dilute* it — so the measured
  homology effects here are conservative. Settling it needs the Phase 251/266 list that defines the 7,004.
- **This says nothing about external methods' own leakage.** The screen is against *this* project's
  training side. A method trained on other PDB data has its own, unmeasured, exposure, so the clean 123
  is the right bar only against methods screened the same way.
- **T10's gap rests on 26 chains on the cryptic side.** The gap is established, but its size is not: the
  top-3 interval runs from +0.08 to +0.48.
- Phase 342's retrieval-alone AUC (0.806 test other, 0.717 strict) is the most homology-dependent number
  in the repo, since it *is* a homology lookup, but only aggregates were kept — not splittable here.
- The 760 CV chains are CryptoBench train and leaked against the fine-tuning set by definition; only a
  pool-only screen would mean anything there, and that is a separate question.

## 8. Where this leaves the project

Three instruments, all screened the same way:

| instrument | n | leaked | clean n | clean top-3 |
|---|---|---|---|---|
| test other | 166 | 43 (26%) | 123 | 0.781 [0.707, 0.854] |
| strict cryptic | 114 | 88 (77%) | 26 | 0.500 [0.308, 0.692] |

> **Corrected (Phase 374).** Both rows rest on flags screened against 335 chains no checkpoint trained
> on. Corrected: test other 22 leaked (13%), clean 144, **0.785 [0.715, 0.847]**; strict cryptic 77 leaked
> (68%), clean 37, **0.622 [0.459, 0.784]**. This instrument survives the correction as it survived the
> screen; the cryptic row moves up by 0.12.

The general-difficulty number is real and well determined. The cryptic number is 0.500 on 26 chains, and
**enlarging the homology-clean cryptic set remains the binding constraint** — unchanged by this phase,
which added 123 chains of clean *general* evidence and not one clean cryptic chain.
