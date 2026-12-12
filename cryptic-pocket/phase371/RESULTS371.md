# Phase 371: the strict-114 conclusions re-checked on the homology-clean 32

Pre-registered in `prereg371.md` before any clean/leaked number was computed. Phase 370 found that
82 of the 114 chains in the project's primary cryptic instrument carry a >=30% identity training
homolog, and that having one is worth about +0.13 residue AUC. This phase re-reports the
strict-114 numbers on the 32 chains that do not.

## 1. The split

| group | n | composition |
|---|---|---|
| clean | 32 | 16 benchmark chains with `csb_leak == False`, plus all 16 CryptoBench strict cryptic test chains |
| leaked | 82 | benchmark chains with a >=30% identity / 80% coverage homolog in CryptoBench train or the pretraining pool |

The 16 CryptoBench chains are clean **by construction, not by measurement**: CryptoBench clusters
its own train split against test at 30% identity, and the checkpoints the deployed model loads
(`pretrain266_full_seed{s}.pt`) come from the Phase 266a pool, built by dropping every pool chain
homologous to a CryptoBench val/test chain. mmseqs2 was never run on those 16 against the pool, so
this is an argument from how the pool was made. It is the one assumption the phase does not test.

> **Correction (Phase 372).** That measurement has now been made and the assumption is wrong for
> **6 of the 16** (`1bzj_A`, `2rfj_B`, `2w8n_A`, `5tvi_V`, `6n5j_B`, `7f2m_B`), four of them
> homologous to CryptoBench *train* chains. The clean group is **26**, not 32. Every verdict in this
> phase is unchanged and every number moves slightly further against the model: top-3 success 0.500
> [0.308, 0.692], residue AUC 0.700, margin over apo P2Rank +0.002 [−0.074, +0.079]. The §4 confound
> control is untouched, since it uses no CryptoBench chain. See `phase372/RESULTS372.md`, and
> `phase372/p372_recheck_measured.json` for every number recomputed.

**Power, stated in the prereg before the numbers:** at n = 32 the minimum detectable difference is
about ±0.18. Nothing here refutes a conclusion. "Not established" means the interval is too wide,
not that the two groups are alike.

> **Corrected (Phase 374).** The pool both this phase's flags and Phase 372's were screened against,
> 7,339 chains, included 335 chains that Phase 251 had already removed and that no checkpoint trained on.
> Re-screened against the 7,004 the training log records, **23 of 49 CryptoBench flags and 9 of 82
> benchmark flags were false positives**, so the clean group is **37 chains, not 32 or 26**. The headline
> becomes **top-3 success 0.622 [0.459, 0.784]**, residue AUC **0.753**, margin over apo P2Rank **+0.060
> [-0.006, +0.128]**. The clean-minus-leaked difference at top-3, reported below as -0.225 and in Phase
> 372 as -0.250, is **-0.106 [-0.292, +0.080] and no longer clears zero**: top-3 success is not shown to
> be leakage-driven. The residue-level effects do survive. See `phase374/RESULTS374.md` §3.

## 2. The headline instrument

| conclusion | strict 114 | clean 32 | leaked 82 | clean − leaked | verdict |
|---|---|---|---|---|---|
| **top-3 success, DCC ≤ 8 Å** | **0.693** [0.605, 0.781] | **0.531** [0.344, 0.719] | 0.756 | **−0.225** [−0.423, −0.027] | leakage-driven |
| top-1 success | 0.500 [0.412, 0.597] | 0.438 [0.281, 0.625] | 0.524 | −0.087 [−0.285, +0.118] | not established |
| mean top-3 pocket size | 10.32 [9.80, 10.88] | 10.27 [9.13, 11.69] | 10.34 | −0.07 [−1.35, +1.46] | not established |
| top-3 site precision | 0.342 [0.300, 0.382] | 0.246 [0.172, 0.322] | 0.377 | −0.131 [−0.219, −0.043] | leakage-driven |
| top-20 residue precision | 0.396 [0.345, 0.446] | 0.277 [0.188, 0.373] | 0.442 | −0.166 [−0.272, −0.055] | leakage-driven |

The Phase 327 guard (mean top-3 pocket ≤ 25 residues, top-3 site precision ≥ 0.8 × p20) **holds in
all three groups**. Pocket size does not change; what changes is how often the right pocket is
there and how pure it is.

**The project's primary number is 0.531 on homology-clean cryptic chains, not 0.693.** Against the
0.80 goal the gap is 0.27, not 0.11, and the clean interval's upper edge (0.719) sits below the
goal.

## 3. The residue instrument

| conclusion | strict 114 | clean 32 | leaked 82 | clean − leaked | verdict |
|---|---|---|---|---|---|
| residue AUC | 0.828 [0.790, 0.864] | 0.709 [0.621, 0.794] | 0.875 | −0.165 [−0.258, −0.074] | leakage-driven |
| apo P2Rank residue AUC | 0.740 [0.708, 0.770] | 0.694 [0.634, 0.752] | 0.758 | −0.063 [−0.132, +0.006] | survives |
| **AUC − P2Rank, paired** | **+0.089** [+0.050, +0.128] | **+0.015** [−0.053, +0.085] | +0.117 | −0.102 [−0.185, −0.019] | leakage-driven |
| hit@20 | 0.860 [0.789, 0.921] | 0.688 [0.531, 0.844] | 0.927 | −0.239 [−0.413, −0.071] | leakage-driven |

The model's residue AUC falls by 0.165 on clean chains. **Apo P2Rank's falls by 0.063, and its
interval contains 0** — the baseline barely notices the homology split, because P2Rank is a
geometric detector with no training set here. So the model's margin over the baseline, +0.089 on
the strict 114, is **+0.015 [−0.053, +0.085] on the clean 32**: on homology-clean cryptic chains
the model is not shown to beat apo P2Rank at ranking residues.

## 4. The confound control

The clean 32 is half CryptoBench, a cohort Phase 370 showed differs in annotation convention
(longer chains, half the positive rate, smaller sites). Holding the cohort fixed — the 16 clean
benchmark chains against the 82 leaked ones, same annotation convention, same source:

| quantity | clean 16 | leaked 82 | difference | verdict |
|---|---|---|---|---|
| residue AUC | 0.760 [0.679, 0.837] | 0.875 | −0.115 [−0.203, −0.031] | leakage-driven |
| AUC − P2Rank, paired | **−0.021** [−0.084, +0.045] | +0.117 | −0.138 [−0.217, −0.059] | leakage-driven |
| top-3 success | 0.563 [0.313, 0.813] | 0.756 | −0.194 [−0.456, +0.055] | not established |
| top-1 success | 0.438 [0.188, 0.688] | 0.524 | −0.087 [−0.348, +0.175] | not established |
| hit@20 | 0.875 [0.688, 1.000] | 0.927 | −0.052 [−0.239, +0.098] | not established |
| top-20 residue precision | 0.309 [0.188, 0.441] | 0.442 | −0.133 [−0.268, +0.010] | not established |
| share far | 0.188 [0.000, 0.375] | 0.061 | +0.127 [−0.049, +0.338] | not established |
| oracle top-3 | 0.813 [0.625, 1.000] | 0.939 | −0.127 [−0.338, +0.049] | not established |

Two readings of this, and both belong in the record:

* **The two AUC results are not a cohort artefact.** Within one cohort the AUC drop survives
  (−0.115 [−0.203, −0.031]) and the margin over P2Rank goes slightly *negative*, −0.021
  [−0.084, +0.045], with the difference at −0.138 [−0.217, −0.059]. This is the firmest result in
  the phase.
* **The top-3 success drop is not separable from the cohort at this size.** The point estimate is
  almost unchanged (−0.194 against −0.225) but at 16 against 82 the interval straddles 0. The
  pooled significance in §2 leans on combining the two clean halves, and the honest statement is
  that the *direction* is consistent and the *level* is supported — the two clean halves agree,
  0.500 (CryptoBench 16) and 0.563 (benchmark 16) — while the pooled test is the one that reaches
  significance. Read §2's verdict as "the strict-114 figure does not describe clean chains", which
  the level estimates support, rather than as a demonstration that leakage alone caused it.

## 5. Phase 335's headroom, and where the pool fails

| class | strict 114 | clean 32 | leaked 82 | clean − leaked | verdict |
|---|---|---|---|---|---|
| hit (site in a top-3 pocket) | 0.693 | 0.531 | 0.756 | −0.225 [−0.423, −0.027] | differs |
| near (in the pool, not in the top 3) | 0.167 | 0.125 | 0.183 | −0.058 [−0.194, +0.090] | not established |
| **far (not in the pool at all)** | **0.140** | **0.344** | 0.061 | **+0.283** [+0.114, +0.458] | differs |
| oracle top-3 (pool ceiling) | 0.860 [0.789, 0.921] | 0.656 [0.500, 0.813] | 0.939 | −0.283 [−0.458, −0.114] | differs |
| oracle gain over top-3 | 0.167 | 0.125 | 0.183 | −0.058 [−0.194, +0.090] | not established |

> **Correction (Phase 379).** Two labels in the table above are wrong, and they are mine. `precheck335.py`
> defines all three classes **on the top 3 pockets**, so "far (not in the pool at all)" is really *not
> reached by the top 3*, and "pool ceiling" is really a **re-centring** ceiling — the share a rule that
> moved the reported centre could reach. The pool's own ceiling was never measured here. Phase 379
> measures it: on the clean 37 a pocket centre within 8 A exists anywhere in the pool for **0.622** of
> chains, exactly the published success@3, so the pool is already fully exploited by the ranking and the
> true re-ranking headroom is **zero**. The numbers in the table are unchanged and so are its verdicts;
> what they are called is not.


>
> **Correction (Phase 373).** The "oracle top-3" row here, and the `near_recovered` note in
> `recheck371.py`, are the **pool ceiling**: hit-or-near. Phase 335's published oracle is lower — it
> applies a `near_recovered` that Phase 335 *measured* at 0.737 on strict (0.933 on test other), giving
> 0.816 on the 114. That rate is not stored per chain, so the clean subsets' true oracle cannot be
> measured from local data; carrying the published rate across gives about 0.613 on the clean 26. Both
> columns above are the same definition, so the comparison and the conclusion below stand; what was wrong
> was my note claiming `near_recovered` is 1.0 by construction, which is true only of the hit-or-near
> definition and not of Phase 335's. See `phase373/RESULTS373.md` §6.

"hit" is by definition the same event as top-3 success, so that row is not independent evidence.
"Differs" here replaces the prereg's "leakage-driven" label where the sign makes that wording
wrong: more clean chains are *far*, which is worse, not leakage-driven performance.

This changes the shape of the Phase 335 conclusion. Phase 335 read the strict-114 figures as a
ranking problem: the pool contains the site for 86% of chains and only ranking loses the other
13 points, so perfect selection inside the pool would reach 0.816. **On clean chains the pool
contains the site for 66%, and a third of chains are failures of detection, not of ranking.** The
oracle ceiling on clean chains, 0.656, is *below* the strict-114 measured number of 0.693. The
headroom that Phases 335–338 and 350 spent their effort on — better ranking inside the pool — is
+0.125 on clean chains, and the larger loss is a pool that never proposes the site.

## 6. Two things that survive untouched

* **The ENM openness premise (Phase 350 gate 0a).** Median rho between the openness coordinate and
  the model's probability is −0.831 [−0.847, −0.810] on the strict 114 and −0.825 [−0.844, −0.777]
  on the clean 32, difference +0.007 [−0.026, +0.061]. The anti-correlation holds in every group.
  One chain, `2rfj_B`, has no rho and is excluded (113 of 114 scored).
* **Mean site P2Rank probability**, 0.130 → 0.090, difference −0.056 [−0.110, +0.003]. Survives.

## 7. A factual correction to Phase 337's scope

`phase337/scope337.md` records, as the honest weakness of its stage 1, that "strict crypticity in
this project is *defined* by apo P2Rank probability at the site, mean below the Phase 327b threshold
0.06255. The strict 114 are therefore selected to be exactly where apo P2Rank is unconfident."

That is true of the 16 CryptoBench chains and not of the other 98:

| group | n | mean site P2Rank | median | share below 0.06255 |
|---|---|---|---|---|
| strict 114 | 114 | 0.130 | 0.063 | 0.491 |
| CryptoBench 16 | 16 | 0.072 | 0.042 | 0.688 |
| benchmark 98 | 98 | 0.140 | 0.070 | 0.459 |

0.06255 is the Youden cut of Phase 327b's *openness flag*, not a selection rule, and 86% of the
strict 114 are the benchmark's own voxel-labelled cryptic chains, selected on apo and holo cavity
voxels with no reference to P2Rank. Fewer than half of the strict 114 sit below the cut. The
circularity Phase 337 declared against itself was therefore smaller than it thought — which makes
its stage-1 result a fairer measurement than it claimed, and makes §3's P2Rank comparison harder to
dismiss as selection.

## 8. Out of scope, and why

The roughly twenty arms refuted across Phases 331–358 were scored off this machine and only their
aggregates were kept, so they cannot be re-run per chain here. Two notes on them:

* They are relative comparisons against a base measured on the same chains, so the *rankings* are
  unlikely to flip. What this phase changes is the **bar**: those arms were judged against 0.693,
  and the clean-chain base is 0.531.
* Phase 347's open/closed instrument is its own 65-chain population and shares no chain with the
  strict 114, so it is not re-checkable here. Phase 340's strict arm is the 16 CryptoBench chains
  only, which were already all clean — that conclusion needs no re-check.

Re-running the refuted arms on the clean 32 is the follow-up this phase does not do.

## 9. What this means

1. **The project's primary cryptic number is 0.531 [0.344, 0.719] top-3 success, not 0.693.** The
   0.80 goal is 0.27 away and outside the clean interval.

   **Retracted, Phase 374.** This was wrong, and wrong in the direction that flattered the finding. On
   flags screened against the pool the training log records it is **0.622 [0.459, 0.784]** on 37 chains,
   and the published 0.693 sits inside that interval. The 0.80 goal is 0.18 away.
2. **The model is not shown to beat apo P2Rank on homology-clean cryptic chains** at ranking
   residues: +0.015 [−0.053, +0.085] pooled, −0.021 [−0.084, +0.045] within the benchmark cohort.
   The baseline is nearly homology-insensitive and the model is not, which is why the margin is a
   leakage artefact rather than a modelling result.
3. **The failure mode changes.** On leaked chains 94% of sites are somewhere in the candidate pool
   and the problem is ranking. On clean chains 34% of sites are not in the pool at all, and the
   pool ceiling, 0.656, is below the number the project has been reporting.
4. The guard, the pocket geometry and the ENM openness premise are unaffected.
5. Everything here rests on 32 chains, 16 of them clean by an argument about how the pretraining
   pool was built rather than by measurement. Enlarging the homology-clean cryptic set, and running
   mmseqs2 on the CryptoBench 16 against the Phase 266a pool to replace that argument with a
   number, are the two cheapest things that would make this phase firmer.

   **Done, Phase 372:** the mmseqs2 run refuted the construction argument for 6 of the 16, so this
   rests on 26 chains, and the headline is 0.500 [0.308, 0.692]. It also found that 49 of the 182
   CryptoBench test chains (27%) are leaked under the project's own criterion, which puts the
   "test other" and 760-chain CV instruments of Phases 325-358 in the same position this phase put
   the strict 114. Enlarging the homology-clean cryptic set remains open and is now the only one of
   the two left.

   **Done, Phase 373** for the "test other" instrument: 43 of its 166 chains are leaked, but unlike
   here the screen barely moves it — top-3 success 0.777 to 0.781 [0.707, 0.854], residue AUC 0.894 to
   0.884, the guard and the ENM premise intact, and the clean and leaked halves matched on the Phase 370
   covariates. The margin over apo P2Rank is the one real shift, +0.131 leaked to +0.086 [+0.059,
   +0.111] clean, and it stays clear of zero there while it does not here. Phase 373 also found, with
   both sides screened, that the cryptic-minus-general gap is **larger** than the repo reports: +0.281
   [+0.080, +0.483] at top-3 against a published +0.084 that never cleared zero.

## Files

`prereg371.md` (pre-registration), `recheck371.py` (the re-check), `p371_recheck.json` (all
estimates, intervals and the chain lists for both groups).
