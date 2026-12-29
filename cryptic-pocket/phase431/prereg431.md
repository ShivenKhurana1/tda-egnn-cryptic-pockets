# Phase 431 pre-registration — what separates the 14 clean-37 misses from the 23 hits

Written before any figure in this phase is computed. Zero GPU, zero network: everything here
comes from `p327_records.pkl` and `phase300/crypticity_counts.json`, both already on disk.

## 0. Why this phase and not another training run

Four phases have now shown that adding candidate-pool coverage does not convert on cryptic
chains (409/413 ranking at high K; 428 fpocket's own pool; 430 a measurably better residue
map; 429 a perfect conformer). Every one of those acted on a *stage*. None asked the prior
question: **what is different about the chains we miss?**

The deliverable is `p`, a per-residue probability, and every downstream stage is a monotone
function of it. So a path to 0.80 on the clean 37 (23/37 now, 30/37 needed, seven chains)
must change `p` on cryptic chains. Before spending GPU on a way of changing it, this phase
asks whether the misses share any property computable from the apo input alone. If one does,
it names a modelling target. If none does, the deficit is not a feature the model is failing
to exploit, and the remaining levers are the training distribution and new data.

## 1. Population

The **clean 37**: `group == "strict" and clean`. Hit/miss by the adopted configuration
`("grow", K=30, d=12.0, min_size=3)`, depth 3, summed residue probability, untruncated —
`hit3(judge(r, pockets(...)))`, the same call Phase 419's reference row was built from.
Expected split 23 hit / 14 miss; **GATE A** asserts exactly that against the stored
reference `clean37.s3`.

Secondary population: the **CV 760** (`group == "cv"`), where n is large enough to resolve a
small effect, used only to ask whether a clean-37 pattern replicates.

## 2. The variables, fixed here in advance

Ten, in two blocks. Nothing is added after a figure is seen; anything computed later is
labelled post-hoc in the results.

**Input-side (computable from the apo structure and the site definition, no model):**
1. `n_res` — chain length
2. `n_site` — number of site residues (`y.sum()`)
3. `site_frac` — `n_site / n_res`
4. `site_burial` — mean over site residues of the count of CA within 10 A
5. `site_rg` — radius of gyration of the site CA coordinates
6. `site_segs` — number of contiguous sequence segments the site occupies
7. `crypt_apo` — apo voxel count near the site from `phase300/crypticity_counts.json`
   (absent for some chains; those are excluded from this variable's test only, and the
   exclusion count is reported)

**Model-side (functions of `p`; mediators, not causes):**
8. `p_site_mean` — mean `p` over site residues
9. `p_site_max` — max `p` over site residues
10. `rank_best` — 1-based rank of the best site residue in `p`

## 3. Tests and multiplicity

Mann-Whitney U, two-sided, hit vs miss, each variable independently. **Ten tests on the
clean 37, so the threshold is Bonferroni 0.05 / 10 = 0.005**, fixed here. The same ten run
on the CV 760 as a separate family with the same threshold. Rank-biserial correlation is
reported beside each p as the effect size, because a p-value on n=37 says little about size.

A variable is called **separating** only if it clears 0.005 on the clean 37. Clearing on CV
but not clean-37 is reported as "CV only" and is not evidence about the cryptic deficit.

## 4. Gates

- **GATE A** — the hit/miss split reproduces the stored reference `clean37.s3` exactly
  (23/37), and the CV split reproduces `cv.s3` (528/760). Computed from integer counts, never
  from a stored float literal (Phase 421's defect).
- **GATE B** — `pockets`, `judge` and the adopted tuple are the ones Phase 419 used: the
  adopted constants are asserted against `phase419/out/phase419_cavity_scorer.json`'s own
  `config`, and `hit3` is the top-3 rule `measure()` applies.
- **GATE C** — `site_burial`, `site_rg` and `site_segs` are recomputed for three named chains
  by an independent path (direct numpy over `ca`, no helper) and must agree to 1e-9.
- **GATE D** — `rank_best` on the 23 hit chains must be <= 30 for at least 22 of them
  (a chain hit at K=30 must have a site residue inside the top 30, bar the min_size=3 growth
  rule letting one in indirectly). A larger violation means the hit/miss join is wrong.

## 5. Predictions, recorded before computing

- **A1** `p_site_mean` and `p_site_max` separate on the clean 37. (Near-certain; they are
  the mediator. Stated so that a failure here would flag a join defect.)
- **A2** `rank_best` separates on the clean 37.
- **A3** **No input-side variable (1–7) clears 0.005 on the clean 37.** This is the
  prediction that matters: I expect the misses to be ordinary-looking chains whose sites the
  map simply scores low, not chains distinguished by site size, burial or fragmentation.
- **A4** On the CV 760, `n_site` separates (larger sites are easier to cover and to hit).
- **A5** `crypt_apo` does not separate within the clean 37 — every chain there is already
  cryptic, so the screen that defines crypticity should carry no further information.

## 6. What each outcome licenses

- **A3 refuted** (some input-side variable separates): that variable names a concrete
  modelling target — a feature or auxiliary objective the map is failing to use. The next
  phase builds it.
- **A3 held** (none separates): the deficit is not an unexploited input feature. The
  remaining levers are the training signal on cryptic chains and new cryptic training data,
  in that order of cost, and this phase says to go straight to the cheaper one.

Either way **nothing is adopted here**: this phase computes no candidate configuration and
cannot change the shipped pipeline. It is a diagnostic, and its output is a direction.

## 7. Also produced, not a test

A per-chain table of all 37, with key, n_res, n_site, rank_best, p_site_max, crypt_apo and
hit/miss, so a pattern no aggregate test resolves on n=37 is at least visible.
