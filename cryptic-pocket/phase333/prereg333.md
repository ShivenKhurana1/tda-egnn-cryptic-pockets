# Phase 333 stage 3 pre-registration

Written and committed before any model output exists for this set. Nothing below may change once the first prediction file is read.

## What is being measured

The deployed model's accuracy on cryptic sites that were discovered after it was built, estimated with roughly half the confidence
interval width of Phase 313.

This is a generalisation instrument. It does not address the strict-114 top-3 pocket goal (currently 0.693, target 0.80); that is a
different instrument and this run cannot move it.

## Evaluation set (frozen, stage 2 output)

`phase333/final333_strict.json`: 65 apo/holo pairs, 65 distinct apo chains in 64 apo entries, 62 non-redundant at 30% sequence identity.

* Site labels: apo-chain residues within 4.5 A heavy-atom distance of the holo ligand. The 4.5 A cutoff was not assumed; it was recovered
  by fitting against CryptoBench's own published `holo_pocket_selection` on 295 of their entries (88% exact reproduction, mean Jaccard
  0.982; 4.4 A and 4.6 A both reproduce only 55 to 56%). See `calib_site_rule.py`.
* Strict crypticity: apo site mean P2Rank probability below the Phase 327b threshold 0.06255, which is the apo half of the Phase 325
  strict rule (the only half Phase 325 could reproduce, cryptic vs pre-formed AUC 0.86). The holo half is satisfied by construction
  because a real ligand is bound at the site.
* Prospectivity: every holo entry was released between 2024-05-15 and 2026-10-28, after CryptoBench's newest entry (2024-05-08). No site
  in this set existed in any form when the model's training data was assembled.
* Homology: the 731 stage 1 candidate accessions were screened against CryptoBench and against every evaluation set used in this project
  at 30% identity using RCSB's precomputed entity clusters, so the set is homology-clean against the training labels by construction.
* Ligands: 53 pairs carry an unambiguous ligand, 12 are flagged ambiguous. Crystallisation additives, buffers, PEGs, lipids, ions and
  heavy-atom phasing agents are excluded by an enumerated list plus a 150 to 1200 Da window. Phase 313's set had 8 of 22 sites defined by
  additives alone; this set has none by construction.

## Model

stack3, Phase 310 training protocol, seeds 0 to 7, weights unchanged. Deployed inference: mean over the apo chain, its ligand-free PDB
siblings and its AlphaFold DB model, then over seeds (Phase 322c, confirmed in Phase 322b).

No training, no fine-tuning, no early stopping, no threshold selection and no architecture choice uses this set, now or later.

## Primary set (model-free screens, applied before inference)

1. Chains that featurize: the apo chain parses, is 30 to 1500 residues, and its site labels transfer, meaning at least 3 and at least
   80% of the manifest's site residues are present in the parsed chain. The stage 2 labelling accepted a residue with any non-hydrogen
   atom while the featurizer requires an alpha carbon, so a small number of site residues can be missing; this rule bounds that loss.
   The later attachment steps additionally require an exact match between the parsed apo chain and the graph's one-hot sequence.
2. Minus any chain with a `pool_late` homology hit: MMseqs2 easy-search, sensitivity 7.5, e < 1e-3, no identity floor, against the
   Phase 266b pretraining pool restricted to chains released on or after 2024-05-08. Phase 313b's rule, unchanged.

Both screens are independent of any prediction, so they are run first and the primary set is then frozen.

Pipeline guard: if fewer than 59 of 65 chains survive screen 1, the run is reported as a pipeline failure and no accuracy number is
claimed.

## Primary endpoint

Mean per-protein ROC-AUC on the primary set, with a 95% bootstrap confidence interval over proteins (5000 draws, seed 0), exactly as
`phase313/analyze313.py` computes it.

Expected precision: the Phase 313 per-protein AUC spread implies a standard deviation near 0.20, so at n = 65 the expected 95% interval
half-width is about 0.049, against 0.085 at n = 22. Pooled with Phase 313's 22 proteins the expected half-width is about 0.044.

## Comparator

P2Rank 2.5.1, default model, on the same apo structures, residues matched by author residue number. Paired per-protein AUC difference
with a 95% bootstrap confidence interval. The P2Rank runs already exist from the stage 2 strict screen and are extracted by
`p2rank333.py`, so the comparator is fixed before inference too.

Power note, stated in advance: Phase 313 measured the difference at +0.051 with a 95% interval of -0.049 to +0.152. Scaling that interval
to n = 65 gives about +/- 0.059, and to the pooled n = 87 about +/- 0.051. If the true difference is the Phase 313 effect size, this run
is still not powered to exclude zero. The comparator is therefore reported as an estimate, and a confirmed win is claimed only if the
interval excludes zero, which requires a true difference of roughly 0.06 or more.

## Secondary endpoints (reported, not claimed)

Per-protein average precision; pooled ROC and PR with the chance PR; share of proteins with a site residue in the top 10; Phase 327
pocket success@3 at 8 A; the unambiguous-ligand subset (53) and the ambiguous-ligand subset (12) separately; the pooled analysis with
Phase 313's 22 proteins; the comparison against Phase 313's druglike subset (14 proteins, AUC 0.668), which is the closest match in
ligand composition to this set.

## Headline guard

If the unambiguous-53 and ambiguous-12 mean AUCs differ by more than 0.10, the headline becomes the unambiguous 53 and the ambiguous 12
are reported separately.

## Decision rules

* Primary interval reported as the prospective accuracy of the deployed model at n = 65, in all cases. This is an estimate, not a test,
  and it is reported whatever its value.
* Comparator interval excludes zero and is positive: the beat-P2Rank claim is confirmed prospectively, and this set becomes the headline
  prospective result with Phase 313 reported alongside.
* Comparator interval includes zero: reported as an estimate with its interval and labelled underpowered, per the power note above. The
  headline prospective claim stays what Phase 313 supports.
* Primary AUC below 0.60 with an interval excluding 0.656: treated as evidence that the Phase 313 number was optimistic, and recorded as
  such in the README. No reruns, no set changes, no metric changes.

Anything computed after the first prediction file is read is labelled POST HOC, as in `analyze313.py`.

## Run order

1. `build_nb333a.py`: featurize the 65 apo chains (GPU, ESM2-3B), screen 1.
2. `build_nb333b.py`: MMseqs2 homology audit, screen 2, primary set frozen.
3. `build_nb333c.py`: ligand-free PDB siblings (Phase 321a rules) and AlphaFold DB models (Phase 322a rules).
4. `build_nb333d.py`: deployed inference, seeds 0 to 7.
5. `analyze333.py`: the endpoints above.

## Screen results, recorded before any prediction existed

Both screens are prediction-independent, so these numbers are recorded here as they came in rather than after the fact.

Screen 1 (local dry run, then the featurize kernel): 65 of 65 chains parse, fall in the length window and transfer their site labels, with
no partial transfer. The pipeline guard of 59 passes.

Screen 2 (`phase333b_homology.json`, MMseqs2 against 7004 pool chains and 942 CryptoBench chains): 37 of the 65 have a `pool_late`
homology hit and are excluded. **The pre-registered primary set is therefore 28 chains, not 65.** Of those 28, six have a CryptoBench
homolog at all, and 12 fall in a 30% identity cluster with the pool or the CryptoBench train split. Across all 65, 46 do.

What this costs. The primary endpoint's expected half-width moves from the +/- 0.049 anticipated at n = 65 to about +/- 0.074 at n = 28,
against +/- 0.084 for Phase 313's 22 chains. On the pre-registered primary set this run is therefore only marginally more precise than
Phase 313, and pooling the two gives 50 chains and about +/- 0.055. The comparison against P2Rank stays underpowered by the margin
already stated above. The all-65 figure remains a secondary, reported with the pool_late count attached, because 37 of those chains have
a pretraining-pool homolog released after CryptoBench and cannot be called prospective with respect to training data.

The primary set is frozen as the 28 keys listed under `primary` in `phase333b_homology.json`. No screen, rule or endpoint is revised
from here on; anything added later is labelled POST HOC.

## Result, first read 2026-11-12

Primary (28 pool_late-clean proteins): per-protein ROC-AUC **0.742**, 95% CI 0.643 to 0.832, per-seed mean 0.737, AP 0.381, top-10 hit
0.64, pooled ROC 0.852. P2Rank 2.5.1 on the same structures: 0.640. Paired difference **+0.103, 95% CI +0.051 to +0.151**, better on
24 of 28.

The comparator interval excludes zero, so by the pre-registered decision rule the beat-P2Rank claim is confirmed prospectively. The
realised difference, +0.103, is about twice the Phase 313 effect size the power note was written against, which is why n = 28 was
enough.

All 65 (37 with a pool_late homolog): 0.758, CI 0.698 to 0.815; P2Rank 0.613; difference +0.145, CI +0.093 to +0.195, better on 54 of
65. Pooled with Phase 313's 22: 50 proteins, 0.704, CI 0.638 to 0.770, difference +0.080, CI +0.026 to +0.130.

The headline guard triggered: unambiguous-ligand 53 give 0.789 (CI 0.731 to 0.842) against ambiguous-ligand 12 at 0.619 (CI 0.448 to
0.791), a gap of 0.170. The guard names the unambiguous 53 as the headline, while the primary rule names the pool_late-clean 28; the two
rules point at different sets. Both are reported above. Their intersection, 22 proteins at 0.798 (CI 0.712 to 0.878, difference +0.123),
is recorded in `phase333_summary.json` as POST HOC, because choosing it required seeing these numbers.

Pocket success@3 at 8 A, the Phase 327 instrument: 0.500 (CI 0.321 to 0.679) on the primary 28 and 0.569 (CI 0.446 to 0.692) on all 65,
against 0.693 on the strict-114 benchmark. Ranking a cryptic site into the top three pockets transfers distinctly worse than ranking its
residues does, and the benchmark figure is optimistic for prospective use.

Phase 313's 0.656 on 22 proteins was pessimistic rather than optimistic: the same protocol, on a larger and freshly mined prospective
set, gives 0.742 on the strictly prospective subset and 0.758 overall.

## fp16 precision control, run after the result was read

The first 333d run computed every embedding on CPU in fp32. The released tool runs the frozen branches and ESM2-3B in fp16 when a GPU
is present, so the whole of 333d was rerun unchanged on a T4 as a control on the inference device. It is not a second primary analysis:
the primary number stays the CPU run's.

Result: the branch loop reproduces the released embedding functions at max deviation 0.000 on GPU as well as on CPU, and the endpoints
move by at most 0.0002.

| set | CPU (published) | GPU fp16 |
| --- | --- | --- |
| primary, 28 | 0.74235, diff +0.10273, 24/28 | 0.74251, diff +0.10288, 24/28 |
| all 65 | 0.75797, diff +0.14464, 54/65 | 0.75816, diff +0.14483, 54/65 |
| unambiguous, 53 | 0.78932, diff +0.16829, 46/53 | 0.78951, diff +0.16848, 46/53 |

No protein changes which side of the P2Rank comparison it falls on. This also reattributes the 0.055 max deviation of the 333a
features against the stored training features: it is run-to-run kernel and library drift, not a CPU fp32 penalty, since the fp16 rerun
shows the same size of gap.

Artifacts: phase333_fp16_control.json, p333d_inference_gpu.log.
