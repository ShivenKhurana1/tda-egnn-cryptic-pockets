# Phase 383a pre-registration — can the elastic network REACH the open state?

Written before any code for this phase exists and before any number was computed. Every figure quoted below is
read from a stored artefact and cited. `scope383.md` is the scope this stage opens; it is not amended here.

## 0. Why this stage, and not the run the scope describes

`scope383.md` §6 recommends: "correct the oracles first, and let the corrected ceiling decide whether any
conformer run is worth a GPU-hour." That has happened.

- Phase 384 re-read the conformation-sampling ceiling on homology-clean chains: **+0.0366
  [-0.0188, +0.0959]** protein AUC on the clean 12 (published +0.0424 on the mixed 16).
  `phase384/out/p384_arm_a.json`.
- Phase 385 read Phase 350's openability arms on the 37 homology-clean cryptic chains: the best arm ties the
  shipped configuration at exactly +0.000.
- Phase 341 handed the model the true ligand and strict top-3 moved +0.000 (`phase350/prereg350.md`).

So the ceiling for conformation sampling is a detection gain whose interval includes zero, on a metric that has
never been shown to convert to the project's endpoint. The scope's §6 recommendation therefore stands against
the training-augmentation arm, and this stage does not run it.

What no phase has measured is upstream of all of that: **whether the conformers this project would generate can
reach the open state at all.** Phase 350 generated ENM deformations and measured cavity volume, never
displacement toward holo. Phase 312 used the true holo structure and never asked whether a mode subspace could
approximate it. If the soft modes do not point toward the holo geometry at the site, the conformer run is
bounded here, before a GPU-hour is spent, and the bound is geometric rather than statistical.

This stage costs no GPU and reuses two validated code paths by text.

## 1. What runs

For each of the 16 strictly cryptic CryptoBench test chains (`phase384/out/p384_arm_a.json`
`cryptic16_rows`), with the **12 homology-clean** of them primary per Phase 374:

1. Fetch the apo and main-holo structures from RCSB with Phase 48's own rule (`.cif.gz` first, then
   `.pdb.gz`).
2. Parse both with Phase 312's `chain_parse` residue/atom rule, lifted from `phase312/build_nb312.py` by
   text.
3. Map apo onto holo by Phase 312's alignment rule (PairwiseAligner, identical residues only), Kabsch-
   superpose on the mapped CA, lifting `kabsch` from the same file by text.
4. Build the elastic network on the apo residue centres with `phase350/enm350.py`'s `hessian` and `modes`,
   lifted by text: 13 A cutoff, uniform spring constant, six zero modes discarded, ten softest kept.
5. Generate the conformer set this project would actually use: Phase 350's equal-energy amplitudes
   (`open350.py`'s `amplitudes`, lifted by text; softest mode at 1.5 A global RMSD, mode k scaled by
   `sqrt(lambda_1/lambda_k)`), both signs, so 20 conformers per chain.
6. Measure, per chain, with the displacement field `D = holo_CA - apo_CA` over the mapped residues:
   - per-mode overlap `o_k = |u_k . D| / (|u_k| |D|)` and cumulative overlap `sqrt(sum_k o_k^2)`;
   - the same restricted to the mapped **site** residues (`y` in the Phase 327 records);
   - **fractional site-RMSD reduction** `1 - rmsd_site(conformer) / rmsd_site(apo)`, best over the 20
     generated conformers. This is the primary quantity;
   - the **subspace ceiling**: the same fraction for the unconstrained least-squares fit of `D` in the
     10-mode subspace, which bounds any sampling scheme built on these modes however many conformers it
     draws.
7. The same measurements for a **matched-random control**: random directions in the same 3N space,
   normalised to the same per-mode amplitudes, 20 of them, five seeds.

## 2. Populations

`clean12` primary (the 16 minus `1bzj_A`, `2rfj_B`, `6n5j_B`, `7f2m_B`, which Phase 374 flags as leaked),
`cryptic16` reported beside it. Never a figure from the mixed set alone.

## 3. Gates

- **GATE A (identity).** The apo structure parsed here reproduces the Phase 327 records: max |CA| difference
  and max |residue centre| difference <= 1e-3 A for every chain. Voids the run if it fails.
- **GATE B (reproduction).** `n_map`, `rmsd_all` and `rmsd_site` reproduce the stored
  `cryptic16_rows` of `phase384/out/p384_arm_a.json` to <= 1e-6. This is a hard reproduction of Phase 312's
  own mapping, through independently written fetch and alignment calls.
- **GATE C (instrument).** Phase 350's gate 0a on these chains: median Spearman(MSF, burial) <= -0.30.
- **GATE D (control is matched).** Each random draw has the same conformer count and the same per-conformer
  global RMSD as the mode set it controls, to <= 1e-6.
- **GATE E (amplitude).** Every generated conformer sits at the intended global CA RMSD from apo: the softest
  mode at 1.5 A to <= 1e-6, and every mode at the equal-energy amplitude `amplitudes()` returns.

## 4. Predictions, stated before running

- **Z1.** Cumulative overlap over the ten softest modes, whole chain, will exceed the matched-random null.
  Soft modes capturing global conformational change is standard; this is a check that the instrument behaves.
- **Z2.** The **site-restricted** overlap will fall much closer to the null than the whole-chain overlap,
  because cryptic opening is local while the soft modes are global.
- **Z3.** The best generated conformer will cover **less than half** of the site displacement. Stored evidence
  for this: median apo->holo `rmsd_all` over the 16 is about 1.1 A while median `rmsd_site` is about 2.2 A
  and reaches 4.76 A (`1bzj_A`), so the site moves about twice as far as the chain, and the generator's
  amplitude is set by the chain.
- **Z4.** The subspace ceiling will also fall short: residual site RMSD above 1.5 A on the median clean chain
  even with unconstrained coefficients. `prereg350.md` names the mechanism -- rigid-residue propagation,
  "sidechains do not rearrange and bond lengths are not preserved" -- and a large share of cryptic opening is
  rotamer rearrangement, which this network cannot represent at any amplitude.

If Z1 fails the instrument is wrong and the phase reports that, not a conclusion about conformers.

## 5. Decision rule, fixed before the run

Let `f` be the median over `clean12` of the fractional site-RMSD reduction of the best generated conformer,
and `f_rand` the same statistic for the matched-random control.

- `f - f_rand >= 0.25` -> the generator reaches a useful share of the opening. The Kaggle test-time arm (b)
  with control (c) is authorised, scoped as `scope383.md` §5 fixes it.
- `f - f_rand <= 0.10` -> the generator cannot reach the open state. The conformer route is bounded here, the
  phase says so, and no GPU-hour is spent on it.
- in between -> report and decide explicitly, with the subspace ceiling as the tiebreaker: a ceiling below
  0.25 closes the route for any sampling scheme on these modes, not merely for this conformer set.

The bar is on the **clean 12**, not the mixed 16, and not on the whole-chain figures.

## 6. Limits

- This measures geometry, not the model. A generator that reaches the open state would still have to produce a
  detection gain, and that gain is bounded above by Phase 384's +0.0366 [-0.0188, +0.0959], and its conversion
  to top-3 bounded by Phase 341's +0.000. A pass here authorises a measurement, never an adoption.
- Only the main holo structure is used, as Phase 312 did. A protein may open differently with another ligand.
- The 10-mode subspace is Phase 350's choice, carried over so the measurement describes the generator this
  project would actually run. The subspace ceiling is reported for exactly that reason: it bounds larger N.
- `n = 12` is small. Medians are reported with the per-chain table, never alone.
