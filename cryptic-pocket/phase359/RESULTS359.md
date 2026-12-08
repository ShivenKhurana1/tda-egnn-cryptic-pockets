# Phase 359 stage 1 -- results

942/942 ingested CryptoBench chains parsed, 0 errors. Labels (`apo_pocket_selection`, union over the
records whose `apo_chain` is the scored chain) matched `chain_parse` output on every chain.
Data: `p359_stage1.json` (summary + per-chain records), `p359_targets.txt`, log `p359_stage1.log`.

## Direction (b), void-as-answer leakage: REFUTED

Label enrichment near buried stripped cofactors (residue within 5 A), per-chain ratio against each
chain's own base rate, 5,000-sample bootstrap over the 191 affected chains:

    mean ratio 0.599, 95% CI [0.345, 0.915]   (pooled 3.66% vs base 4.89%)

The interval excludes 1.0 and sits BELOW it: residues next to a stripped cofactor are about 40% LESS
likely to be labelled site residues than an average residue of the same chain. Stripped cofactors sit
at their own functional sites, away from the cryptic site.

Only 5 of 942 chains (0.5%) hold a copy of their own labelled ligand within 5 A of a label, each
touching exactly 1 label residue, and **all 5 are train chains** (1esw_A, 2by3_A, 5t7t_A GLC/GAL
mono- or disaccharides; 6m9a_A HEM; 8a74_A GPP). None in val or test.

So the headline val/test numbers carry no measurable inflation from this mechanism. The pre-registered
criterion's second clause anticipated enrichment; the observed depletion is a cleaner negative than a
pass/fail on that clause, and it is now documented rather than assumed.

## Direction (a), phantom cavity: EXPOSURE CONFIRMED, and the depletion sharpens it

| split | n | buried stripped cofactor | at a label |
|---|--:|--:|--:|
| train | 700 | 145 (20.7%) | 25 (3.6%) |
| val | 60 | 11 (18.3%) | 2 (3.3%) |
| test | 182 | 35 (19.2%) | 2 (1.1%) |
| **all** | **942** | **191 (20.3%)** | **33 (3.5%)** |

273 buried groups in all. They are deeply buried, not surface dents: median enclosure 62 scored-chain
heavy atoms within 8 A of each ligand atom (p10 32, p90 86). Each affects a real part of the chain:
median 20 residues within 5 A, median 6.7% of the chain.

Combined with the depletion result: in one chain in five the featuriser is handed a deeply buried,
~20-residue, cavity-shaped region that the labels call negative. That is the geometry of a false
positive, and it is consistent with precision@20 (0.459) being this model's weak metric beside ROC.
Commonest: HEM 12, OLA 8, OCT 7, ADP 6, ATP 5, GDP 5, SFU 5, FAD 4, HEC 4, FMN 4, NAD 3.
(The `cofactor` class is everything not a curated additive, glycan or modified residue, so it includes
bound lipids and detergents -- OLA, OCT, TRD, RET. For this question that is correct: a detergent in a
hydrophobic cavity is a phantom-cavity generator too.)

Exposure is 20.3% against the 5% kill criterion, so stage 1 passes and stage 2 is warranted. What
stage 1 does NOT show is that errors actually concentrate there; that is stage 2.

## Unplanned third finding: modified residues are deleted whole, at labelled sites

`AA1` keeps MSE and no other modified residue, and `chain_parse` drops the whole residue, backbone
included. So a modified residue is absent from `per`, from the radius graph, and from `y` -- a labelled
site residue is silently removed from both the prediction and the ground truth, leaving a backbone gap.

50 chains carry a stripped modified residue; **25 of them have one within 5 A of a labelled site**
(17 train, 5 test, 3 val). Counts: MLY 94, SEP 28, CAS 17, OCS 10, CME 8, ALY 8, TPO 8, PTR 8, DGL 6,
HIC 6, YCM 4, M3L 4.

The 5 affected test chains: 3jzg_A (M3L, 6 label residues), 4dnc_B (ALY, 1), 4fkm_B (7x MLY, 9 total),
5yj2_C (OCS, 1), 7c48_A (SEP, 7).

Fix is mechanical: extend `AA1` with the parent letter (MLY/ALY/M3L/KCX -> K, SEP -> S, TPO -> T,
PTR -> Y, CME/CAS/OCS/CSO/CSD -> C, HIC -> H). This changes the residue set the model scores, so it
needs a re-ingest and a re-run, not a post-hoc patch.

## One named case worth a look

`5yj2_C` appears on both lists: a buried stripped cofactor AND a stripped OCS at a labelled residue.
Phase 312 singled 5yj2 out as a holo-oracle failure -- "0.30 -> 0.36 with the site 0.2 A from apo" --
and read it as the model not recognising the site rather than the closed conformation. A feature/label
defect at that chain is a third explanation Phase 312 could not see.

## Stage 2, not run

Needs per-residue probabilities. `phase322e_all_preds.pt` / `phase322b_cv_preds.pt` are gitignored and
not on this disk; a local re-score is impractical (stack3 needs ESM2-3B + 650M + ProtT5 + SaProt, and
neither the `kaggle` CLI nor `kagglehub` is installed here, though credentials are in ~/.kaggle).
Cheapest path is to pull those two artifacts and do the join locally. Targets are in `p359_targets.txt`:
the 35 affected test chains, and the 2 with a cofactor at a label (2dfp_A MIS, 7kay_A OLA).

---

# Stage 2 — result, 2026-12-07

Pre-registered in `scope359b.md`. Two additions made **after** the primary came back positive are
labelled as such below and are not pre-registered: the label-scope discriminator (`discrim359.py`)
and the occupancy oracle (`oracle359.py`).

## Instrument substitution

`phase322e_all_preds.pt` could not be fetched: the Kaggle API key in `~/.kaggle/kaggle.json` returns
401 Unauthenticated (confirmed independently on kaggle 1.7.4.5 and 1.6.17, on both
`kernels status` and `kernels list -m`). Stage 2 therefore ran on the three 8-seed test dumps that
are on disk — phase286 `full`, phase287 `base`, phase287 `global_attn` — over the same 182
CryptoBench test chains. Residue order verified: `len(p) == n_res` on 182/182, zero mismatches.
`y` from the dumps is used as ground truth throughout (it is the main-pocket label; stage 1's union
label set is strictly larger on 76 of 182 chains).

These are not the headline model. They share the featuriser with it, which is what stage 2
interrogates, and three architectures give a replication the headline file alone would not.

## Primary — CONFIRMED

Burial-matched delta in predicted probability, cavity-lining label-negative residues against
burial-matched non-cavity negatives of the same chain, over the 35 affected test chains:

| prediction source | burial-matched delta | 95% CI |
|---|---|---|
| **consensus (3 arms x 8 seeds)** | **+0.3099** | **[+0.2253, +0.3944]** |
| arm `full` | +0.3613 | [+0.2675, +0.4535] |
| arm `base` | +0.2876 | [+0.2055, +0.3695] |
| arm `global_attn` | +0.2807 | [+0.1931, +0.3680] |

29/35 chains positive. Unmatched delta +0.3188 [+0.2340, +0.4012] — essentially identical to the
matched one, so burial explains almost none of it. Matching was near-exact: mean burial gap between
cavity and matched residues 0.01 atoms, worst chain 1.45.

**Control (additive groups: GOL, EDO, PEG, SO4, ...), 12 chains: -0.0001 [-0.0943, +0.1125].**
Dead on zero. The effect is specific to buried ligand-shaped voids, not to hetero atoms in general.

Top-20 enrichment: cavity-lining residues are 6.6% of each affected chain's negatives but **37.5%**
of its top-20 false positives — enrichment **6.23x, 95% CI [4.48, 7.96]**.

Descriptive, confounded by protein family, reported because it is the shape of the problem:

| | n | per-chain AP | per-chain AUC |
|---|--:|---|---|
| affected | 35 | 0.255 [0.166, 0.349] | 0.710 [0.630, 0.789] |
| unaffected | 147 | 0.524 [0.480, 0.567] | 0.896 [0.870, 0.919] |

## Label scope is NOT the explanation (not pre-registered)

The obvious alternative: a cofactor site is a genuine pocket, and CryptoBench labels only one cryptic
site per chain, so the model is being marked wrong for finding a real site. Measured against
CryptoBench's own wider annotation for each chain (union over all records and ligands, which stage 1
already builds):

- cavity-lining negatives labelled on **some** pocket of the chain: **7/698 = 1.0%**
- of the top-20 cavity-lining false positives: **7/236 = 3.0%** (all 7 from one chain, 2dfp_A)
- chains where the stripped group IS a CryptoBench cryptic ligand for that chain: **0/35**

So these residues are unlabelled everywhere in CryptoBench, and the stripped groups are never the
benchmark's own cryptic ligand. What remains is that the deleted molecule holds its pocket open in
coordinates the pipeline then treats as apo — input the model could not see in deployment on a
genuinely ligand-free structure. That is benchmark-specific, and it is a defect.

## But it is not a lever on the headline (oracle, not pre-registered)

Ceiling for any occupancy feature, obtained by handing the model the answer — suppress every
cavity-lining residue and re-rank:

| | n | P@20 | AP | AUC |
|---|--:|---|---|---|
| all test chains | 182 | 0.3854 -> 0.3912 (**+0.0058** [+0.0019, +0.0107]) | 0.4724 -> 0.4798 (**+0.0074** [+0.0020, +0.0157]) | 0.8601 -> 0.8667 (**+0.0066** [+0.0035, +0.0100]) |
| affected | 35 | 0.2071 -> 0.2371 (+0.0300 [+0.0100, +0.0529]) | 0.2551 -> 0.2934 (+0.0383 [+0.0108, +0.0790]) | 0.7102 -> 0.7445 (+0.0343 [+0.0212, +0.0477]) |
| unaffected | 147 | +0.0000 [0, 0] | +0.0000 [0, 0] | +0.0000 [0, 0] |

The oracle costs almost nothing in true positives — it suppresses 3 of 701 lining residues, which is
stage 1's label depletion showing up again. The unaffected row is exactly zero, as it must be.

**+0.006 on the headline, as a ceiling, against the project's standing +0.02 bar.** A learned
occupancy channel would deliver less than an oracle that is told where the molecule was. The
mechanism is real, specific, replicated and correctly diagnosed; it is not worth building a feature
for. The honest statement is that one test chain in five is handed contaminated input, that this
costs those chains about 3 points of P@20, and that fixing it moves the reported headline by half a
point.

Caveat on the ceiling: it bounds *suppression* only. If occupancy information helped the model
positively elsewhere — for instance by marking which void is the unoccupied one — that is outside
this oracle and unmeasured.

## Standing results of Phase 359

1. Leakage refuted (stage 1): labels are depleted, not enriched, near stripped groups, ratio 0.599
   [0.345, 0.915]; zero val or test chain holds its own labelled ligand at a label.
2. The stripped-void false-positive mechanism is confirmed, specific and replicated, and priced at
   +0.006 headline ceiling — diagnosed and closed, not a route.
3. The modified-residue defect (stage 1) is unresolved and is a genuine bug: 25 chains, 5 in test,
   where a labelled residue is deleted from both the graph and `y`. Mechanical to fix, needs a
   re-ingest.

---

# Stage 3 — the modified-residue fix, 2026-12-07

Scoped in `scope359c.md`. **Headline: the code defect is real and is now fixed; its measured cost to
the reported test metrics is between 0.000 and 0.005, not the material defect stage 1 implied.**

## Correction to stage 1, which overcounted this

Stage 1 reported "50 chains carry a modified residue, 25 with one within 5 A of a labelled site,
5 of them test chains (3jzg_A, 4dnc_B, 4fkm_B, 5yj2_C, 7c48_A)". That scan looked at **every chain of
the entry**, which is right for ligands (a cofactor in a neighbouring chain still occupies space next
to the scored chain) and wrong for polymer residues: the pipeline parses one chain, so a modified
residue in another chain was never going to be in the graph and is not a defect.

Checked directly: **3jzg's single M3L is in chain B, not the scored chain A.** 3jzg_A has no modified
residue at all. The stage-1 figure also used the union of every `apo_pocket_selection` as the label
set, where the ingestion labels one record per chain, so its label counts were high as well.

## Corrected exposure on the test split (`price359.py`)

v1 parse against v2 parse, per chain, on all 182 test chains:

- chains where v2 restores any residue: **8 / 182**
- residues restored in total: **51**
- restored residues that are labelled site residues: **1** — `7c48_A`, a phosphoserine (SEP 78)

## Price (`price359.py`)

A restored residue has no score, so its true contribution needs a retrain. The bracket ranks every
restored residue as favourably as possible, then as unfavourably as possible; the imputed column
gives each one the mean score of the scored residues within 10 A of its CA.

| | reported | best | imputed | worst |
|---|---|---|---|---|
| **all 182 test chains** | | | | |
| P@20 | 0.3854 | +0.0000 | +0.0000 | **−0.0038** |
| AP | 0.4724 | +0.0001 | −0.0001 | **−0.0048** |
| AUC | 0.8601 | +0.0001 | −0.0000 | **−0.0013** |
| **the 8 chains with a restored residue** | | | | |
| P@20 | 0.3688 | +0.0000 | +0.0000 | −0.0875 |
| AP | 0.4105 | +0.0023 | −0.0016 | −0.1101 |
| AUC | 0.8202 | +0.0017 | −0.0002 | −0.0295 |

So the reported test numbers are at most ~0.005 optimistic and realistically ~0.000. **This is a
correctness fix with no measurable headline consequence, which is how it should be reported.**

## The one genuinely alarming case

`4fkm_B` is parsed as **213 residues where the structure has 257**: 44 methyl-lysines deleted, 17% of
the chain. The v1 parse carries **38 CA–CA breaks over 4.2 A; v2 has none.** That chain has been going
through the featuriser, the dihedral encoder and the language models as a shredded backbone. None of
its 44 deleted residues is a label, so it costs nothing in the metrics — but it is not a chain anyone
would claim was featurised correctly, and the same structure appears in training as 4fkm_A.

## The fix

Residue maps are versioned, not edited in place, so the parser can never be more complete than the
weights it serves:

- `structure.AA1_V1` (21) — exactly the pre-patch map; `AA1_MODIFIED` (50) — each deleted modified
  residue to its parent amino acid; `AA1_V2 = {**V1, **MODIFIED}` (71).
- `set_residue_map(v)` selects one. `RESIDUE_MAP_VERSION` defaults to **1**.
- `pipeline.py` calls `set_residue_map(assets.get("residue_map_version", 1))`, so v2 activates only
  when a re-ingested model's `tool_assets.json` says so. No code change at that point.
- `phase227_geometry.py` mirrors both maps and adds `parent3()` for the `MAX_ASA` lookup, which
  previously hard-coded the MSE -> MET special case.

Verified locally:

- `AA1_V1` is identical to the pre-patch `AA1`.
- `chain_parse` is **byte-identical to the pre-patch module on 44/44 chains at v1** (seq, CA, per-atom
  coordinates, dihedral tensor, ids, B-factors) — the patch is a strict no-op until the map is switched.
- At v2 the geometry block returns all 17 features finite, and the restored residues appear:
  4fkm_B 213 -> 257 rows, 5yj2_C 302 -> 303, 7c48_A 288 -> 289, 4dnc_B 267 -> 268.
- `set_residue_map` rejects an unknown version.
- `structure.AA1_MODIFIED == phase227_geometry.AA3_MODIFIED`, so the two cannot drift.

`tool/verify_reference.py`, the proper regression test, needs the release weights and
`tool_reference.pt`; neither is on this disk, so the 44-chain equivalence check stands in for it and
the reference check should be run when the weights are available.

## Not done

Flipping the default to v2 needs the full re-ingest and retrain — base graphs, four PLM embeddings,
geometry, topology, the topology z-score statistics in `tool_assets.json`, siblings, AlphaFold
records, pretrain266, then the 8 stack3 seeds. The base ingestion notebook is not on this disk; it
exists only as the Kaggle kernel `tda-egnn-phase48-cryptobench-esm3b`. Both the pull and the re-run
are blocked on the Kaggle API key (401 Unauthenticated). Runbook is in `scope359c.md`.

Given the price above, the re-ingest buys correctness and defensibility, not metric. That is a real
reason to do it before writing it up, and a poor reason to spend GPU quota on it ahead of anything
that moves the headline.

## Stage 3 addendum — full enumeration, and a correction to my own fix

`modres359.py` over all 942 chains, counting only polymer residues **of the scored chain** (the scope
error corrected above):

| | chains | residues dropped |
|---|--:|--:|
| train | 42 | |
| test | 10 | |
| val | 1 | |
| **total** | **53** | **108** |

Dropped residues that are labelled, against stage 1's union label set (an upper bound, since the
ingestion labels one record per chain): **9**, over 5 train / 2 test / 1 val chains —
2b23_B (2x CME), 2dfp_A (MIS), 7c48_A (SEP), 4ekf_A (CSD), 4f5h_B (LLP), 6q7q_A (MHS), 7alf_A (SNM),
4oyz_A (CME). Under the trained one-record label rule, `price359.py` finds only **7c48_A** actually
loses a label on the test split, so the two agree: the union count is the upper bound and the real
test-split loss is one residue.

Composition is dominated by one modification: MLY 47, SEP 8, CME 5, TPO 4, PTR 4, OCS 4.

**A correction to the fix I wrote.** The enumeration reported 14 resnames my hand-curated
`AA1_MODIFIED` did not cover, and two of them, **MIS (2dfp_A) and SNM (7alf_A), are exactly chains that
lose a label** — so the patch as first written would have missed 2 of the 8 label-losing chains. A
hand-curated list was the wrong design.

Replaced with the structure's own annotation: `mod_residue_parents()` reads `_pdbx_struct_mod_residue`
(mmCIF) or `MODRES` (PDB) and takes `parent_comp_id`, which is authoritative, per-structure, and wins
over the static map; the static map survives only as a fallback for files carrying no such records.
This also fixes a second problem the enumeration exposed: SAM, SAH and BET passed my
"has CA, N and C" polymer test and were counted as modified residues, when they are free cofactors.
They never appear in `_pdbx_struct_mod_residue`, so the data-driven map excludes them automatically.

Mirrored into `phase227_geometry.py` (`mod_residue_parents`, `active_map`, `parent3(resname, amap)`),
and the two implementations are verified to return identical dicts. With it, the two parsers agree
exactly on the restored residue count:

| chain | geometry v1 -> v2 | structure.py v2 | agree |
|---|---|---|---|
| 2dfp_A (MIS) | 533 -> 534 | 534 | yes |
| 7alf_A (SNM) | 86 -> 90 | 90 | yes |
| 4fkm_B (MLY x44) | 213 -> 257 | 257 | yes |
| 5yj2_C (OCS) | 302 -> 303 | 303 | yes |
| 1arl_A (none) | 307 -> 307 | 307 | yes |

All 17 geometry features finite at v2 on every case. v1 remains a strict no-op.
