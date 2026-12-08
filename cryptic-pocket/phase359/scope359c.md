# Phase 359 stage 3 — the modified-residue fix

## The defect

`AA1` (`tool/crypticpocket/structure.py`), `AA3` (`cryptic-pocket/phase227_geometry.py`) and
`AA3_TO_1` (the base CryptoBench ingestion, kernel `tda-egnn-phase48-cryptobench-esm3b`, lineage
visible in `archived scripts/phase42_cryptobench_ingestion.ipynb`) are the same 21-entry map: the 20
standard amino acids plus MSE. Every other residue name fails the filter, and the filter drops the
**whole residue, backbone included**. Consequences, in order of severity:

1. A labelled site residue with a modified name is absent from the graph, from the features and from
   the label vector at once. It cannot be predicted and it is not counted as a miss.
2. The chain loses a backbone position. Dihedrals, sequential context and the sequence fed to the
   language models all close over the gap as though the residue were never resolved.
3. The sequence handed to `map_onto` is the gapped one, so a sibling structure carrying the
   unmodified residue aligns worse, and `MIN_MAP = 0.8` can reject siblings that should map.

Measured over the staged CryptoBench chains (`modres359.py`, `price359.py`): worst case on disk is
**4fkm_B, 213 residues parsed where the structure has 257** — 44 methyl-lysines deleted, 17% of the
chain, and the v1 parse carries **38 CA–CA backbone breaks over 4.2 A where v2 has none**.

## The fix, as applied

Residue maps are now versioned rather than edited in place, because the parser must never be more
complete than the weights it is serving:

- `structure.AA1_V1` (21 entries) is exactly what the released stack3 weights were trained on.
- `structure.AA1_MODIFIED` (50 entries) maps each deleted modified residue to its parent amino acid.
- `structure.AA1_V2 = {**AA1_V1, **AA1_MODIFIED}`; `set_residue_map(v)` selects one.
- `RESIDUE_MAP_VERSION` defaults to **1**, so behaviour is unchanged until weights say otherwise.
- `pipeline.py` calls `set_residue_map(assets.get("residue_map_version", 1))`, so a manifest written
  before this existed means v1 and a re-ingested model ships `"residue_map_version": 2` and gets it.
- `phase227_geometry.py` mirrors the same two maps and adds `parent3()`, because `MAX_ASA` is keyed
  by three-letter name and previously special-cased MSE -> MET by hand.

The parent mapping is the right target for all three consumers: the one-hot should see the parent
amino acid, the language models should see the parent letter, and the sibling alignment should match
the unmodified residue in the other structure.

Verified locally at v1 and v2: the geometry block returns all 17 features finite at both versions,
the restored residues appear, and the backbone gaps close (4fkm_B 213 -> 257 rows, 5yj2_C 302 -> 303).

## What is NOT done, and cannot be done from this machine

Flipping the default to v2 requires a re-ingest and a retrain, because every downstream artifact is
keyed to the v1 residue set:

| artifact | why it must be rebuilt |
|---|---|
| base graphs (`y`, `pos`, one-hot, `edge_index`) | residue count changes |
| ESM2-3B / ESM2-650M / ProtT5 / SaProt embeddings | the input sequence changes |
| phase227 geometry features | per-residue, new rows |
| phase48 topology features | per-residue, new rows |
| topology z-score statistics in `tool_assets.json` | training-set statistics shift |
| phase321a/321e siblings, phase322a/322d AlphaFold | mapping is recomputed against the new sequence |
| pretrain266 checkpoints, then the 8 stack3 seeds | trained on the above |

That is the whole data pipeline. It is Kaggle GPU work, and the base ingestion notebook is **not on
this disk** — it exists only as the Kaggle kernel `tda-egnn-phase48-cryptobench-esm3b`, so even
patching it requires pulling its source. Both are blocked on the Kaggle API key, which currently
returns 401 Unauthenticated.

## Runbook, once the token works

1. `kaggle kernels pull blackpearls1/tda-egnn-phase48-cryptobench-esm3b -p push/48v2`
2. Replace `AA3_TO_1` in it with `AA3_V2` from `phase227_geometry.py`; keep the name so nothing else
   in the notebook changes. Add `"residue_map_version": 2` where `tool_assets.json` is written.
3. Re-run, in order: base ingestion -> PLM embeddings (4 models) -> phase227 geometry -> phase48
   topology -> phase321a/e siblings -> phase322a/d AlphaFold -> pretrain266 -> phase322b (CV) and
   phase322e (test).
4. Compare like for like against the v1 numbers that are already recorded: Phase 299/322e headline
   ROC 0.908, PR 0.476, MCC 0.488, per-protein AP 0.525, P@20 0.459.
5. Flip `RESIDUE_MAP_VERSION` to 2 only after the new `tool_assets.json` carries it; the pipeline
   then picks it up with no code change.

## Pre-registered expectation

This is a **correctness fix, not a performance route**. The pre-registered expectation is that the
headline moves by less than the +0.02 bar in either direction, and the reason to do it is that the
current numbers are computed over a residue set that silently omits labelled site residues, which is
not defensible in a paper regardless of which way the metric moves. If the headline *improves*
materially, that is a bonus and must be reported as a consequence of a label-set change, not as a
modelling gain — the v1 and v2 metrics are computed on different residue sets and are not directly
comparable. `price359.py` brackets how much of the test metric is even in play.

## Correction to stage 1

Stage 1 built labels as the **union** of `apo_pocket_selection` over every record of a chain. The
ingestion labels **one** record per chain: on all 182 test chains the dumps' `y` reproduces exactly
one record's selection (record[0] on 132 of them, another record on the other 50). Stage 1's
enrichment statistic is internally consistent — each chain was compared against its own base rate
with the same label set — but its label counts are larger than the trained target, and the
"25 chains with a modified residue within 5 A of a labelled site" figure is against the union.
Stage 2 and stage 3 use the dumps' `y` and are unaffected.
