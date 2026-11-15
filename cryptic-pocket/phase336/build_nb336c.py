#!/usr/bin/env python3
"""Phase 336c: featurize the mined Phase 336 chains into the training graph schema, by deriving Phase 333a's notebook.

Nothing about the featurizer changes. build_nb333a.py is run to produce its notebook and the manifest, counts, output names
and title are patched, exactly the way Phase 322b derives from Phase 321b. That keeps Phase 48's topology, dihedral and
ESM2-3B cells and Phase 333a's screen 1 (chain parses, 30 to 1500 residues, at least 3 and at least 80% of the manifest site
residues present) byte-identical, so the new chains are featurized the way every chain the model has ever trained on was.

Labels are the mined apo-chain site residues, positive, everything else in the chain negative, which is what Phase 333a
already does; for Phase 333 those labels were only ever read as an evaluation target, and here they become training targets.
GPU kernel on a T4, where the ESM2-3B cell takes its fp16 path, the same path the training features were built with.
Output phase336c_graphs.pt and phase336c_manifest.json.
usage: build_nb336c.py <output_root> <final336_strict.json>"""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
MAN = Path(sys.argv[2]).resolve()
SLUG = "336c"
HERE = Path(__file__).resolve().parent

M = json.load(open(MAN))
assert M and all(m["strict_cryptic"] for m in M), "the manifest must be the strictly cryptic subset"
KEEP = ("accession", "apo", "apo_chain", "holo", "holo_chain", "ligand", "ligand_mw", "ambiguous_ligand", "apo_date",
        "holo_date", "apo_res", "identity", "n_site_residues", "site_residues", "apo_mean_p")
ENTRIES = [{k: m[k] for k in KEEP} for m in M]
N = len(ENTRIES)
assert len({(e["apo"], e["apo_chain"]) for e in ENTRIES}) == N, "one chain per entry pair"
print(f"manifest {MAN.name}: {N} chains")

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase333" / "build_nb333a.py"), str(tmp), "--gpu"],
               check=True, capture_output=True)
nb = json.load(open(tmp / "333agpu" / "phase333a_prospective_featurize.ipynb"))
cells = nb["cells"]


def src(i):
    return cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])


def find(key):
    return next(i for i in range(len(cells)) if key in src(i))


def rep(s, old, new, n=1):
    assert s.count(old) == n, (old, s.count(old))
    return s.replace(old, new)


cells[0]["source"] = ("# Phase 336c - featurize the Phase 336 mined cryptic chains into the training graph schema\n\n"
                      f"{N} strictly cryptic chains mined from the whole X-ray PDB in Phase 336b, homology-clean at 30% "
                      "identity against CryptoBench, every reported evaluation set and all 731 Phase 333 accessions, and "
                      "non-redundant at 30% identity among themselves. Site labels are apo-chain residues within 4.5 A "
                      "heavy-atom distance of the holo ligand, the cutoff recovered in Phase 333 stage 2a. Crypticity is the "
                      "apo half of the Phase 325 rule at the Phase 327b threshold 0.06255. Featurizer and screen 1 are "
                      "Phase 333a's, unchanged. No model is involved in this notebook.\n")

i = find("ENTRIES_JSON = ")
cells[i]["source"] = "ENTRIES_JSON = %s" % repr(json.dumps(ENTRIES))

i = find("assert len(entries) ==")
t = src(i)
t = rep(t, 'assert len(entries) == 65 and len({(e["apo"], e["apo_chain"]) for e in entries}) == 65',
        f'assert len(entries) == {N} and len({{(e["apo"], e["apo_chain"]) for e in entries}}) == {N}')
cells[i]["source"] = t

i = find("PRE-REGISTERED PIPELINE GUARD")
cells[i]["source"] = rep(src(i), "of 65 chains survive screen 1", f"of {N} chains survive screen 1")

i = find("phase333a_prospective_graphs.pt")
t = src(i)
t = rep(t, 'WORK / "phase333a_manifest.json"', 'WORK / "phase336c_manifest.json"')
t = rep(t, 'WORK / "phase333a_prospective_graphs.pt"', 'WORK / "phase336c_graphs.pt"')
t = rep(t, 'print("saved -> phase333a_prospective_graphs.pt, phase333a_manifest.json")',
        'print("saved -> phase336c_graphs.pt, phase336c_manifest.json")')
cells[i]["source"] = t

i = find("Cell 2 - The frozen")
cells[i]["source"] = f"## Cell 2 - The {N}-chain mined manifest, and the apo structures from RCSB"

i = find("prospective chains: {len(entries)}")
cells[i]["source"] = rep(src(i), 'print(f"prospective chains: {len(entries)}',
                         'print(f"mined cryptic chains: {len(entries)}')

d = ROOT_OUT / SLUG
d.mkdir(parents=True, exist_ok=True)
o = d / "phase336c_featurize.ipynb"
o.write_text(json.dumps(nb, indent=1) + "\n")
meta = {"id": "blackpearls1/phase336c-expansion-featurize", "title": "Phase336c Expansion Featurize",
        "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b"],
        "machine_shape": "NvidiaTeslaT4"}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o)
