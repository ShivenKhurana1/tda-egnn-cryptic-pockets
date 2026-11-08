#!/usr/bin/env python3
"""Phase 322d: AlphaFold DB models for the external evaluation sets (data step, CPU), so every reported number can use the deployed
inference of Phase 322c (mean over apo, ligand-free PDB siblings and the AlphaFold model). Same code and rules as Phase 322a (every entry of
the accession tried, the one mapping the most residues kept, >= 80% of residues and of site residues, Kabsch for unmapped, Phase 48
structure recompute, per-residue pLDDT stored), applied to Phase 321e's attachment of the 34 PocketMiner chains, the 98 cryptic-site
benchmark chains and the 48 Phase 313b prospective chains (accessions as in 321e: benchmark table, CryptoBank manifest, RCSB mapping for
PocketMiner). No release cutoff applies to a predicted model: AlphaFold DB models carry no ligand and no site annotation, and the models
used (AlphaFold DB v4 and later, trained on PDB entries released before 2021-09-30) predate every prospective holo structure (released
2024-07-01 or later), so the prospective set remains prospective. Output phase322d_afdb_external.pt (Phase 321a record format, keys
"<pdb>_<chain>", plus a key -> set map), phase322d_summary.json. usage: build_nb322d.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "322d"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase321" / "build_nb321e.py"), str(tmp)], check=True, capture_output=True)
subprocess.run([sys.executable, str(HERE / "build_nb322a.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "321e" / "phase321e_siblings_external.ipynb")); cells = nb["cells"]
a_cells = json.load(open(tmp / "322a" / "phase322a_afdb.ipynb"))["cells"]
text = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
src = lambda i: text(cells[i])
def rep(s, old, new):
    assert s.count(old) == 1, old[:90]
    return s.replace(old, new)
assert "candidate entries per UniProt" in src(5) and "per chain: parse, map" in src(6) and "apo recompute check" in src(7)
assert "AlphaFold DB entries per UniProt" in text(a_cells[5]) and "map every AlphaFold model" in text(a_cells[6])
cells[0]["source"] = "# Phase 322d - AlphaFold DB models for the external sets (PocketMiner, cryptic-site benchmark, prospective), Phase 322a rules\n"

# ---- cell 5: Phase 322a's AlphaFold DB query and download, over the external chains' accessions ----
s = text(a_cells[5])
s = rep(s, "UNIS = sorted({UNI[str(d.pdb_id).lower()] for d in CB})", "UNIS = sorted({a for a in UNI.values() if a})")
s = rep(s, "(phase322a; python-urllib)", "(phase322d; python-urllib)")
s = rep(s, 'S321 = json.load(open(locate("phase321a_summary.json")))["stats"]', 'S321 = json.load(open(locate("phase321e_summary.json")))["stats"]')
cells[5]["source"] = s

# ---- cell 6: Phase 322a's per-chain mapping; apo structures are the ones Phase 321e attached; accession per (pdb, chain) ----
s = text(a_cells[6])
s = rep(s, '''with ThreadPoolExecutor(16) as ex: PATHS = dict(ex.map(fetch, sorted({str(d.pdb_id).lower() for d in CB})))
print(f"apo structures fetched {sum(p is not None for p in PATHS.values())}/{len(PATHS)} [{(time.time()-t0)/60:.1f}m]")''',
        '''PATHS = dict(APO_PATHS); print(f"apo structures attached by the Phase 321e setup: {len(PATHS)}")''')
s = rep(s, "def process(pid, cid, y):", "def process(pid, cid, y, acc):")
s = rep(s, "    for e in AFE[UNI[pid]]:", "    for e in (AFE.get(acc, []) if acc else []):")
s = rep(s, "n_cand=len(AFE[UNI[pid]])", "n_cand=(len(AFE.get(acc, [])) if acc else 0)")
s = rep(s, "delayed(process)(str(d.pdb_id).lower(), str(d.chain_id), d.y.numpy()) for d in CB)",
        "delayed(process)(d.apo_uid, d.apo_cid, d.y.numpy(), UNI[(str(d.pdb_id).lower(), str(d.chain_id))]) for d in CB)")
s = rep(s, 'for sp in ("train", "val", "test"):\n    ks = [(str(d.pdb_id).lower(), str(d.chain_id)) for d in CB if d.split == sp]',
        'for sp in ("pocketminer", "csb_cryptic", "prospective"):\n    ks = [(str(d.pdb_id).lower(), str(d.chain_id)) for d in CB if d.ext_set == sp]')
cells[6]["source"] = s

# ---- cell 7: Phase 321e's feature/save cell with Phase 322a's extra fields and the 322d file names ----
t = src(7)
t = rep(t, 'OUT.setdefault(k, []).append(dict(sib=s["sib"], res=s["res"], n_map=s["n_map"], n_site_map=s["n_site_map"], rmsd_all=s["rmsd_all"], rmsd_site=s["rmsd_site"],',
        'OUT.setdefault(k, []).append(dict(sib=s["sib"], res=s["res"], n_map=s["n_map"], n_site_map=s["n_site_map"], rmsd_all=s["rmsd_all"], rmsd_site=s["rmsd_site"],\n'
        '                                      plddt_mean=s["plddt_mean"], plddt_site=s["plddt_site"], plddt=torch.from_numpy(s["plddt"]).half(),')
t = rep(t, '("sib", "res", "n_map", "n_site_map", "rmsd_all", "rmsd_site")', '("sib", "res", "n_map", "n_site_map", "rmsd_all", "rmsd_site", "plddt_mean", "plddt_site")')
t = rep(t, 'WORK / "phase321e_siblings.pt"', 'WORK / "phase322d_afdb_external.pt"')
t = rep(t, 'WORK / "phase321e_summary.json"', 'WORK / "phase322d_summary.json"')
t = rep(t, 'print("saved phase321e_siblings.pt, phase321e_summary.json")', 'print("saved phase322d_afdb_external.pt, phase322d_summary.json")')
t = rep(t, "rules=dict(max_sib=MAX_SIB, max_cand=MAX_CAND, min_map=MIN_MAP, lig_atoms=LIG_ATOMS, lig_dist=LIG_DIST)", "rules=dict(min_map=MIN_MAP, source=\"AlphaFold DB, best-mapping entry per accession\")")
cells[7]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase322d_afdb_external.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "321e" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase322d-afdb-external", title="Phase322d Afdb External", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase321e-siblings-external"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
