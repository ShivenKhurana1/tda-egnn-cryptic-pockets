#!/usr/bin/env python3
"""Phase 333 stage 2a: recover CryptoBench's own ligand-contact cutoff instead of guessing one.
For CryptoBench entries whose holo mmCIF is already on disk, recompute the set of holo-chain residues with any heavy atom
within d of the named ligand copy, and score that against the entry's published holo_pocket_selection. The cutoff that
reproduces their labels is the rule the new prospective pairs must be labelled with.
usage: calib_site_rule.py <bioproj_root> <n_entries>"""
import json, sys, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
from Bio.PDB import MMCIFParser
warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]); NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 60
CP = ROOT / "cryptic-pocket"; HOLO = CP / "phase167_holo"
DS = json.load(open(CP / "phase276/cryptobench_dataset.json"))
P = MMCIFParser(QUIET=True)
CUTS = [4.3, 4.4, 4.5, 4.6, 4.7]

rows = []
for apo_pdb, entries in DS.items():
    for e in entries:
        f = HOLO / f"{e['holo_pdb_id']}.cif"
        if f.exists(): rows.append((apo_pdb, e, f))
print(f"{len(rows)} CryptoBench entries have their holo structure on disk; using {min(NMAX,len(rows))}", flush=True)
rows = rows[:NMAX]

stats = {c: {"exact": 0, "jac": [], "miss": [], "extra": []} for c in CUTS}
used = 0
for apo_pdb, e, f in rows:
    try: st = P.get_structure("h", str(f))[0]
    except Exception: continue
    lig_name, lig_idx, lig_ch = e["ligand"], str(e["ligand_index"]), e["ligand_chain"]
    lat = []
    for ch in st:
        if ch.id != lig_ch: continue
        for res in ch:
            if res.get_resname().strip() != lig_name.strip(): continue
            if str(res.id[1]) != lig_idx: continue
            lat += [a.coord for a in res if a.element != "H"]
    if not lat: continue
    lat = np.asarray(lat)
    try: prot = st[e["holo_chain"]]
    except KeyError: continue
    truth = {s.split("_", 1)[1] for s in e["holo_pocket_selection"] if s.startswith(e["holo_chain"] + "_")}
    if not truth: continue
    ids, coords = [], []
    for res in prot:
        if not res.id[0].strip() == "" : continue          # standard residues only, skip hetero
        at = [a.coord for a in res if a.element != "H"]
        if not at: continue
        ids.append(str(res.id[1])); coords.append(np.asarray(at))
    if not ids: continue
    dmin = np.array([np.sqrt(((c[:, None, :] - lat[None, :, :]) ** 2).sum(-1)).min() for c in coords])
    used += 1
    for c in CUTS:
        pred = {i for i, dd in zip(ids, dmin) if dd <= c}
        inter = len(pred & truth); union = len(pred | truth)
        stats[c]["exact"] += int(pred == truth)
        stats[c]["jac"].append(inter / union if union else 1.0)
        stats[c]["miss"].append(len(truth - pred)); stats[c]["extra"].append(len(pred - truth))
print(f"scored {used} entries\n")
print(f"{'cutoff':>7} {'exact match':>12} {'mean Jaccard':>13} {'median missed':>14} {'median extra':>13}")
for c in CUTS:
    s = stats[c]
    if not s["jac"]: continue
    print(f"{c:>7.1f} {s['exact']/used:>11.0%} {np.mean(s['jac']):>13.3f} {np.median(s['miss']):>14.1f} {np.median(s['extra']):>13.1f}")
