#!/usr/bin/env python3
"""Phase 326b: are the "decoy pockets" real binding sites? For CryptoBench test chains with the Phase 290 ligand-contact cache, the share
of top-20 residues in each Phase 326 category that contact a ligand (non-additive HETATM within 4.5 A) in another deposited X-ray
structure of the same protein, against the same share over all non-site residues. Misses (no site residue in the top 20) vs hits.
usage: decoy_evidence326.py <phase322e_all_preds.pt>"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import chain_parse  # noqa: E402
E = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]
MT = json.load(open(CP / "phase292/motion_targets.json"))
def dep(v): return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)
acc = {}
n = 0
for k in sorted(E[0]["test"]):
    f = CP / f"ensemble/cache/{k[0]}_{k[1]}.npz"
    if not f.exists(): continue
    z = np.load(f, allow_pickle=True); y = E[0]["test"][k]["y_main"].astype(bool); yu = E[0]["test"][k]["y"].astype(bool)
    lig = z["lig"] if z["lig"].ndim == 2 else np.zeros((0, len(y)), bool)
    if lig.shape[1] != len(y) or not y.any(): continue
    lig = lig.any(0)
    c = chain_parse(CP / f"phase325/stage/{k[0]}.cif", k[1]); ids = [f"{i['resnum']}{i['icode']}" for i in c["ids"]]
    if len(ids) != len(y): continue
    R = {}
    for r in csv.DictReader(open(CP / f"phase325/p2rank_out/{k[0]}.cif_residues.csv"), skipinitialspace=True):
        r = {a.strip(): b.strip() for a, b in r.items()}
        if r["chain"] == k[1]: R[r["residue_label"]] = int(r["pocket"])
    pk = np.array([R.get(i, 0) for i in ids]); site_pk = set(pk[y & (pk > 0)].tolist())
    rim = ~y & np.isfinite(cKDTree(c["ca"][y]).query(c["ca"], distance_upper_bound=6.0)[0])
    decoy = (pk > 0) & ~np.isin(pk, list(site_pk)) & ~rim & ~y
    other = ~y & ~rim & ~decoy
    p = np.mean([dep(E[s]["test"][k]) for s in E], 0); top = np.argsort(-p)[:20]
    g = "miss" if not y[top].any() else "hit"; n += 1
    for name, m in (("decoy", decoy), ("other", other), ("all non-site", ~y)):
        a = acc.setdefault((g, name), [0, 0, 0, 0, 0]); t = np.zeros(len(y), bool); t[top] = True
        a[0] += int((t & m).sum()); a[1] += int((t & m & lig).sum()); a[2] += int(m.sum()); a[3] += int((m & lig).sum()); a[4] += int((t & m & yu).sum())
print("test chains with the ligand-contact cache:", n)
for (g, name), a in sorted(acc.items()):
    print(f"  {g:4s} {name:13s}: top-20 residues {a[0]:4d}, contact a ligand elsewhere {a[1] / max(a[0], 1):.0%} (chance {a[3] / max(a[2], 1):.0%}); "
          f"inside another CryptoBench pocket (union label) {a[4] / max(a[0], 1):.0%}")
