"""Phase 340 stage 1b: could the fix even be applied. Stage 1 asked how much of each site sits on another chain in the HOLO
structure; this asks whether that partner chain is present in the APO structure the tool is actually given, and whether it comes
near the site. If the apo entry is a monomer, assembly-aware inference has nothing to add no matter how interfacial the site is.

For every prospective chain: the number of protein chains in the apo entry, and the number of residues of other chains within 6 A
of the labelled site residues.

usage: python3 apoassembly340.py <phase340_interface.json> <apodir> <out.json>
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
P333 = HERE.parent / "phase333"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.structure import chain_parse        # noqa: E402

R = json.load(open(sys.argv[1]))["rows"]
APODIR, OUT = Path(sys.argv[2]), sys.argv[3]
NEAR = 6.0
M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}
par = MMCIFParser(QUIET=True)
PREDS = None

out = []
for r in R:
    k = r["key"]; m = M[k]
    pid, cid = m["pdb_id"].lower(), m["chain"]
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), None)
    if f is None:
        continue
    a = chain_parse(f, cid)
    site = {int(z) for z in m["site_residues"]}
    sel = [i for i, d in enumerate(a["ids"]) if d["resnum"] in site]
    if not sel:
        continue
    S = np.concatenate([a["per"][i] for i in sel])
    with gzip.open(f, "rt") as fh:
        st = par.get_structure(pid, fh)[0]
    coords, owner = [], []
    nchain = 0
    for ch in st:
        res = [x for x in ch if is_aa(x)]
        if not res:
            continue
        nchain += 1
        if ch.id == cid:
            continue
        for x in res:
            for at in x:
                if at.element != "H":
                    coords.append(at.coord); owner.append((ch.id, x.id))
    if coords:
        got = {owner[i] for j in cKDTree(np.asarray(coords)).query_ball_point(S, NEAR) for i in j}
    else:
        got = set()
    out.append(dict(key=k, external_fraction=r["external_fraction"], hit3=r["hit3"], auc=r["auc"],
                    apo_protein_chains=nchain, partner_residues_near_site=len(got),
                    partner_chains_near_site=sorted({c for c, _ in got})))
    print(f"{k:9s} ext {r['external_fraction']:4.2f}  apo chains {nchain:2d}  partner residues within {NEAR:.0f} A of the site:"
          f" {len(got):3d} {sorted({c for c, _ in got})}")

hi = [o for o in out if o["external_fraction"] >= 0.25]
usable = [o for o in hi if o["partner_residues_near_site"] >= 3]
print(f"\n{len(out)} chains; interfacial (holo) {len(hi)}; of those, with a partner chain near the site in the APO entry too:"
      f" {len(usable)}")
print("apo entries that are monomers:", sum(1 for o in out if o["apo_protein_chains"] == 1), "of", len(out))
json.dump(dict(near=NEAR, rows=out, n_interfacial=len(hi), n_fixable=len(usable)), open(OUT, "w"), indent=1)
print("wrote", OUT)
