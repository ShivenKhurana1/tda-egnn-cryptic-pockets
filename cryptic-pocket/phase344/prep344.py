"""Phase 344 data step: all 65 Phase 333 prospective chains (minus any over 500 residues) packaged for the probe co-folding
kernels. Each carries the parsed apo sequence, the true site residues, the apo residue centroids and ECLIPSE's own candidate
pockets, so the paired comparison is computed inside the kernel. The true ligand is recorded for reporting only; the probes are
fixed in prereg344.md and are the same for every protein.

usage: python3 prep344.py <preds_allavg.pt> <apodir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P333 = HERE.parent / "phase333"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.pockets import group_pockets        # noqa: E402
from crypticpocket.structure import chain_parse        # noqa: E402

PREDS, APODIR, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
MAXLEN = 500
A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
X = A[0]["prospective"]
ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in sorted(A)], 0) for k in X}
M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}
S = {f["apo"] + "_" + f["apo_chain"]: f for f in json.load(open(P333 / "final333_strict.json"))}
H = json.load(open(P333 / "phase333b_homology.json"))["tier"]
PRIMARY = {r["key"] for r in json.load(open(P333 / "phase333_summary.json"))["rows"]}

out, skipped = {}, []
for k in sorted(X):
    m = M[k]; pid, cid = m["pdb_id"].lower(), m["chain"]
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), None)
    if f is None:
        skipped.append((k, "no apo file")); continue
    a = chain_parse(f, cid)
    if len(a["per"]) != len(X[k]["y"]):
        skipped.append((k, "length mismatch")); continue
    if len(a["seq"]) > MAXLEN:
        skipped.append((k, f"{len(a['seq'])} residues, over the {MAXLEN} cap")); continue
    y = X[k]["y"].astype(bool); p = ens[k]
    cen = np.stack([z.mean(0) for z in a["per"]])
    sc = cen[y].mean(0)
    pk = group_pockets(p, cen)[:3]
    out[k] = dict(seq=a["seq"], n=len(a["seq"]), ligand=S[k]["ligand"], holo=S[k]["holo"], holo_date=S[k]["holo_date"],
                  uniprot=m["uniprot"], primary=bool(k in PRIMARY), pool_late=bool(H[k]["pool_late"]),
                  site=[int(i) for i in np.where(y)[0]],
                  centroids=[[round(float(x), 3) for x in c] for c in cen],
                  eclipse=[dict(rank=i + 1, distance=round(float(np.linalg.norm(q["centre"] - sc)), 2),
                                hit=bool(np.linalg.norm(q["centre"] - sc) < 8.0)) for i, q in enumerate(pk)])
json.dump(out, open(OUT, "w"))
e1 = np.mean([out[k]["eclipse"][0]["hit"] for k in out])
e3 = np.mean([any(q["hit"] for q in out[k]["eclipse"]) for k in out])
ln = sorted(v["n"] for v in out.values())
print(f"{len(out)} chains packaged; skipped {skipped}")
print(f"lengths {ln[0]} to {ln[-1]}, median {ln[len(ln) // 2]}; "
      f"{sum(v['primary'] for v in out.values())} are in the Phase 333 primary set")
print(f"ECLIPSE on these: success@1 {e1:.3f}, success@3 {e3:.3f}")
