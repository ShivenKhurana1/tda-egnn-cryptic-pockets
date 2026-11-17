"""Phase 343 data step: the 20 shortest chains of the Phase 333 primary 28, packaged for the co-folding kernel. Each carries the
parsed apo sequence (what Boltz-2 is given), the holo ligand's CCD code, the true site residue indices, the apo residue centroids
(for the Phase 327 hit criterion) and ECLIPSE's own candidate pockets on the same chain, so the comparison is paired inside the
kernel with no later bookkeeping.

usage: python3 prep343.py <preds_allavg.pt> <apodir> <out.json>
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
N_TAKE = 20
A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
X = A[0]["prospective"]
ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in sorted(A)], 0) for k in X}
M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}
S = {f["apo"] + "_" + f["apo_chain"]: f for f in json.load(open(P333 / "final333_strict.json"))}
ROWS = {r["key"]: r for r in json.load(open(P333 / "phase333_summary.json"))["rows"]}      # the primary 28

cand = []
for k in ROWS:
    m = M[k]; pid, cid = m["pdb_id"].lower(), m["chain"]
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), None)
    if f is None:
        continue
    a = chain_parse(f, cid)
    if len(a["per"]) != len(X[k]["y"]):
        continue
    cand.append((len(a["seq"]), k, a))
cand.sort()
take = cand[:N_TAKE]
print(f"{len(cand)} of {len(ROWS)} primary chains parse; taking the {len(take)} shortest, "
      f"lengths {take[0][0]} to {take[-1][0]}")

out = {}
for n, k, a in take:
    y = X[k]["y"].astype(bool); p = ens[k]
    cen = np.stack([z.mean(0) for z in a["per"]])
    sc = cen[y].mean(0)
    pk = group_pockets(p, cen)[:3]
    out[k] = dict(seq=a["seq"], n=n, ligand=S[k]["ligand"], holo=S[k]["holo"], holo_date=S[k]["holo_date"],
                  uniprot=M[k]["uniprot"], site=[int(i) for i in np.where(y)[0]],
                  centroids=[[round(float(x), 3) for x in c] for c in cen],
                  eclipse=[dict(rank=i + 1, idx=[int(j) for j in q["idx"]],
                                distance=round(float(np.linalg.norm(q["centre"] - sc)), 2),
                                hit=bool(np.linalg.norm(q["centre"] - sc) < 8.0)) for i, q in enumerate(pk)],
                  auc=ROWS[k]["auc"], p2rank_auc=ROWS[k]["p2rank"])
    print(f"  {k:9s} {n:4d} residues, ligand {out[k]['ligand']:6s} holo {out[k]['holo']} {out[k]['holo_date']}, "
          f"ECLIPSE hit@1 {out[k]['eclipse'][0]['hit']} hit@3 {any(q['hit'] for q in out[k]['eclipse'])}")
json.dump(out, open(OUT, "w"))
e1 = np.mean([out[k]["eclipse"][0]["hit"] for k in out])
e3 = np.mean([any(q["hit"] for q in out[k]["eclipse"]) for k in out])
print(f"\nECLIPSE on these {len(out)}: success@1 {e1:.3f}, success@3 {e3:.3f}; wrote {OUT}")


def add_smiles(path):
    """Boltz's bundled chemical dictionary stops at its 2023 cutoff, so the newest ligand codes here (A1CA9, A1JKP and the rest)
    would not resolve. Every ligand is therefore passed as SMILES from the RCSB chemical component entry."""
    import urllib.request
    d = json.load(open(path))
    for k, v in d.items():
        code = v["ligand"]
        with urllib.request.urlopen(f"https://data.rcsb.org/rest/v1/core/chemcomp/{code}") as f:
            c = json.load(f)
        s = c.get("rcsb_chem_comp_descriptor", {})
        smi = s.get("SMILES_stereo") or s.get("SMILES")
        if not smi:
            cand = [x for x in c.get("pdbx_chem_comp_descriptor", []) if x.get("type", "").startswith("SMILES")]
            smi = next((x["descriptor"] for x in cand), None)
        v["smiles"] = smi
        v["ligand_name"] = c.get("chem_comp", {}).get("name")
        print(f"  {k:9s} {code:6s} {('ok ' + smi[:60]) if smi else 'NO SMILES'}")
    json.dump(d, open(path, "w"))
    print("ligands with SMILES:", sum(1 for v in d.values() if v.get("smiles")), "of", len(d))


if len(sys.argv) > 4 and sys.argv[4] == "--smiles":
    add_smiles(OUT)
