"""Phase 340 stage 1: how much of each prospective site lies on a chain the model never sees, and does it cost anything. No model
is run. For every one of the 65 Phase 333 chains, the ligand copy that touches the labelled chain most is found in the holo
structure, its contacts within 4.5 A (the project's site cutoff) are split into residues on the labelled chain and residues on
other polymer chains, and the resulting external fraction is joined to the per-protein AUC and the Phase 327 top-3 pocket outcome.

Gate, fixed in scope340.md before this ran: at least 12 chains above an external fraction of 0.25, and top-3 pocket success on
that group at least 0.15 below the rest with the difference interval excluding zero.

usage: python3 interface340.py <preds_allavg.pt> <apodir> <holocache> <out.json>
"""
import gzip
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree
from Bio.PDB.Polypeptide import is_aa
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
P333 = HERE.parent / "phase333"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.pockets import group_pockets        # noqa: E402
from crypticpocket.structure import chain_parse        # noqa: E402

PREDS, APODIR, HOLO, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
HOLO.mkdir(parents=True, exist_ok=True)
CUT, HITR, SPLIT = 4.5, 8.0, 0.25

A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
X = A[0]["prospective"]
ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in sorted(A)], 0) for k in X}
M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}
S = {f["apo"] + "_" + f["apo_chain"]: f for f in json.load(open(P333 / "final333_strict.json"))}
P2 = json.load(open(P333 / "p2rank333.json"))
par = MMCIFParser(QUIET=True)

rows = []
for k in sorted(X):
    f, m = S[k], M[k]
    y = X[k]["y"].astype(bool); p = ens[k]
    q = np.array([P2.get(k, {}).get(str(x), 0.0) for x in X[k]["resnums"]])
    hp, hc, lig = f["holo"].lower(), f["holo_chain"], f["ligand"]
    path = HOLO / f"{hp}.cif.gz"
    if not path.exists():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{hp.upper()}.cif.gz", path)
    with gzip.open(path, "rt") as fh:
        st = par.get_structure(hp, fh)[0]
    copies = [r for ch in st for r in ch if r.get_resname() == lig]
    if not copies:
        print(f"{k}: ligand {lig} not found in {hp}, skipped"); continue
    # one KD-tree over every protein heavy atom in the entry, so a ribosome costs the same as a monomer
    coords, owner = [], []
    for ch in st:
        for r in ch:
            if not is_aa(r) or r.get_resname() == lig:
                continue
            for a in r:
                if a.element != "H":
                    coords.append(a.coord); owner.append((ch.id, r.id))
    tree = cKDTree(np.asarray(coords))
    best = None
    for r0 in copies:
        L = np.array([a.coord for a in r0 if a.element != "H"])
        got = {owner[i] for j in tree.query_ball_point(L, CUT) for i in j}
        own = sum(1 for c, _ in got if c == hc)
        other = len(got) - own
        if best is None or own > best[0]:
            best = (own, other, sorted({c for c, _ in got if c != hc}))
    own, other, ch_other = best
    ext = other / (own + other) if own + other else 0.0

    pid, cid = m["pdb_id"].lower(), m["chain"]
    ap = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), None)
    hit = None
    if ap is not None:
        a = chain_parse(ap, cid)
        if len(a["per"]) == len(y):
            cen = np.stack([z.mean(0) for z in a["per"]])
            pk = group_pockets(p, cen)[:3]
            hit = bool(any(np.linalg.norm(z["centre"] - cen[y].mean(0)) < HITR for z in pk))
    rows.append(dict(key=k, uniprot=m["uniprot"], holo=f"{f['holo']}_{hc}", ligand=lig, own=own, other=other,
                     external_fraction=round(ext, 3), partner_chains=ch_other, n_site=int(y.sum()),
                     auc=round(float(roc_auc_score(y, p)), 3), p2rank_auc=round(float(roc_auc_score(y, q)), 3),
                     hit3=hit))
    print(f"{k:9s} ext {ext:4.2f} ({other:2d} of {own + other:2d} on {ch_other or 'no other chain'})"
          f"  AUC {rows[-1]['auc']:.3f}  hit@3 {hit}")

rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], z)) for z in (2.5, 97.5)]

hi = [r for r in rows if r["external_fraction"] >= SPLIT]
lo = [r for r in rows if r["external_fraction"] < SPLIT]
res = dict(n=len(rows), split=SPLIT, n_interfacial=len(hi), rows=rows)
print(f"\n{len(rows)} chains; external fraction >= {SPLIT}: {len(hi)}; median external fraction"
      f" {np.median([r['external_fraction'] for r in rows]):.3f}")
for name, sel in (("interfacial", hi), ("single chain", lo)):
    a = [r["auc"] for r in sel]; h = [r["hit3"] for r in sel if r["hit3"] is not None]
    res[name.replace(" ", "_")] = dict(n=len(sel), auc=float(np.mean(a)), auc_ci=ci(a),
                                       n_scored=len(h), success3=float(np.mean(h)) if h else None,
                                       success3_ci=ci(h) if h else None)
    print(f"{name:13s} n {len(sel):2d}  AUC {np.mean(a):.3f} CI {ci(a)[0]:.3f}-{ci(a)[1]:.3f}"
          f"  top-3 success {np.mean(h):.3f} CI {ci(h)[0]:.3f}-{ci(h)[1]:.3f} (n {len(h)})")
for key, lab in (("hit3", "top-3 success"), ("auc", "AUC")):
    a = np.array([r[key] for r in hi if r[key] is not None], float)
    b = np.array([r[key] for r in lo if r[key] is not None], float)
    d = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(5000)]
    dci = [float(np.percentile(d, z)) for z in (2.5, 97.5)]
    res[f"diff_{key}"] = dict(difference=float(a.mean() - b.mean()), ci=dci)
    print(f"interfacial minus single chain, {lab}: {a.mean() - b.mean():+.3f} CI {dci[0]:+.3f} to {dci[1]:+.3f}")

g1 = len(hi) >= 12
g2 = res["diff_hit3"]["difference"] <= -0.15 and res["diff_hit3"]["ci"][1] < 0
res["gate"] = dict(count_ok=bool(g1), deficit_ok=bool(g2), pass_=bool(g1 and g2))
print(f"\nGATE: at least 12 interfacial {g1} ({len(hi)}); deficit at least 0.15 with interval below zero {g2}"
      f"  -> stage 2 {'RUNS' if g1 and g2 else 'DOES NOT RUN'}")
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
