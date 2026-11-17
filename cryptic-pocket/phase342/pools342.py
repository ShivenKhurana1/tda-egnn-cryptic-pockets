"""Phase 342 helper: rebuild Phase 338's union candidate pools and keep each pocket's residue indices, which Phase 338 did not
store and which the retrieval features need. The feature code is Phase 331's and the pool rule is Phase 338's, both imported
rather than copied; the only additions are `idx` and taking the chain sequences from chains342.json instead of the staged mmCIF
files, which is the same string by construction. The rebuild is checked against Phase 338's stored pools: same pockets, same hit
flags, same features, or the script stops.

usage: python3 pools342.py <p327_records.pkl> <chains342.json> <p338_feats.pkl> <out.pkl> [workers]
"""
import json
import multiprocessing as mp
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

CP = Path(__file__).resolve().parents[1]
REC, CHAINS, REF, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
NW = int(sys.argv[5]) if len(sys.argv) > 5 else 4
sys.argv = [sys.argv[0], REC]
sys.path.insert(0, str(CP / "phase331")); sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase283"))
import features331 as F                                        # noqa: E402
from pockets327 import p2rank_pockets                          # noqa: E402

MERGE, KGROW, DGROW, NGROW = 0.5, 100, 12.0, 10


def merge(cand):
    out = []
    for q in sorted(cand, key=lambda z: -z["score"]):
        a = set(q["idx"].tolist())
        if any(len(a & set(k["idx"].tolist())) / len(a | set(k["idx"].tolist())) >= MERGE for k in out):
            continue
        out.append(q)
    return out


def one(i):
    r = F.R[i]; at = np.concatenate(r["per"]); tree = cKDTree(at); vox = F.grid_voxels(at)
    cen0 = at.mean(0); rg = np.sqrt(((at - cen0) ** 2).sum(1).mean()); seq = r.get("seq")
    grown = F.pockets(r["p"], r["cen"], "grow", KGROW, DGROW)[:NGROW]
    p2 = p2rank_pockets(r, False)
    for q in grown:
        q["src"], q["p2idx"] = 0, -1
    for k, q in enumerate(p2):
        q["src"], q["p2idx"] = 1, k
        q["score"] = float(r["p"][q["idx"]].sum())
    pk = merge(grown + p2); J = F.judge(r, pk); rows = []
    for k, (q, j) in enumerate(zip(pk, J)):
        g = q["idx"]; pa = np.concatenate([r["per"][x] for x in g]); v = F.site_voxel_count(vox, pa, 4.0)
        f = dict(lsum=float(np.log(max(q["score"], 1e-12))), mean=float(r["p"][g].mean()), max=float(r["p"][g].max()),
                 lsize=float(np.log(len(g))), rank=k, rel=float(q["score"] / max(pk[0]["score"], 1e-12)), vox=v,
                 vox_atom=v / len(pa), depth=float(np.linalg.norm(q["centre"] - cen0) / rg),
                 nbr=len(tree.query_ball_point(q["centre"], 10.0)), p2r_mean=float(r["p2r"][g].mean()),
                 p2r_max=float(r["p2r"][g].max()), src=float(q["src"]), p2rank=float(q["p2idx"]))
        for c, s in F.CLS.items():
            f[c] = float(np.mean([seq[x] in s for x in g])) if seq else 0.0
        rows.append(dict(f=f, hit=bool(j["dcc"] <= 8), dcc=float(j["dcc"]), n=int(j["n"]), n_site=int(j["n_site"]),
                         idx=[int(x) for x in g]))
    return i, rows


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    R = pickle.load(open(REC, "rb"))
    M = json.load(open(CHAINS))
    for r in R:
        r["seq"] = M[r["key"]]["seq"]
        assert len(r["seq"]) == len(r["p"]), r["key"]
    F.R = R
    with ProcessPoolExecutor(NW, mp_context=mp.get_context("fork")) as ex:
        res = dict(ex.map(one, range(len(R)), chunksize=4))
    T = [dict(key=r["key"], group=r["group"], source=r["source"], label=r["label"], pockets=res[i],
              p20=float(r["y"][np.argsort(-r["p"])[:20]].sum())) for i, r in enumerate(R)]

    ref = {t["key"]: t for t in pickle.load(open(REF, "rb"))}
    nbad = 0
    for t in T:
        a, b = t["pockets"], ref[t["key"]]["pockets"]
        if len(a) != len(b) or any(x["hit"] != y["hit"] for x, y in zip(a, b)) or \
           any(abs(x["f"][c] - y["f"][c]) > 1e-6 for x, y in zip(a, b) for c in y["f"]):
            nbad += 1
    assert nbad == 0, f"the rebuild does not reproduce Phase 338's pools on {nbad} chains"
    ex_strict = np.mean([any(p["hit"] for p in t["pockets"]) for t in T if t["group"] == "strict"])
    print(f"rebuilt pools reproduce Phase 338 exactly on all {len(T)} chains; strict existence {ex_strict:.3f}; "
          f"pockets {sum(len(t['pockets']) for t in T)}")
    pickle.dump(T, open(OUT, "wb")); print("wrote", OUT)
