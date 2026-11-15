"""Phase 338 candidate pockets and features: the Phase 337 union pool, with Phase 331's feature code imported rather than copied so
the probability, burial, depth, composition and P2Rank columns are the same code that produced Phase 331's result.
Two columns are added because the pool is now heterogeneous: src (0 grown, 1 P2Rank) and p2rank (P2Rank's own pocket index, -1 for
grown). rank and rel are redefined over the unified summed-probability ordering, the grown-only ordering having stopped covering
the pool. Nothing is retrained; the per-residue model is not touched.
usage: python3 features338.py <p327_records.pkl> <out.pkl>
"""
import inspect
import multiprocessing as mp
import pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

CP = Path(__file__).resolve().parents[1]
REC, OUT = sys.argv[1], sys.argv[2]
# features331.py and pockets327.py both read a records path from sys.argv[1] at import; hand them exactly that.
sys.argv = [sys.argv[0], REC]
sys.path.insert(0, str(CP / "phase331")); sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase283"))
import features331 as F                                      # noqa: E402
from pockets327 import p2rank_pockets                         # noqa: E402

_s = inspect.getsource(F.one)
assert F.CLS["hyd"] == set("AVILMFWC"), F.CLS
assert all(c in _s for c in ("vox_atom", "depth=", "p2r_mean", "site_voxel_count")), "Phase 331's feature code moved"
MERGE = 0.5          # Phase 337 stage 1b merge rule
KGROW, DGROW, NGROW = 100, 12.0, 10


def merge(cand):
    """Phase 337 stage 1b: drop a candidate whose residue-index Jaccard with a better-scoring kept one is at least MERGE."""
    out = []
    for q in sorted(cand, key=lambda z: -z["score"]):
        a = set(q["idx"].tolist())
        if any(len(a & set(k["idx"].tolist())) / len(a | set(k["idx"].tolist())) >= MERGE for k in out): continue
        out.append(q)
    return out


def one(i):
    """Phase 331's one(), with the union pool in place of the grown-only pool and the two pool columns added."""
    r = F.R[i]; at = np.concatenate(r["per"]); tree = cKDTree(at); vox = F.grid_voxels(at)
    cen0 = at.mean(0); rg = np.sqrt(((at - cen0) ** 2).sum(1).mean()); seq = r.get("seq")
    grown = F.pockets(r["p"], r["cen"], "grow", KGROW, DGROW)[:NGROW]
    p2 = p2rank_pockets(r, False)
    for q in grown: q["src"], q["p2idx"] = 0, -1
    for k, q in enumerate(p2):
        q["src"], q["p2idx"] = 1, k
        q["score"] = float(r["p"][q["idx"]].sum())        # a comparable score for the unified ordering, not used as the ranker
    pk = merge(grown + p2); J = F.judge(r, pk); rows = []
    for k, (q, j) in enumerate(zip(pk, J)):
        g = q["idx"]; pa = np.concatenate([r["per"][x] for x in g]); v = F.site_voxel_count(vox, pa, 4.0)
        f = dict(lsum=float(np.log(max(q["score"], 1e-12))), mean=float(r["p"][g].mean()), max=float(r["p"][g].max()),
                 lsize=float(np.log(len(g))), rank=k, rel=float(q["score"] / max(pk[0]["score"], 1e-12)), vox=v, vox_atom=v / len(pa),
                 depth=float(np.linalg.norm(q["centre"] - cen0) / rg), nbr=len(tree.query_ball_point(q["centre"], 10.0)),
                 p2r_mean=float(r["p2r"][g].mean()), p2r_max=float(r["p2r"][g].max()), src=float(q["src"]), p2rank=float(q["p2idx"]))
        for c, s in F.CLS.items(): f[c] = float(np.mean([seq[x] in s for x in g])) if seq else 0.0
        rows.append(dict(f=f, hit=bool(j["dcc"] <= 8), dcc=float(j["dcc"]), n=int(j["n"]), n_site=int(j["n_site"])))
    return i, rows


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(CP.parent / "tool"))
    from crypticpocket.structure import chain_parse
    R = pickle.load(open(REC, "rb"))
    for r in R:                      # sequences for the composition columns, exactly as Phase 331 took them
        pdb, ch = r["key"].split("_")
        f = CP / (f"phase326/stage/{pdb.lower()}.cif" if r["source"] == "benchmark set" else f"phase325/stage/{pdb}.cif")
        r["seq"] = chain_parse(f, ch)["seq"]; assert len(r["seq"]) == len(r["p"])
    F.R = R
    # fork, so the workers inherit the records and never re-import this module: spawn would re-run the argv handling above.
    with ProcessPoolExecutor(8, mp_context=mp.get_context("fork")) as ex:
        res = dict(ex.map(one, range(len(R)), chunksize=4))
    T = [dict(key=r["key"], group=r["group"], source=r["source"], label=r["label"], pockets=res[i],
              p20=float(r["y"][np.argsort(-r["p"])[:20]].sum())) for i, r in enumerate(R)]
    ex_strict = np.mean([any(p["hit"] for p in t["pockets"]) for t in T if t["group"] == "strict"])
    ex_cv = np.mean([any(p["hit"] for p in t["pockets"]) for t in T if t["group"] == "cv"])
    print(f"pool existence strict {ex_strict:.3f} cv {ex_cv:.3f} | pockets per chain {np.mean([len(t['pockets']) for t in T]):.1f}")
    assert ex_strict >= 0.92, f"the premise of the phase is gone: strict pool existence {ex_strict:.3f}"
    pickle.dump(T, open(OUT, "wb")); print("chains", len(T), "pockets", sum(len(t["pockets"]) for t in T), "->", OUT)
