#!/usr/bin/env python3
"""Phase 331a: candidate pockets and their features for a learned pocket ranker. Candidates: Phase 327 greedy grouping (12 A) of the K
most probable residues, K in {60, 100}, top 10 pockets by summed probability. Label: centre within 8 A of the site centre (Phase 327 hit).
Features, all computable inside the tool from the input structure and the model's own outputs:
  probability  log summed p, mean p, max p, log size, Phase 327 rank, summed p / best pocket's summed p
  head         distance from the pocket centre to the localization-head centre (8-seed mean, apo chain; the tool's predicted centre);
               missing for the benchmark set, whose saved predictions carry no centre, so it is a separate ranker variant
  burial       Phase 283 cavity voxels within 4 A of the pocket atoms (count, per atom); pocket centre distance to the protein centroid / Rg;
               protein heavy atoms within 10 A of the pocket centre
  composition  share of hydrophobic (AVILMFWC), aromatic (FWYH), charged (DEKR), polar (STNQ), glycine
  p2rank       mean and max apo P2Rank probability (variant B only; the tool has it with --p2rank)
usage: features331.py <p327_records.pkl> <phase322e_all_preds.pt> <phase322b_cv_preds.pt> <out.pkl>"""
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase283")); sys.path.insert(0, str(CP / "phase327"))
A = sys.argv[1:]; sys.argv = sys.argv[:1] + [A[0]]
from cavity_voxels import grid_voxels, site_voxel_count  # noqa: E402
from pockets327 import pockets, judge  # noqa: E402
R = None


def load(path):
    global R
    R = pickle.load(open(path, "rb"))
AA = "ACDEFGHIKLMNPQRSTVWY"
CLS = dict(hyd=set("AVILMFWC"), aro=set("FWYH"), chg=set("DEKR"), pol=set("STNQ"), gly=set("G"))


def one(i):
    r = R[i]; at = np.concatenate(r["per"]); tree = cKDTree(at); vox = grid_voxels(at)
    cen0 = at.mean(0); rg = np.sqrt(((at - cen0) ** 2).sum(1).mean())
    seq = r.get("seq")
    out = {}
    for K in (60, 100):
        pk = pockets(r["p"], r["cen"], "grow", K, 12.0)[:10]; J = judge(r, pk); rows = []
        for k, (q, j) in enumerate(zip(pk, J)):
            g = q["idx"]; pa = np.concatenate([r["per"][x] for x in g]); v = site_voxel_count(vox, pa, 4.0)
            f = dict(lsum=np.log(q["score"]), mean=float(r["p"][g].mean()), max=float(r["p"][g].max()), lsize=np.log(len(g)), rank=k,
                     rel=q["score"] / pk[0]["score"], head=float(np.linalg.norm(q["centre"] - r["head"])) if r["head"] is not None else np.nan, vox=v, vox_atom=v / len(pa),
                     depth=float(np.linalg.norm(q["centre"] - cen0) / rg), nbr=len(tree.query_ball_point(q["centre"], 10.0)),
                     p2r_mean=float(r["p2r"][g].mean()), p2r_max=float(r["p2r"][g].max()))
            for c, s in CLS.items(): f[c] = float(np.mean([seq[x] in s for x in g])) if seq else 0.0
            rows.append(dict(f=f, hit=j["dcc"] <= 8, dcc=j["dcc"]))
        out[K] = rows
    return i, out


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    sys.path.insert(0, str(CP.parent / "tool"))
    from crypticpocket.structure import chain_parse
    R = pickle.load(open(A[0], "rb"))
    E = torch.load(A[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]
    V = torch.load(A[2], map_location="cpu", weights_only=False)["preds"]["stack3"]
    for r in R:
        pdb, ch = r["key"].split("_")
        vs = [V[s][(pdb, ch)] for s in range(8)] if r["group"] == "cv" else [E[s]["csb_cryptic" if r["source"] == "benchmark set" else "test"][(pdb, ch)] for s in E]
        r["head"] = np.mean([v["c"] for v in vs], 0) + r["ca"].mean(0) if "c" in vs[0] else None   # benchmark-set predictions saved no centre
    del E, V
    for r in R:   # sequences for composition (input chain, same residues as the records)
        pdb, ch = r["key"].split("_")
        f = CP / (f"phase326/stage/{pdb.lower()}.cif" if r["source"] == "benchmark set" else f"phase325/stage/{pdb}.cif")
        r["seq"] = chain_parse(f, ch)["seq"]; assert len(r["seq"]) == len(r["p"])
    aug = A[3] + ".input.pkl"; pickle.dump(R, open(aug, "wb"))
    with ProcessPoolExecutor(8, initializer=load, initargs=(aug,)) as ex: res = dict(ex.map(one, range(len(R)), chunksize=4))
    T = [dict(key=r["key"], group=r["group"], source=r["source"], label=r["label"], pockets=res[i]) for i, r in enumerate(R)]
    pickle.dump(T, open(A[3], "wb")); print("chains", len(T))
