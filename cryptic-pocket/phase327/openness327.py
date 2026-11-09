#!/usr/bin/env python3
"""Phase 327b: can the tool say whether a predicted pocket is already open in the input structure? Standalone measure: Phase 283
cavity voxels (grid_voxels, unchanged parameters, the input chain's heavy atoms only) within 4 A of the pocket residues' heavy atoms,
as a count and per pocket atom (density, so pocket size does not drive it). P2Rank's mean apo probability over the same residues is
reported as the reference a Java dependency would buy. Pre-registered:
  B1 on the true sites of the labelled test chains (cryptic vs preformed by the benchmark's rule): AUC of each measure.
  B2 on the predicted top-3 pockets that hit the site (selected Phase 327a configuration): AUC separating hits in strict chains from
     hits in preformed test chains. The flag's threshold is chosen by 5-fold CV on B1 (Youden), never on B2.
  B3 strict misses: share of the decoy pockets ranked above the site that the flag calls open.
usage: openness327.py <records.pkl> <method,K,d> <out.json>"""
import json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase283")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from cavity_voxels import grid_voxels, site_voxel_count  # noqa: E402
from pockets327 import pockets, judge  # noqa: E402
R = [r for r in pickle.load(open(sys.argv[1], "rb")) if r["group"] != "cv"]
m, K, d = sys.argv[2].split(","); CFG = (m, int(K), float(d))


def one(i):
    r = R[i]; vox = grid_voxels(np.concatenate(r["per"])); pk = pockets(r["p"], r["cen"], *CFG)
    def meas(idx):
        at = np.concatenate([r["per"][j] for j in idx]); v = site_voxel_count(vox, at, 4.0)
        return dict(vox=v, dens=v / len(at), p2r=float(r["p2r"][idx].mean()))
    return i, dict(site=meas(np.where(r["y"])[0]), pockets=[dict(**meas(q["idx"]), **j) for q, j in zip(pk[:3], judge(r, pk[:3]))])


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex: out = dict(ex.map(one, range(len(R)), chunksize=2))
    rows = [dict(key=R[i]["key"], group=R[i]["group"], label=R[i]["label"], source=R[i]["source"], **out[i]) for i in range(len(R))]
    json.dump(rows, open(sys.argv[3], "w"), indent=1)
    lab = [r for r in rows if r["source"] == "CryptoBench test" and r["label"] in ("cryptic", "preformed")]
    yb = np.array([r["label"] == "cryptic" for r in lab])
    print(f"B1 true sites, labelled test chains: {yb.sum()} cryptic vs {(~yb).sum()} preformed; AUC for 'closed' (lower = more cryptic)")
    for f in ("vox", "dens", "p2r"):
        print(f"  {f:5s} {roc_auc_score(yb, -np.array([r['site'][f] for r in lab])):.3f}")
    # a 'closed' flag per measure: threshold by 5-fold CV Youden over B1 (honest B1 rates), then the full-B1 threshold for B2, B3 and the tool
    def youden(xx, yy):
        ts = np.unique(xx); return max(ts, key=lambda t: ((xx <= t) & yy).sum() / yy.sum() - ((xx <= t) & ~yy).sum() / (~yy).sum())
    hits = [(r, q) for r in rows for q in r["pockets"] if q["dcc"] <= 8 and (r["group"] == "strict" or r["label"] == "preformed")]
    hy = np.array([r["group"] == "strict" for r, q in hits])
    dec = [q for r in rows if r["group"] == "strict" for q in r["pockets"] if q["dcc"] > 8 and not q["overlap"]]
    print(f"\nB2 hit pockets: {hy.sum()} in strict chains vs {(~hy).sum()} in preformed test chains; AUC for 'closed'")
    for f in ("vox", "dens", "p2r"): print(f"  {f:5s} {roc_auc_score(hy, -np.array([q[f] for r, q in hits])):.3f}")
    TH = {}
    for f in ("dens", "p2r"):
        x = np.array([r["site"][f] for r in lab]); pred = np.zeros(len(x), bool)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(x, yb): pred[te] = x[te] <= youden(x[tr], yb[tr])
        T = TH[f] = float(youden(x, yb)); fl = np.array([q[f] <= T for r, q in hits])
        print(f"\nflag '{f}' closed iff <= {T:.3f} (full B1). B1 5-fold CV: sensitivity {pred[yb].mean():.2f}, specificity {(~pred[~yb]).mean():.2f}")
        print(f"  B2: strict hits called closed {fl[hy].mean():.2f}, preformed hits called closed {fl[~hy].mean():.2f}")
        print(f"  B3: {len(dec)} strict decoy pockets in the top 3 (no site residue, centre > 8 A), called open {np.mean([q[f] > T for q in dec]):.2f}")
    json.dump(TH, open(sys.argv[3].replace(".json", "_threshold.json"), "w"))
