#!/usr/bin/env python3
"""Phase 350: the elastic network and the openability features, from the apo coordinates alone.

The network is built on the residue centres already in the Phase 327 records (`cen`, the heavy-atom centroid of each residue),
uniform spring constant, contact cutoff 13 A, as pre-registered. The six zero modes are discarded and modes 7 to 16, the ten
softest, are kept. Nothing here reads a label, a ligand, or a holo structure.

Burial, for gate 0a, is the number of heavy atoms within 10 A of a residue centre, which is the radius Phase 331 uses for its
pocket-level `nbr` column applied at residue level.

usage: enm350.py <p327_records.pkl> <stage> [out.json]
  stage 0a   instrument sanity: per-chain Spearman between mode-space MSF and burial. Gate: median <= -0.30.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

CUT = 13.0          # contact cutoff on residue centres, A
NMODE = 10          # modes 7..16
BURIAL_R = 10.0     # A, Phase 331's nbr radius


def hessian(cen, cut=CUT):
    """Anisotropic network model Hessian for N residue centres. Uniform gamma, distance-normalised blocks."""
    n = len(cen)
    H = np.zeros((3 * n, 3 * n))
    tree = cKDTree(cen)
    for i, j in tree.query_pairs(cut):
        d = cen[j] - cen[i]
        d2 = float(d @ d)
        if d2 <= 0: continue
        b = np.outer(d, d) / d2
        H[3 * i:3 * i + 3, 3 * j:3 * j + 3] = -b
        H[3 * j:3 * j + 3, 3 * i:3 * i + 3] = -b
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] += b
        H[3 * j:3 * j + 3, 3 * j:3 * j + 3] += b
    return H


def modes(cen, nmode=NMODE):
    """Return (eigenvalues, eigenvectors) of the nmode softest non-trivial modes. Vectors shaped (nmode, N, 3)."""
    n = len(cen)
    w, V = np.linalg.eigh(hessian(cen))
    k = min(nmode, 3 * n - 6)
    lam = w[6:6 + k]
    U = V[:, 6:6 + k].T.reshape(k, n, 3)
    return lam, U


def msf(lam, U):
    """Mean-square fluctuation per residue over the retained modes: sum_k |u_k,i|^2 / lambda_k."""
    return (np.einsum("kij,kij->ki", U, U) / lam[:, None]).sum(0)


def burial(per, cen, r=BURIAL_R):
    at = np.concatenate(per)
    return np.asarray(cKDTree(at).query_ball_point(cen, r, return_length=True), float)


def stage_0a(R):
    rows, bad = [], []
    for r in R:
        cen = np.asarray(r["cen"], float)
        if len(cen) < 20: bad.append(r["key"]); continue
        lam, U = modes(cen)
        if (lam <= 1e-9).any(): bad.append(r["key"]); continue
        rho = spearmanr(msf(lam, U), burial(r["per"], cen)).statistic
        if not np.isfinite(rho): bad.append(r["key"]); continue
        rows.append(dict(key=r["key"], group=r["group"], rho=float(rho), n=len(cen), lam1=float(lam[0])))
    return rows, bad


if __name__ == "__main__":
    REC, STAGE = sys.argv[1], sys.argv[2]
    OUT = sys.argv[3] if len(sys.argv) > 3 else None
    R = pickle.load(open(REC, "rb"))
    print(f"records {len(R)}")
    assert STAGE == "0a", f"unknown stage {STAGE}"
    rows, bad = stage_0a(R)
    rho = np.array([x["rho"] for x in rows])
    print(f"chains scored {len(rows)}  skipped {len(bad)}")
    for g in ("all", "cv", "strict", "test other"):
        v = rho if g == "all" else np.array([x["rho"] for x in rows if x["group"] == g])
        print(f"  {g:11s} n {len(v):4d}  median rho {np.median(v):+.3f}  mean {v.mean():+.3f}  "
              f"share negative {float((v < 0).mean()):.3f}  q10 {np.quantile(v, .1):+.3f}  q90 {np.quantile(v, .9):+.3f}")
    med = float(np.median(rho))
    verdict = "PASS" if med <= -0.30 else "FAIL"
    print(f"GATE 0a median rho over all chains {med:+.3f} <= -0.30: {verdict}")
    if OUT:
        json.dump(dict(gate="0a", median_rho=med, verdict=verdict, cut=CUT, nmode=NMODE, burial_r=BURIAL_R,
                       n_scored=len(rows), skipped=bad, rows=rows), open(OUT, "w"), indent=1)
        print("wrote", OUT)
