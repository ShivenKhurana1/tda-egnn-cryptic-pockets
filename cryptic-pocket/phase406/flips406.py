#!/usr/bin/env python3
"""Phase 406 addendum: criterion D is not a relaxation of criterion A.

D measures distance to the NEAREST LOBE centroid, A to the mean of all site residues. For a two-lobe site the
mean sits between the lobes, so a pocket parked in the middle -- on neither lobe -- passes A and fails D. This
counts the chains each criterion gains and loses against the other, which a net difference hides.

usage: flips406.py <p327_records.pkl>
"""
import json, sys
from pathlib import Path
import numpy as np
CP = Path("/Users/shivenkhurana/bioproj/cryptic-pocket")
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G
from homflags import load_flags, make_lookup
H = load_flags(); LK = {"benchmark set": make_lookup(H["csb_leak"], label="c", verbose=False),
                        "CryptoBench test": make_lookup(H["cbtest_leak"], label="t", verbose=False)}
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
clean = lambda r: not LK[r["source"]](r["key"])
POP = {"cv": ("cv", G["cv"]), "strict114": ("strict", G["strict"]),
       "strict_clean": ("strict", [r for r in G["strict"] if clean(r)]),
       "testother166": ("test other", G["test other"]),
       "testother_clean": ("test other", [r for r in G["test other"] if clean(r)])}
def lobes(r, thr=8.0):
    c = r["cen"][r["y"].astype(bool)]
    if len(c) <= 1: return [c[0]] if len(c) else []
    lab = fcluster(linkage(pdist(c), method="single"), t=thr, criterion="distance")
    return [c[lab == k].mean(0) for k in np.unique(lab)]
OUT = {}
print("%-16s %-7s %5s %5s %5s %5s" % ("population", "depth", "A", "D", "A->D", "D->A"))
for p, (g, rows) in POP.items():
    for depth in (1, 3):
        gain = loss = nA = nD = 0
        for r in rows:
            pk = pockets(r["p"], r["cen"], "grow", 30, 12.0, 3)
            js = judge(r, pk); lb = lobes(r)
            a = any(j["dcc"] <= 8.0 for j in js[:depth])
            d = any(min(float(np.linalg.norm(q["centre"] - L)) for L in lb) <= 8.0 for q in pk[:depth])
            nA += a; nD += d; gain += (d and not a); loss += (a and not d)
        OUT["%s_depth%d" % (p, depth)] = dict(n=len(rows), A=nA, D=nD, gain_A_to_D=gain, loss_D_vs_A=loss)
        print("%-16s %-7d %5d %5d %5d %5d" % (p, depth, nA, nD, gain, loss))

import pathlib
pathlib.Path("phase406/out/phase406_flips.json").write_text(json.dumps(OUT, indent=1, sort_keys=True) + chr(10))
print("wrote phase406/out/phase406_flips.json")
