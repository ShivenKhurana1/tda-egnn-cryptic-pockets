#!/usr/bin/env python3
"""Phase 335 precheck, the gate scope335.md places before any method exists. Selection set is the CV 760; strict and test other are
printed for orientation only and nothing is chosen on them.

Partition, using the adopted Phase 327 configuration (grow, K = 30, d = 12) unchanged:
  (a) hit      a top-3 pocket's centre is already within 8 A of the site centre
  (b) near     a top-3 pocket contains a labelled site residue but no top-3 centre is within 8 A   <- the candidate recoverable set
  (c) far      no top-3 pocket contains any labelled site residue                                  <- unreachable by this phase

For every protein in (b), its best-overlapping top-3 pocket (most site residues, ties by summed probability) is described by: the
number and fraction of the site's residues it contains, its size, its radius of gyration, its current centre-to-site distance, and
three ORACLE distances, each the smallest centre-to-site distance some re-centring rule could reach on that pocket. The oracles read
the labels and therefore upper-bound every label-free rule in tier 1:
  oracle_site     probability-weighted mean of the pocket's own site residues
  oracle_best1    the pocket member whose centroid is closest to the site centre (best single-residue centre)
  oracle_greedy   greedy subset of pocket members, from oracle_best1, adding whichever member most reduces the mean's distance

KILL CRITERIA, fixed here before the script was first run:
  K1  the oracle gain in CV success@3 (oracle_greedy applied to set (b), everything else unchanged) must be >= 0.02, the same adopt
      bar Phases 331b and 334 used. Below it, no label-free rule can clear the bar and the phase stops.
  K2  oracle_greedy must bring at least half of set (b) under 8 A. Below that, the gap is pockets grazing the site rather than pockets
      that are centred wrongly, and the mechanism in scope335.md is false.
Both must pass to proceed to tier 1. Passing is not a result: the oracles use labels and are not a method.
usage: precheck335.py <p327_records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
# pockets327.py is a script: importing it would run its two top-level lines, which read the records pickle from sys.argv[1].
# That is exactly the file this script is given, so point it there and reuse the Phase 327 code verbatim.
sys.path.insert(0, str(CP / "phase327"))
from pockets327 import pockets, judge, G                   # noqa: E402

CFG = ("grow", 30, 12.0)
OUT = {}


def rg(cen):
    return float(np.sqrt(((cen - cen.mean(0)) ** 2).sum(1).mean()))


def greedy(cen, p, sc):
    """Smallest |mean(subset centroids) - site centre| reachable by greedily growing a subset of this pocket's members."""
    order = np.argsort(np.linalg.norm(cen - sc, axis=1))
    best = [order[0]]; bd = float(np.linalg.norm(cen[best].mean(0) - sc))
    left = list(order[1:])
    improved = True
    while improved and left:
        improved = False
        for m in list(left):
            d = float(np.linalg.norm(cen[best + [m]].mean(0) - sc))
            if d < bd - 1e-9:
                bd = d; best = best + [m]; left.remove(m); improved = True; break
    return bd, len(best)


for grp in ("cv", "strict", "test other"):
    rows = []
    for r in G[grp]:
        pk = pockets(r["p"], r["cen"], *CFG)
        J = judge(r, pk)
        top = list(zip(pk, J))[:3]
        sc = r["cen"][r["y"]].mean(0)
        n_site_total = int(r["y"].sum())
        hit = any(j["dcc"] <= 8.0 for _, j in top)
        over = [(q, j) for q, j in top if j["overlap"]]
        cls = "hit" if hit else ("near" if over else "far")
        row = dict(key=r["key"], cls=cls, n_site_total=n_site_total)
        if cls == "near":
            q, j = max(over, key=lambda t: (t[1]["n_site"], t[0]["score"]))
            cen = r["cen"][q["idx"]]
            sitem = q["idx"][r["y"][q["idx"]]]
            w = r["p"][sitem]
            og, ng = greedy(cen, r["p"][q["idx"]], sc)
            row.update(n_site=j["n_site"], frac_site=j["n_site"] / max(n_site_total, 1), size=j["n"], rg=rg(cen),
                       dcc=j["dcc"], rank=[k for k, (qq, _) in enumerate(top) if qq is q][0],
                       oracle_site=float(np.linalg.norm((r["cen"][sitem] * w[:, None]).sum(0) / w.sum() - sc)),
                       oracle_best1=float(np.linalg.norm(cen - sc, axis=1).min()),
                       oracle_greedy=og, oracle_greedy_n=ng)
        rows.append(row)

    n = len(rows); c = {k: sum(x["cls"] == k for x in rows) for k in ("hit", "near", "far")}
    near = [x for x in rows if x["cls"] == "near"]
    rec = [x for x in near if x["oracle_greedy"] <= 8.0]
    print(f"\n{grp}: n {n} | hit {c['hit']} ({c['hit']/n:.3f}) near {c['near']} ({c['near']/n:.3f}) far {c['far']} ({c['far']/n:.3f})")
    if near:
        f = lambda k: np.array([x[k] for x in near], float)
        print(f"  near set, best-overlapping top-3 pocket: site residues contained median {np.median(f('n_site')):.0f} "
              f"(fraction of site {np.median(f('frac_site')):.2f}), pocket size median {np.median(f('size')):.0f}, "
              f"radius of gyration median {np.median(f('rg')):.1f} A, current centre distance median {np.median(f('dcc')):.1f} A")
        print(f"  how much of the site these pockets hold: >= 3 residues {np.mean(f('n_site') >= 3):.2f}, "
              f">= 25% of the site {np.mean(f('frac_site') >= 0.25):.2f}, exactly 1 residue {np.mean(f('n_site') == 1):.2f}")
        for k in ("oracle_site", "oracle_best1", "oracle_greedy"):
            v = f(k); print(f"  {k:14s} median {np.median(v):.1f} A, under 8 A {np.mean(v <= 8.0):.3f} of the near set")
        print(f"  oracle_greedy uses a median of {np.median(f('oracle_greedy_n')):.0f} of the pocket's residues")
        print(f"  ORACLE success@3 would be {(c['hit'] + len(rec)) / n:.3f} against {c['hit']/n:.3f}, gain +{len(rec)/n:.3f}")
    OUT[grp] = dict(n=n, counts=c, success3=c["hit"] / n, oracle_success3=(c["hit"] + len(rec)) / n,
                    oracle_gain=len(rec) / n, near_recovered=(len(rec) / len(near) if near else 0.0), rows=rows)

cv = OUT["cv"]
k1 = cv["oracle_gain"] >= 0.02
k2 = cv["near_recovered"] >= 0.5
print(f"\nK1 oracle gain on CV +{cv['oracle_gain']:.3f} >= 0.02 : {'PASS' if k1 else 'FAIL'}")
print(f"K2 near set recovered {cv['near_recovered']:.3f} >= 0.5 : {'PASS' if k2 else 'FAIL'}")
print(f"GATE: {'proceed to tier 1' if (k1 and k2) else 'STOP, write up as a null'}")
OUT["gate"] = dict(K1=bool(k1), K2=bool(k2), proceed=bool(k1 and k2), cfg=list(CFG))
json.dump(OUT, open(sys.argv[2], "w"), indent=1)
print("wrote", sys.argv[2])
