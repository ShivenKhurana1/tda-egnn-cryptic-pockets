#!/usr/bin/env python3
"""Phase 380 diagnostic: locate the CV disagreement between p327a.log and the rebuilt instrument.

`p327a.log` prints CV success@3 0.699 for (grow,30,12); `p335_precheck.log` prints `cv: n 760 | hit 528
(0.695)` for the same configuration and the same chains, and the rebuild gives 0.6947. Strict and
test-other agree across both artifacts and in the rebuild.

The three baselines in p327a.log separate the two possible causes, because none of them takes a grouping
parameter:
  * the top-20 list as one pocket depends only on `p`, `cen` and `y`;
  * P2Rank's own order depends only on `p2k`, `cen` and `y` -- not on `p` at all;
  * P2Rank re-ranked by the model depends on `p2k` and `p`.
So: if the top-20 baseline disagrees, the CV probabilities differ. If P2Rank's own order disagrees, the
structures, labels or P2Rank output differ. If both reproduce and only the grouped cells disagree, the
difference is in the grouping, which is imported verbatim and so should be impossible.

usage: cvdiag380.py <p327_records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
from pockets327 import judge, summarise, top20, p2rank_pockets, pockets, G   # noqa: E402

# p327a.log, verbatim: (success@1, @3, @3 6A, overlap@3, precision, size, shown)
PUB = {
    ("top-20 list as one pocket", "cv"):         (0.566, 0.566, 0.432, 0.834, 0.378, 20.0, 20.0),
    ("top-20 list as one pocket", "test other"): (0.645, 0.645, 0.512, 0.861, 0.433, 20.0, 20.0),
    ("top-20 list as one pocket", "strict"):     (0.632, 0.632, 0.482, 0.860, 0.396, 20.0, 20.0),
    ("P2Rank own order", "cv"):                  (0.316, 0.520, 0.367, 0.738, 0.194, 12.7, 34.8),
    ("P2Rank own order", "test other"):          (0.343, 0.542, 0.416, 0.789, 0.208, 12.9, 35.8),
    ("P2Rank own order", "strict"):              (0.202, 0.456, 0.395, 0.614, 0.192, 9.3, 24.1),
    ("P2Rank re-ranked by model", "cv"):         (0.467, 0.604, 0.442, 0.792, 0.216, 12.8, 35.1),
    ("P2Rank re-ranked by model", "test other"): (0.470, 0.639, 0.494, 0.837, 0.230, 13.1, 36.3),
    ("P2Rank re-ranked by model", "strict"):     (0.395, 0.518, 0.439, 0.675, 0.208, 9.6, 24.8),
    ("selected grow K=30 d=12", "cv"):           (0.514, 0.699, 0.524, 0.838, 0.330, 10.2, 26.7),
    ("selected grow K=30 d=12", "test other"):   (0.572, 0.777, 0.554, 0.867, 0.377, 10.0, 26.6),
    ("selected grow K=30 d=12", "strict"):       (0.500, 0.693, 0.526, 0.851, 0.342, 10.3, 26.6),
}
F = ("s1", "s3", "s3_6", "o3", "prec", "size", "shown")
TOL = dict(s1=5.1e-4, s3=5.1e-4, s3_6=5.1e-4, o3=5.1e-4, prec=5.1e-4, size=5.1e-2, shown=5.1e-2)
ARMS = (("top-20 list as one pocket", lambda r: top20(r), 1),
        ("P2Rank own order", lambda r: p2rank_pockets(r, False), 3),
        ("P2Rank re-ranked by model", lambda r: p2rank_pockets(r, True), 3),
        ("selected grow K=30 d=12", lambda r: pockets(r["p"], r["cen"], "grow", 30, 12.0), 3))

out = {}
print("%-28s %-11s %s" % ("arm", "group", "  ".join("%12s" % f for f in F)))
for name, fn, top in ARMS:
    for g in ("cv", "test other", "strict"):
        m = summarise([judge(r, fn(r)) for r in G[g]], top=top)
        pub = PUB[(name, g)]
        row = []
        for i, f in enumerate(F):
            d = float(m[f]) - pub[i]
            row.append("%7.4f%+.4f" % (float(m[f]), d) if abs(d) > TOL[f] else "%7.4f   ok  " % float(m[f]))
        print("%-28s %-11s %s" % (name, g, "  ".join(row)))
        out["%s | %s" % (name, g)] = dict(
            computed={f: float(m[f]) for f in F}, published=dict(zip(F, pub)),
            diff={f: float(m[f]) - pub[i] for i, f in enumerate(F)},
            agrees=all(abs(float(m[f]) - pub[i]) <= TOL[f] for i, f in enumerate(F)))

# How many chains does each CV disagreement correspond to?
n = len(G["cv"])
print("\nCV disagreements expressed in chains (n=%d):" % n)
for k, v in out.items():
    if k.endswith("| cv") and not v["agrees"]:
        print("  %-30s " % k.split(" |")[0]
              + "  ".join("%s %+.1f" % (f, v["diff"][f] * n) for f in ("s1", "s3", "s3_6", "o3")))
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("\nwrote", sys.argv[2])
