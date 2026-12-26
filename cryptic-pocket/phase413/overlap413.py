#!/usr/bin/env python3
"""Phase 413, POST-HOC: are the chains the top-3 finds the same ones across arms and rules?

Declared post-hoc. It is NOT pre-registered in prereg413.md and it tests no verdict; it exists
because the sweep showed success@3 at K=120 on the clean 37 is 18 chains for all four arms while
reach ranges 22 to 31, and "18 for all four" is a count, not an identity. This resolves which.

It also reports the paired churn behind cross_sum's net gain on CV, the Phase 412a lesson that a net
figure can hide a large two-way exchange.

usage: overlap413.py <p327_records.pkl> <preds.pt> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup                               # noqa: E402

CUT, D, MIN_SIZE, K = 8.0, 12.0, 3, 120
SRC = (CP / "phase381" / "sweep381.py").read_text()
HEAD = "# ---------------------------------------------------------------- the ranking rules"
TAIL = "# ---------------------------------------------------------------- populations"
NS = {"np": np, "print": lambda *a, **k: None}
exec(compile(SRC[SRC.index(HEAD) + len(HEAD):SRC.index(TAIL)], "sweep381.py::rules", "exec"), NS)
RULES, reorder = NS["RULES"], NS["reorder"]
RULES["cross_sum"] = lambda w, n, c, q, r, t: float(r["pp"][q["idx"]].sum())

PRED = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
ARMS = sorted(PRED["result"])
PARTNER = {a: ("T" if a[0] == "F" else "F") + a[1:] for a in ARMS}
EXTK = {k: "%s_%s" % tuple(v) for k, v in PRED["ext_key"].items()}
HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}


def resolve(a):
    res = PRED["result"][a]
    cv = {"%s_%s" % k: np.asarray(v, dtype=np.float64) for k, v in res["oof"].items()}
    ext = {}
    for k, v in res["ext"].items():
        rk = EXTK.get(k, "%s_%s" % k)
        if rk not in ext:
            ext[rk] = np.asarray(v, dtype=np.float64)
    return cv, ext


P = {a: resolve(a) for a in ARMS}
OUT = {"note": "POST-HOC, not pre-registered; identity of the found chains, and paired churn.",
       "K": K}


def rows_for(arm, which):
    mine, theirs = (P[arm][0], P[PARTNER[arm]][0]) if which == "cv" else (P[arm][1],
                                                                         P[PARTNER[arm]][1])
    base = G["cv"] if which == "cv" else G["strict"]
    out = []
    for r in base:
        if r["key"] not in mine:
            continue
        q = dict(r)
        q["p"] = mine[r["key"]]
        q["pp"] = theirs[r["key"]]
        out.append(q)
    if which == "clean":
        out = [r for r in out if not LK[r["source"]](r["key"])]
    return out


def found(rows, rule):
    """The set of chain keys whose top-3 contains a hit, and the set reachable at any depth."""
    hit, reach = set(), set()
    t20 = [float(np.sort(r["p"])[-20]) if len(r["p"]) >= 20 else float(r["p"].min()) for r in rows]
    for r, t in zip(rows, t20):
        J = judge(r, reorder(pockets(r["p"], r["cen"], "grow", K, D, MIN_SIZE), rule, r, t))
        if any(j["dcc"] <= CUT for j in J[:3]):
            hit.add(r["key"])
        if any(j["dcc"] <= CUT for j in J):
            reach.add(r["key"])
    return hit, reach


# ---- the clean 37: is "18 for all four arms" the same 18? ----
S = {}
for arm in ARMS:
    rows = rows_for(arm, "clean")
    S[arm] = found(rows, "sum")
    print("%-5s clean37  top-3 finds %2d  reachable %2d" % (arm, len(S[arm][0]), len(S[arm][1])),
          flush=True)
inter = set.intersection(*[S[a][0] for a in ARMS])
union = set.union(*[S[a][0] for a in ARMS])
OUT["clean37_sum"] = dict(per_arm={a: sorted(S[a][0]) for a in ARMS},
                          n_per_arm={a: len(S[a][0]) for a in ARMS},
                          intersection=sorted(inter), union=sorted(union),
                          identical=all(S[a][0] == S[ARMS[0]][0] for a in ARMS),
                          reach_per_arm={a: len(S[a][1]) for a in ARMS},
                          reach_union=len(set.union(*[S[a][1] for a in ARMS])))
print("clean37 sum rule: intersection %d, union %d, identical across arms: %s"
      % (len(inter), len(union), OUT["clean37_sum"]["identical"]), flush=True)
# the chains every arm reaches but no arm's top-3 finds
buried = set.intersection(*[S[a][1] for a in ARMS]) - union
OUT["clean37_buried_by_every_arm"] = sorted(buried)
print("clean37 reachable by every arm yet found by none: %d %s" % (len(buried), sorted(buried)),
      flush=True)

# ---- CV: the paired churn behind cross_sum's net gain ----
OUT["cv_churn"] = {}
for arm in ARMS:
    rows = rows_for(arm, "cv")
    a3, _ = found(rows, "sum")
    b3, _ = found(rows, "cross_sum")
    g, l = len(b3 - a3), len(a3 - b3)
    OUT["cv_churn"][arm] = dict(sum_n=len(a3), cross_n=len(b3), gain=g, lose=l, net=g - l)
    print("%-5s CV cross_sum vs sum: %3d -> %3d  (gains %2d, loses %2d, net %+d)"
          % (arm, len(a3), len(b3), g, l, g - l), flush=True)

Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True))
print("wrote", sys.argv[3], flush=True)
