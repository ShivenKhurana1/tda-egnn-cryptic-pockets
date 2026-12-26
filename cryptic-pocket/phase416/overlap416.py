#!/usr/bin/env python3
"""Phase 416, verdict X5 -- complementarity in the chains, not just the counts.

X5 was pre-registered in prereg416.md section 4 and NOT implemented in sweep416.py; this script
supplies it. Writing it separately is the fix, and the omission is recorded in RESULTS416.md rather
than quietly patched into the sweep.

X5 asks: on the clean 37, does the geometric pool contain a candidate within 8 A for at least 3 of
the chains the stack's K=30 pool misses, and does that recovery exceed the matched random control's?

usage: overlap416.py <p327_records.pkl> <out.json> [bury link m minsph]
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup                               # noqa: E402
import cavity416 as CAV                                                    # noqa: E402

CUT = 8.0
ADOPTED = ("grow", 30, 12.0, 3)
RAND_SEEDS = (4160, 4161, 4162, 4163, 4164)
ARGS = sys.argv[3:]
BURY, LINK, M, MINSPH = (int(ARGS[0]), float(ARGS[1]), int(ARGS[2]), int(ARGS[3])) if ARGS \
    else (55, 3.0, 12, 4)
print("cell: bury %d link %.1f m %d minsph %d" % (BURY, LINK, M, MINSPH), flush=True)

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
CLEAN = [r for r in G["strict"] if not LK[r["source"]](r["key"])]
assert len(CLEAN) == 37, "expected the clean 37, got %d" % len(CLEAN)

CF = Path("/private/tmp/claude-502/s/015024508289/scratchpad/phase416_spheres.pkl")
CACHE = pickle.loads(CF.read_bytes())["cache"]


def reached(r, pk):
    sc = r["cen"][r["y"]].mean(0)
    return any(float(np.linalg.norm(q["centre"] - sc)) <= CUT for q in pk)


stack_miss, geom_rec, geom_all = [], [], []
for r in CLEAN:
    s_ok = reached(r, pockets(r["p"], r["cen"], *ADOPTED))
    g = CAV.cavities(r, BURY, LINK, M, MINSPH, cache=CACHE[r["key"]])
    g_ok = reached(r, g)
    geom_all.append(g_ok)
    if not s_ok:
        stack_miss.append(r["key"])
        if g_ok:
            geom_rec.append(r["key"])

rand_rec = []
for sd in RAND_SEEDS:
    rng = np.random.default_rng(sd)
    got = []
    for r in CLEAN:
        k = len(CAV.cavities(r, BURY, LINK, M, MINSPH, cache=CACHE[r["key"]]))
        if r["key"] in stack_miss and reached(r, CAV.random_pockets(r["cen"], k, M, rng)):
            got.append(r["key"])
    rand_rec.append(len(got))

OUT = dict(cell=dict(bury=BURY, link=LINK, m=M, minsph=MINSPH), n_clean=len(CLEAN),
           stack_pool_misses=sorted(stack_miss), n_stack_misses=len(stack_miss),
           geom_recovers=sorted(geom_rec), n_geom_recovers=len(geom_rec),
           geom_pool_reach=float(np.mean(geom_all)),
           rand_recovers_per_draw=rand_rec, rand_recovers_mean=float(np.mean(rand_rec)),
           x5_threshold=3,
           x5_held=bool(len(geom_rec) >= 3 and len(geom_rec) > max(rand_rec)))
print("stack's K=30 pool misses %d of 37: %s" % (len(stack_miss), sorted(stack_miss)), flush=True)
print("geometry recovers %d of those: %s" % (len(geom_rec), sorted(geom_rec)), flush=True)
print("matched random recovers per draw: %s (mean %.1f)" % (rand_rec, np.mean(rand_rec)),
      flush=True)
print("X5 %s -- needs >= 3 recovered AND more than every random draw"
      % ("HELD" if OUT["x5_held"] else "REFUTED"), flush=True)
Path(sys.argv[2]).write_text(json.dumps(OUT, indent=1, sort_keys=True))
print("wrote", sys.argv[2], flush=True)
