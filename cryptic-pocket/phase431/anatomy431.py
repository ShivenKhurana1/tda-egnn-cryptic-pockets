#!/usr/bin/env python3
"""Phase 431 POST-HOC addendum: anatomy of the 14 clean-37 misses.

NOT pre-registered. prereg431.md section 2 requires anything added after a figure is seen to
be labelled post-hoc, and this is: it was written after the per-chain table showed that 7 of
the 14 misses already have a site residue inside the top-30 budget.

It asks, per missed chain, which stage actually failed:
  (a) reach    -- no pocket in the WHOLE pool covers the site, at any rank
  (b) ranking  -- a pocket within 8 A of the site centroid exists but is ranked below 3
  (c) criterion-- a pocket COVERS a real share of the site but no pocket is within 8 A

v1 of this script called (c) on judge()'s bare `overlap` flag and reported 4 chains. That was
wrong to interpret as a near-miss: the overlapping pockets hold 1 to 4 of 18 to 23 site
residues (4% to 17%), i.e. incidental edge contact, and their own DCC is 8.95 to 29.58 A, not
the pool-best DCC v1 printed beside them. (c) now requires COVER_FRAC of the site, so the
category means what its name says.

usage: anatomy431.py <records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup                               # noqa: E402

OUT_P = Path(sys.argv[2])
GEOM, MIN_SIZE, D, K, CUT, DEPTH = "grow", 3, 12.0, 30, 8.0, 3
COVER_FRAC = 0.25        # a pocket must hold >= this share of the site to count as covering it

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
CLEAN = [r for r in G["strict"] if not LK[r["source"]](r["key"])]
assert len(CLEAN) == 37, len(CLEAN)

rows = []
for r in CLEAN:
    J = judge(r, pockets(r["p"], r["cen"], GEOM, K, D, MIN_SIZE))
    ns = max(int(np.asarray(r["y"]).sum()), 1)
    dcc = [j["dcc"] for j in J]
    frac = [j["n_site"] / ns for j in J]
    hit = any(d <= CUT for d in dcc[:DEPTH])
    near = [i for i, d in enumerate(dcc) if d <= CUT]
    cov = [i for i, f in enumerate(frac) if f >= COVER_FRAC]
    tou = [i for i, j in enumerate(J) if bool(j["overlap"])]
    rows.append(dict(key=r["key"], hit=hit, n_pockets=len(J), n_site=ns,
                     best_dcc=float(min(dcc)) if dcc else None,
                     best_frac=float(max(frac)) if frac else 0.0,
                     rank_first_near=(near[0] + 1) if near else None,
                     rank_first_cover=(cov[0] + 1) if cov else None,
                     rank_first_touch=(tou[0] + 1) if tou else None,
                     dcc_at_first_touch=float(dcc[tou[0]]) if tou else None))

miss = [x for x in rows if not x["hit"]]
assert len(miss) == 14, len(miss)


def stage(x):
    if x["rank_first_near"] is not None:
        return "ranking"            # a within-8A pocket exists, ranked below 3
    if x["rank_first_cover"] is not None:
        return "criterion"          # covers >=25% of the site, but never within 8A of the centroid
    return "reach"                  # nothing in the pool covers the site


for x in rows:
    x["stage"] = "hit" if x["hit"] else stage(x)

print("--- the 14 misses, by the stage that actually failed (POST-HOC) ---", flush=True)
print("%-10s %5s %5s %9s %9s %9s %10s %s"
      % ("key", "npk", "site", "best DCC", "best cov", "rank<=8A", "rank cover", "stage"))
for x in sorted(miss, key=lambda z: (z["stage"], z["best_dcc"])):
    print("%-10s %5d %5d %9.2f %9.3f %9s %10s %s"
          % (x["key"], x["n_pockets"], x["n_site"], x["best_dcc"], x["best_frac"],
             x["rank_first_near"] if x["rank_first_near"] else "-",
             x["rank_first_cover"] if x["rank_first_cover"] else "-", x["stage"]))

cnt = {s: sum(1 for x in miss if x["stage"] == s) for s in ("reach", "ranking", "criterion")}
print("\nof 14 misses: reach %d | ranking %d | criterion %d" % (cnt["reach"], cnt["ranking"], cnt["criterion"]), flush=True)
print("mean pockets per chain over all 37: %.2f (the budget is %d)"
      % (np.mean([x["n_pockets"] for x in rows]), DEPTH), flush=True)
hdr = sum(1 for x in miss if x["stage"] == "ranking")
print("\nceiling if ranking alone were perfect on these 37: %d/37 = %.4f"
      % (23 + hdr, (23 + hdr) / 37), flush=True)

json.dump({"rows": rows, "counts": cnt, "post_hoc": True,
           "ceiling_if_ranking_perfect": (23 + hdr) / 37}, open(OUT_P, "w"), indent=1)
print("\nwrote %s" % OUT_P, flush=True)
