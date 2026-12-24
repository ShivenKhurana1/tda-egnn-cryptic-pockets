#!/usr/bin/env python3
"""Phase 406: the hit-criterion audit pre-registered in prereg406.md.

No model is run and no label is changed. The deployed probabilities, the Phase 327 grouping code and the
published labels are all untouched; only the function that turns a pocket into a hit varies.

usage: audit406.py <p327_records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                 # noqa: E402
from homflags import load_flags, make_lookup, describe                   # noqa: E402

OUT = Path(sys.argv[2]).resolve()
ADOPTED = ("grow", 30, 12.0, 3)
DEPTH = 3
CUT = 8.0
THRS = (6.0, 8.0, 10.0)
PRIMARY = 8.0
B, SEED = 10000, 0
PUB18 = ([("link", K, d) for K in (20, 30, 40) for d in (6.0, 8.0, 10.0)]
         + [("grow", K, d) for K in (20, 30, 40) for d in (8.0, 10.0, 12.0)])
PUB = {"strict114": {"s3": 0.6929824561403509, "s1": 0.5},
       "cv": {"s3": 0.6947368421052632, "s1": 0.5223684210526316}}

# ---------------------------------------------------------------- populations (Phase 380's definitions)
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])
POP = {"cv": G["cv"], "strict114": G["strict"], "strict_clean": [r for r in G["strict"] if clean(r)],
       "testother166": G["test other"], "testother_clean": [r for r in G["test other"] if clean(r)]}
print("populations:", {p: len(v) for p, v in POP.items()})

# ---------------------------------------------------------------- lobe decomposition
def lobes(r, thr):
    """Single-linkage clusters of the labelled site residues' centroids; returns the list of lobe centroids."""
    c = r["cen"][r["y"].astype(bool)]
    if len(c) == 0:
        return []
    if len(c) == 1:
        return [c[0]]
    lab = fcluster(linkage(pdist(c), method="single"), t=thr, criterion="distance")
    return [c[lab == k].mean(0) for k in np.unique(lab)]


def geometry(r, thr):
    c = r["cen"][r["y"].astype(bool)]
    sc = c.mean(0)
    disp = float(np.linalg.norm(c - sc, axis=1).min())          # nearest site residue to the scoring point
    return dict(n_site=int(len(c)), n_lobes=len(lobes(r, thr)), displacement=disp, unhittable=disp > CUT)


# ---------------------------------------------------------------- the four criteria on one pocket list
def verdicts(r, pk, lb):
    """A, B, C, D per pocket, in pocket order. One pockets() call feeds all four, so they cannot diverge."""
    js = judge(r, pk)
    out = []
    for q, j in zip(pk, js):
        d_near = min((float(np.linalg.norm(q["centre"] - L)) for L in lb), default=np.inf)
        out.append(dict(A=j["dcc"] <= CUT, B=j["overlap"], C=j["n_site"] >= 3, D=d_near <= CUT,
                        dcc=j["dcc"], dnear=d_near))
    return out


def hits(vs, key, depth):
    return any(v[key] for v in vs[:depth])


R = {"gates": {}, "v1": {}, "v2": {}, "v3": {}, "v4": {}}

# one grouping pass per record at the adopted configuration, reused by every criterion and every population
print("grouping at the adopted configuration", ADOPTED)
PK, LB, GEO = {}, {}, {}
for g in ("cv", "strict", "test other"):
    for r in G[g]:
        k = (g, r["key"])
        PK[k] = pockets(r["p"], r["cen"], ADOPTED[0], ADOPTED[1], ADOPTED[2], ADOPTED[3])
        LB[k] = {t: lobes(r, t) for t in THRS}
        GEO[k] = {t: geometry(r, t) for t in THRS}
BASE = {"cv": "cv", "strict114": "strict", "strict_clean": "strict",
        "testother166": "test other", "testother_clean": "test other"}

def V(p, thr):
    g = BASE[p]
    return [(r, verdicts(r, PK[(g, r["key"])], LB[(g, r["key"])][thr])) for r in POP[p]]

# ---------------------------------------------------------------- GATE R
print("\n== GATE R -- criterion A reproduces the published figures")
gr = True
for p in ("strict114", "cv"):
    vs = V(p, PRIMARY)
    s3 = float(np.mean([hits(v, "A", DEPTH) for _, v in vs])); s1 = float(np.mean([hits(v, "A", 1) for _, v in vs]))
    ok = abs(s3 - PUB[p]["s3"]) < 1e-12 and abs(s1 - PUB[p]["s1"]) < 1e-12
    gr = gr and ok
    print("   %-11s success@3 %.13f (published %.13f) | success@1 %.13f (published %.13f) %s"
          % (p, s3, PUB[p]["s3"], s1, PUB[p]["s1"], "ok" if ok else "MISMATCH"))
    R["gates"].setdefault("R", {})[p] = {"s3": s3, "s1": s1, "published_s3": PUB[p]["s3"], "published_s1": PUB[p]["s1"], "ok": ok}
assert gr, "GATE R FAILED -- this phase's code path does not reproduce the published figures; the comparison would be between code versions"
print("   GATE R PASSED")

# ---------------------------------------------------------------- GATE L
print("\n== GATE L -- on single-lobe chains, criterion D is criterion A by construction")
worst, n1 = 0.0, 0
diff = []
for g in ("cv", "strict", "test other"):
    for r in G[g]:
        k = (g, r["key"])
        if GEO[k][PRIMARY]["n_lobes"] != 1:
            continue
        n1 += 1
        vs = verdicts(r, PK[k], LB[k][PRIMARY])
        for v in vs:
            worst = max(worst, abs(v["dcc"] - v["dnear"]))
            if v["A"] != v["D"]:
                diff.append(r["key"])
print("   single-lobe chains %d | max |dcc_A - dcc_D| %.3e | chains where the verdicts differ %d" % (n1, worst, len(diff)))
R["gates"]["L"] = {"single_lobe_chains": n1, "max_abs_dcc_delta": worst, "n_verdict_differences": len(diff)}
assert not diff and worst < 1e-9, "GATE L FAILED -- the lobe clustering is buggy, not the published rule"
print("   GATE L PASSED")

# ---------------------------------------------------------------- V1
print("\n== V1 -- how often does the defect occur?")
for p in POP:
    g = BASE[p]
    row = {}
    for t in THRS:
        ge = [GEO[(g, r["key"])][t] for r in POP[p]]
        row["thr_%g" % t] = dict(n=len(ge),
                                 multilobe=sum(1 for x in ge if x["n_lobes"] > 1),
                                 unhittable=sum(1 for x in ge if x["unhittable"]),
                                 mean_lobes=float(np.mean([x["n_lobes"] for x in ge])),
                                 median_displacement=float(np.median([x["displacement"] for x in ge])),
                                 max_displacement=float(np.max([x["displacement"] for x in ge])))
    R["v1"][p] = row
    a = row["thr_%g" % PRIMARY]
    print("   %-16s n %4d | multi-lobe %4d (%.1f%%) | unhittable %3d (%.1f%%) | displacement median %.2f A, max %.2f A"
          % (p, a["n"], a["multilobe"], 100 * a["multilobe"] / a["n"], a["unhittable"], 100 * a["unhittable"] / a["n"],
             a["median_displacement"], a["max_displacement"]))
print("   lobe-count sensitivity (multi-lobe share at 6 / 8 / 10 A):")
for p in POP:
    print("     %-16s %s" % (p, " / ".join("%.3f" % (R["v1"][p]["thr_%g" % t]["multilobe"] / R["v1"][p]["thr_%g" % t]["n"]) for t in THRS)))

# ---------------------------------------------------------------- V2
print("\n== V2 -- how much does the criterion move the figure?")
RNG = np.random.default_rng(SEED)
IDX = {p: RNG.integers(0, len(POP[p]), (B, len(POP[p]))) for p in POP}
for p in POP:
    vs = V(p, PRIMARY)
    row = {}
    for c in "ABCD":
        row[c] = {"s1": float(np.mean([hits(v, c, 1) for _, v in vs])),
                  "s3": float(np.mean([hits(v, c, DEPTH) for _, v in vs]))}
    a = np.array([hits(v, "A", DEPTH) for _, v in vs], float)
    for c in "BCD":
        b = np.array([hits(v, c, DEPTH) for _, v in vs], float)
        dd = b - a
        bs = dd[IDX[p]].mean(1)
        row["%s_minus_A" % c] = {"delta": float(dd.mean()),
                                 "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                                 "excludes_zero": bool(np.percentile(bs, 2.5) > 0 or np.percentile(bs, 97.5) < 0)}
    # sensitivity of D to the lobe threshold
    row["D_by_threshold"] = {"thr_%g" % t: float(np.mean([hits(v, "D", DEPTH) for _, v in V(p, t)])) for t in THRS}
    R["v2"][p] = row
    print("   %-16s A %.4f | B %.4f | C %.4f | D %.4f    D-A %+0.4f [%+0.4f, %+0.4f]%s"
          % (p, row["A"]["s3"], row["B"]["s3"], row["C"]["s3"], row["D"]["s3"],
             row["D_minus_A"]["delta"], row["D_minus_A"]["lo"], row["D_minus_A"]["hi"],
             " *" if row["D_minus_A"]["excludes_zero"] else ""))
print("   D by lobe threshold (6 / 8 / 10 A):")
for p in POP:
    print("     %-16s %s" % (p, " / ".join("%.4f" % R["v2"][p]["D_by_threshold"]["thr_%g" % t] for t in THRS)))

# ---------------------------------------------------------------- V3
print("\n== V3 -- does criterion D reselect a different grouping configuration?")
P20 = sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in G["cv"]) / (20 * len(G["cv"]))
grid = {}
for c in PUB18:
    pk = {r["key"]: pockets(r["p"], r["cen"], c[0], c[1], c[2], 3) for r in G["cv"]}
    sz, nsit, ntot, hA, hD = [], 0, 0, [], []
    for r in G["cv"]:
        js = judge(r, pk[r["key"]])[:DEPTH]
        vs = verdicts(r, pk[r["key"]], LB[("cv", r["key"])][PRIMARY])
        sz.append(np.mean([j["n"] for j in js]) if js else 0)
        nsit += sum(j["n_site"] for j in js); ntot += sum(j["n"] for j in js)
        hA.append(hits(vs, "A", DEPTH)); hD.append(hits(vs, "D", DEPTH))
    prec = nsit / max(ntot, 1)
    grid[c] = dict(size=float(np.mean(sz)), prec=float(prec), sA=float(np.mean(hA)), sD=float(np.mean(hD)),
                   guard_ok=bool(np.mean(sz) <= 25 and prec >= 0.8 * P20))
ok = [c for c in PUB18 if grid[c]["guard_ok"]]
selA = max(ok, key=lambda c: grid[c]["sA"]); selD = max(ok, key=lambda c: grid[c]["sD"])
R["v3"] = {"p20": float(P20), "guard_threshold": float(0.8 * P20),
           "grid": {"%s_K%d_d%g" % c: grid[c] for c in PUB18},
           "selected_under_A": "%s_K%d_d%g" % selA, "selected_under_D": "%s_K%d_d%g" % selD,
           "unchanged": selA == selD, "n_guard_ok": len(ok)}
print("   guard threshold %.4f | configurations passing the guard %d/18" % (0.8 * P20, len(ok)))
print("   selected under A: %s (success@3 %.4f) | under D: %s (success@3 %.4f) | unchanged: %s"
      % (selA, grid[selA]["sA"], selD, grid[selD]["sD"], selA == selD))

# ---------------------------------------------------------------- V4
print("\n== V4 -- Phase 398's pool exhaustion, recounted under D")
for p in POP:
    vs = V(p, PRIMARY)
    noA = [r["key"] for r, v in vs if not any(x["A"] for x in v)]
    noD = [r["key"] for r, v in vs if not any(x["D"] for x in v)]
    R["v4"][p] = {"n": len(vs), "no_hit_anywhere_A": len(noA), "no_hit_anywhere_D": len(noD),
                  "recovered": len(noA) - len(noD), "examples_recovered": sorted(set(noA) - set(noD))[:12]}
    print("   %-16s n %4d | no hit at any depth: A %3d, D %3d | recovered by D %3d"
          % (p, len(vs), len(noA), len(noD), len(noA) - len(noD)))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(R, indent=1, sort_keys=True) + "\n")
print("\nwrote", OUT)
