#!/usr/bin/env python3
"""Phase 380: the grouping-geometry sweep pre-registered in prereg380.md.

No model is run. The deployed 8-seed probabilities are regrouped into pockets with the Phase 327 code
verbatim, varying the grouping geometry -- `method`, the linkage distance `d`, and the `min_size` floor
that deletes small groups -- as well as the candidate count K and the report depth k.

Phase 379 swept K and depth at the adopted geometry and found the pool exhausted by the top 3. The
geometry is the remaining axis, and it is the only one that can change the number of pockets at FIXED
candidate count, so unlike K it need not dilute precision. Phase 327a swept 18 of these cells, on CV
only, on populations that are 77/114 leaked, and its winner sits at the maximum of its own d range.

usage: sweep380.py <p327_records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
# pockets327.py is a script: it reads the records pickle from sys.argv[1] at import. That is the file this
# script is given, so the import both loads the Phase 327 code and builds its groups.
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, summarise, G                      # noqa: E402
from homflags import load_flags, make_lookup, describe                   # noqa: E402

METHODS = ("link", "grow")
DS = (4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0)
KS = (20, 30, 40, 60)
MINS = (2, 3, 4)
DEPTHS = (1, 3, 6, 12)
ADOPTED = ("grow", 30, 12.0, 3)          # Phase 327's selection
PUB_DEPTH = 3
B, SEED = 10000, 0
# Phase 327a's own 18 configurations, the grid G4 reselects from.
PUB18 = ([("link", K, d, 3) for K in (20, 30, 40) for d in (6.0, 8.0, 10.0)]
         + [("grow", K, d, 3) for K in (20, 30, 40) for d in (8.0, 10.0, 12.0)])


def cname(c):
    return "%s_K%d_d%g_m%d" % c


# ---------------------------------------------------------------- populations
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}


def clean(r):
    """Homology-clean per the corrected flag files, never the `clean` field baked into the pickle."""
    return not LK[r["source"]](r["key"])


POP = {"cv": G["cv"], "strict114": G["strict"], "strict_clean": [r for r in G["strict"] if clean(r)],
       "testother166": G["test other"], "testother_clean": [r for r in G["test other"] if clean(r)]}
# Index of each population into its base group, so one pass of grouping per base group serves all five.
BASE = {"cv": "cv", "strict114": "strict", "strict_clean": "strict",
        "testother166": "test other", "testother_clean": "test other"}
_ID = {p: {id(r) for r in POP[p]} for p in POP}
SEL = {p: [i for i, r in enumerate(G[BASE[p]]) if id(r) in _ID[p]] for p in POP}

# Bootstrap resample indices are drawn ONCE per population and shared by every cell: the random draw is
# the expensive part, and common random numbers across cells make the cells' differences comparable.
RNG = np.random.default_rng(SEED)
IDX = {p: RNG.integers(0, len(POP[p]), (B, len(POP[p]))) for p in POP}
# CV is the selection instrument only (prereg section 2), so it gets no interval and no bootstrap.
BOOT = tuple(p for p in POP if p != "cv")


def ci(v, p):
    m = np.asarray(v, float)[IDX[p]].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(a, b, p):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = d[IDX[p]].mean(1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)))


def p20(rows):
    """Pooled top-20 residue precision, the guard's reference, exactly as pockets327.py computes it."""
    return sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in rows) / (20 * len(rows))


THR = {p: 0.8 * p20(POP[p]) for p in POP}


# ---------------------------------------------------------------- per-cell scoring
def at_depth(JS, k):
    """The Phase 327 metrics and the Phase 335 classes, with only the first k pockets shown."""
    n = len(JS)
    hit = np.array([any(j["dcc"] <= 8.0 for j in J[:k]) for J in JS])
    hit6 = np.array([any(j["dcc"] <= 6.0 for j in J[:k]) for J in JS])
    ov = np.array([any(j["overlap"] for j in J[:k]) for J in JS])
    cls = np.where(hit, "hit", np.where(ov, "near", "far"))
    shown_n = sum(sum(j["n"] for j in J[:k]) for J in JS)
    shown_site = sum(sum(j["n_site"] for j in J[:k]) for J in JS)
    size = float(np.mean([np.mean([j["n"] for j in J[:k]]) if J else 0.0 for J in JS]))
    return dict(n=n, success=float(hit.mean()), success6=float(hit6.mean()), overlap=float(ov.mean()),
                hit=int((cls == "hit").sum()), near=int((cls == "near").sum()), far=int((cls == "far").sum()),
                reach_top=float(((cls == "hit") | (cls == "near")).mean()), size=size,
                precision=shown_site / max(shown_n, 1), shown=shown_n / n,
                n_shown_pockets=float(np.mean([min(len(J), k) for J in JS])), _hit=hit)


def pool(JS):
    """Over every pocket in the cell regardless of rank: the ceiling of the candidate pool itself."""
    rd = np.array([any(j["dcc"] <= 8.0 for j in J) for J in JS])
    ro = np.array([any(j["overlap"] for j in J) for J in JS])
    return dict(reach_dcc=float(rd.mean()), reach_overlap=float(ro.mean()),
                n_pockets=float(np.mean([len(J) for J in JS])),
                size_all=float(np.mean([np.mean([j["n"] for j in J]) if J else 0.0 for J in JS])),
                _reach=rd)


CELLS = [(m, K, d, ms) for m in METHODS for K in KS for d in DS for ms in MINS]
print("cells %d  populations %s" % (len(CELLS), {p: len(POP[p]) for p in POP}))
print("guard thresholds (0.8 x pooled top-20 precision): "
      + "  ".join("%s %.4f" % (p, THR[p]) for p in POP))

RES = {}          # cell -> population -> dict(pool=..., k1..k12=...)
for c in CELLS:
    m, K, d, ms = c
    J = {g: [judge(r, pockets(r["p"], r["cen"], m, K, d, ms)) for r in G[g]] for g in ("cv", "strict", "test other")}
    per = {}
    for p in POP:
        JS = [J[BASE[p]][i] for i in SEL[p]]
        rec = {"pool": pool(JS)}
        for k in DEPTHS:
            rec["k%d" % k] = at_depth(JS, k)
        per[p] = rec
    RES[c] = per
print("scored %d cells" % len(RES))

OUT = {"config": dict(methods=list(METHODS), ds=list(DS), Ks=list(KS), min_sizes=list(MINS),
                      depths=list(DEPTHS), adopted=list(ADOPTED), bootstrap=B, seed=SEED,
                      cv_is_selection_only=True),
       "n": {p: len(POP[p]) for p in POP}, "p20": {p: float(p20(POP[p])) for p in POP},
       "guard_threshold": {p: float(THR[p]) for p in POP}}

# ---------------------------------------------------------------- gates (prereg section 5)
G2PUB = {"strict114": dict(s1=0.500, s3=0.693, s3_6=0.526, o3=0.851, prec=0.342, size=10.3, shown=26.6),
         "testother166": dict(s1=0.572, s3=0.777, s3_6=0.554, o3=0.867, prec=0.377, size=10.0, shown=26.6)}
# Per-field half-ulp of the precision p327a.log actually printed: fmt() writes rates to 3 decimals and
# `size`/`shown` to 1, so 10.3 is a rounded display of anything in [10.25, 10.35).
G2TOL = {"s1": 5.1e-4, "s3": 5.1e-4, "s3_6": 5.1e-4, "o3": 5.1e-4, "prec": 5.1e-4, "size": 5.1e-2, "shown": 5.1e-2}
G3PUB = {"strict114": (79, 19, 16), "testother166": (129, 15, 22)}
# p327a.log's own CV grid, transcribed: (success@1, @3, @3 6A, overlap@3, precision, size, shown).
G5PUB = {
    ("link", 20, 6.0, 3):  (0.468, 0.596, 0.424, 0.792, 0.395, 9.3, 15.5),
    ("link", 20, 8.0, 3):  (0.563, 0.603, 0.449, 0.816, 0.386, 16.9, 19.1),
    ("link", 20, 10.0, 3): (0.576, 0.591, 0.453, 0.826, 0.383, 18.4, 19.6),
    ("link", 30, 6.0, 3):  (0.514, 0.634, 0.457, 0.824, 0.331, 14.6, 25.1),
    ("link", 30, 8.0, 3):  (0.595, 0.613, 0.475, 0.845, 0.321, 26.1, 29.1),
    ("link", 30, 10.0, 3): (0.593, 0.603, 0.472, 0.853, 0.319, 27.7, 29.6),
    ("link", 40, 6.0, 3):  (0.549, 0.647, 0.467, 0.853, 0.281, 21.2, 34.9),
    ("link", 40, 8.0, 3):  (0.592, 0.603, 0.463, 0.868, 0.270, 34.8, 39.2),
    ("link", 40, 10.0, 3): (0.592, 0.601, 0.453, 0.872, 0.269, 36.5, 39.6),
    ("grow", 20, 8.0, 3):  (0.432, 0.657, 0.454, 0.793, 0.404, 5.0, 13.8),
    ("grow", 20, 10.0, 3): (0.463, 0.675, 0.476, 0.811, 0.395, 6.6, 16.6),
    ("grow", 20, 12.0, 3): (0.517, 0.661, 0.483, 0.817, 0.389, 9.1, 18.0),
    ("grow", 30, 8.0, 3):  (0.416, 0.671, 0.443, 0.801, 0.357, 6.0, 18.0),
    ("grow", 30, 10.0, 3): (0.450, 0.696, 0.474, 0.826, 0.341, 8.0, 23.2),
    ("grow", 30, 12.0, 3): (0.514, 0.699, 0.524, 0.838, 0.330, 10.2, 26.7),
    ("grow", 40, 8.0, 3):  (0.404, 0.670, 0.425, 0.804, 0.322, 6.9, 20.8),
    ("grow", 40, 10.0, 3): (0.436, 0.693, 0.470, 0.843, 0.303, 9.4, 28.2),
    ("grow", 40, 12.0, 3): (0.501, 0.711, 0.514, 0.857, 0.286, 11.7, 34.1),
}
FIELDS = ("s1", "s3", "s3_6", "o3", "prec", "size", "shown")
fails = []

g1 = {"cv": len(POP["cv"]), "testother166": len(POP["testother166"]), "strict114": len(POP["strict114"])}
if g1 != {"cv": 760, "testother166": 166, "strict114": 114}:
    fails.append("G1 chain counts %s" % g1)
print("\nG1 chain counts", g1, "PASSED" if "G1" not in "".join(fails) else "FAILED")

g2 = {}
for p, pub in G2PUB.items():
    m = summarise([judge(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in POP[p]], top=PUB_DEPTH)
    g2[p] = {k: float(m[k]) for k in pub}
    bad = {k: (round(float(m[k]), 4), pub[k]) for k in pub if abs(float(m[k]) - pub[k]) > G2TOL[k]}
    print("G2 %-14s %s | %s" % (p, "ok" if not bad else "MISMATCH %s" % bad,
                                "  ".join("%s %.4f/%s" % (k, float(m[k]), pub[k]) for k in pub)))
    if bad:
        fails.append("G2 %s %s" % (p, bad))

g3 = {}
for p, pub in G3PUB.items():
    d = RES[ADOPTED][p]["k%d" % PUB_DEPTH]
    g3[p] = (d["hit"], d["near"], d["far"])
    print("G3 %-14s %s vs published %s %s" % (p, g3[p], pub, "ok" if g3[p] == pub else "MISMATCH"))
    if g3[p] != pub:
        fails.append("G3 %s %s vs %s" % (p, g3[p], pub))

# G4: reselect from Phase 327a's own 18 configurations, on CV, under the guard.
cand = []
for c in PUB18:
    d = RES[c]["cv"]["k%d" % PUB_DEPTH]
    if d["size"] <= 25.0 and d["precision"] >= THR["cv"]:
        cand.append((c, d["success"]))
g4 = max(cand, key=lambda t: t[1])[0] if cand else None
print("G4 reselection over Phase 327a's 18 configs: %s of %d guard-passing -> %s"
      % (cname(g4) if g4 else None, len(cand), "ok" if g4 == ADOPTED else "MISMATCH, expected %s" % cname(ADOPTED)))
if g4 != ADOPTED:
    fails.append("G4 reselected %s, expected %s" % (g4, ADOPTED))

OUT["gates"] = dict(G1=g1, G2=g2, G3={k: list(v) for k, v in g3.items()},
                    G4=dict(reselected=cname(g4) if g4 else None, expected=cname(ADOPTED),
                            n_guard_passing=len(cand)), failures=fails, passed=not fails)
if fails:
    print("\nGATES FAILED, no sweep figure is reported:")
    for f in fails:
        print("  " + f)
    json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
    sys.exit(1)
print("\nall hard gates passed; the rebuilt instrument reselects Phase 327's configuration\n")

# G5 (diagnostic): every published CV cell against the computed value. Pre-registered as NOT a gate,
# because p327a.log (CV success@3 0.699) and p335_precheck.log (cv hit 528 = 0.6947) disagree with each
# other by about 3 chains on this very configuration, and the rebuild agrees with the later artifact.
print("G5 diagnostic: Phase 327a's CV grid, computed minus published")
print("  cell                    " + "".join("%9s" % f for f in FIELDS))
g5 = {}
for c in PUB18:
    d = RES[c]["cv"]["k%d" % PUB_DEPTH]
    got = (RES[c]["cv"]["k1"]["success"], d["success"], d["success6"], d["overlap"], d["precision"], d["size"], d["shown"])
    diff = [got[i] - G5PUB[c][i] for i in range(len(FIELDS))]
    g5[cname(c)] = dict(computed=[float(x) for x in got], published=list(G5PUB[c]),
                        diff=[float(x) for x in diff])
    print("  %-22s " % cname(c) + "".join("%+9.4f" % x for x in diff))
md = {f: max(abs(g5[cname(c)]["diff"][i]) for c in PUB18) for i, f in enumerate(FIELDS)}
print("  max |diff| over the 18 cells: " + "  ".join("%s %.4f" % (f, md[f]) for f in FIELDS))
OUT["G5_cv_vs_p327a"] = dict(cells=g5, max_abs_diff=md)

# ---------------------------------------------------------------- the sweep
OUT["sweep"] = {}
for p in POP:
    OUT["sweep"][p] = {}
    for c in CELLS:
        rec = {"pool": {k: v for k, v in RES[c][p]["pool"].items() if not k.startswith("_")}}
        for k in DEPTHS:
            d = RES[c][p]["k%d" % k]
            r = {kk: v for kk, v in d.items() if not kk.startswith("_")}
            r["guard"] = bool(d["size"] <= 25.0 and d["precision"] >= THR[p])
            if p in BOOT:
                r["success_ci"] = ci(d["_hit"], p)
                r["vs_adopted"] = paired(d["_hit"], RES[ADOPTED][p]["k%d" % PUB_DEPTH]["_hit"], p)
            rec["k%d" % k] = r
        if p in BOOT:
            rec["pool"]["reach_dcc_ci"] = ci(RES[c][p]["pool"]["_reach"], p)
            rec["pool"]["reach_vs_adopted"] = paired(RES[c][p]["pool"]["_reach"],
                                                     RES[ADOPTED][p]["pool"]["_reach"], p)
        OUT["sweep"][p][cname(c)] = rec

# ---- printed views: the geometry plane at the adopted min_size, then the min_size variants
for p in ("cv", "strict_clean"):
    print("=" * 118)
    print("%s  n=%d  guard: size <= 25 and precision >= %.4f   [min_size=3, depth=3]"
          % (p, len(POP[p]), THR[p]))
    print("  method   K    d=4     d=6     d=8     d=10    d=12    d=14    d=16     (success@3; * = guard-passing)")
    for m in METHODS:
        for K in KS:
            cells = [RES[(m, K, d, 3)][p]["k3"] for d in DS]
            row = "  %-7s %3d  " % (m, K)
            for d in cells:
                ok = d["size"] <= 25.0 and d["precision"] >= THR[p]
                row += "%.3f%s " % (d["success"], "*" if ok else " ")
            print(row)
    print("  pockets generated per chain (pool), same layout:")
    for m in METHODS:
        for K in KS:
            print("  %-7s %3d  " % (m, K) + " ".join("%5.2f " % RES[(m, K, d, 3)][p]["pool"]["n_pockets"] for d in DS))

print("=" * 118)
print("min_size variants at K=30, depth=3 (success@3 / precision / pockets; * = guard-passing)")
for p in ("cv", "strict_clean"):
    print("  %s:" % p)
    for m in METHODS:
        for ms in MINS:
            row = "    %-5s min_size=%d  " % (m, ms)
            for d in DS:
                c = (m, 30, d, ms)
                dd = RES[c][p]["k3"]
                ok = dd["size"] <= 25.0 and dd["precision"] >= THR[p]
                row += "%.3f/%.2f/%.1f%s " % (dd["success"], dd["precision"], RES[c][p]["pool"]["n_pockets"],
                                              "*" if ok else " ")
            print(row)

# ---- CV selection table: every guard-passing cell, best first
sel = sorted([(c, RES[c]["cv"]["k3"]) for c in CELLS
              if RES[c]["cv"]["k3"]["size"] <= 25.0 and RES[c]["cv"]["k3"]["precision"] >= THR["cv"]],
             key=lambda t: -t[1]["success"])
print("=" * 118)
print("CV selection (depth 3, guard-passing only): %d of %d cells pass; adopted cell rank %d of %d"
      % (len(sel), len(CELLS),
         1 + [c for c, _ in sel].index(ADOPTED) if ADOPTED in [c for c, _ in sel] else -1, len(sel)))
for c, d in sel[:15]:
    print("  %-22s success@3 %.4f  precision %.3f  size %5.1f  shown %5.1f  pockets %.2f%s"
          % (cname(c), d["success"], d["precision"], d["size"], d["shown"],
             RES[c]["cv"]["pool"]["n_pockets"], "   <- ADOPTED" if c == ADOPTED else ""))
OUT["cv_selection"] = [dict(cell=cname(c), success=d["success"], precision=d["precision"], size=d["size"],
                            shown=d["shown"], adopted=(c == ADOPTED)) for c, d in sel]

# ---------------------------------------------------------------- verdicts (prereg section 6)
P = "strict_clean"
ad = RES[ADOPTED][P]["k%d" % PUB_DEPTH]
ad_cv = RES[ADOPTED]["cv"]["k%d" % PUB_DEPTH]["success"]
ad_reach = RES[ADOPTED][P]["pool"]["reach_dcc"]
gp = [(c, k) for c in CELLS for k in DEPTHS
      if OUT["sweep"][P][cname(c)]["k%d" % k]["guard"]]
v1 = [(c, k, OUT["sweep"][P][cname(c)]["k%d" % k]) for c, k in gp
      if OUT["sweep"][P][cname(c)]["k%d" % k]["vs_adopted"]["lo"] > 0]
best_clean = max(gp, key=lambda t: OUT["sweep"][P][cname(t[0])]["k%d" % t[1]]["success"], default=None)
cvgp = [c for c in CELLS if RES[c]["cv"]["k3"]["size"] <= 25.0 and RES[c]["cv"]["k3"]["precision"] >= THR["cv"]]
v2 = [(c, RES[c]["cv"]["k3"]["success"]) for c in cvgp if c[2] > 12.0
      and RES[c]["cv"]["k3"]["success"] - ad_cv >= 0.02]
v3 = [(c, RES[c]["cv"]["k3"]["success"]) for c in cvgp if c[3] != 3
      and RES[c]["cv"]["k3"]["success"] - ad_cv >= 0.02]
v4 = [(c, OUT["sweep"][P][cname(c)]["pool"]) for c in CELLS if c[1] == 30
      and OUT["sweep"][P][cname(c)]["pool"]["reach_vs_adopted"]["lo"] > 0]
best_any = max(CELLS, key=lambda c: RES[c][P]["k3"]["success"])
V = dict(
    geometry_beats_adopted_on_clean=dict(
        n_guard_passing=len(gp), n_beating=len(v1),
        best=dict(cell=cname(best_clean[0]), depth=best_clean[1],
                  success=OUT["sweep"][P][cname(best_clean[0])]["k%d" % best_clean[1]]["success"],
                  vs_adopted=OUT["sweep"][P][cname(best_clean[0])]["k%d" % best_clean[1]]["vs_adopted"]),
        verdict=bool(v1)),
    d12_is_a_boundary_artifact=dict(
        adopted_cv=ad_cv, n_beating=len(v2),
        best=(dict(cell=cname(max(v2, key=lambda t: t[1])[0]), cv=max(v2, key=lambda t: t[1])[1]) if v2 else None),
        verdict=bool(v2)),
    min_size_is_a_live_lever=dict(
        adopted_cv=ad_cv, n_beating=len(v3),
        best=(dict(cell=cname(max(v3, key=lambda t: t[1])[0]), cv=max(v3, key=lambda t: t[1])[1]) if v3 else None),
        verdict=bool(v3)),
    geometry_raises_the_pool_ceiling=dict(
        adopted_reach=ad_reach, n_beating=len(v4),
        best=(dict(cell=cname(max(v4, key=lambda t: t[1]["reach_dcc"])[0]),
                   reach=max(v4, key=lambda t: t[1]["reach_dcc"])[1]["reach_dcc"],
                   vs_adopted=max(v4, key=lambda t: t[1]["reach_dcc"])[1]["reach_vs_adopted"]) if v4 else None),
        verdict=bool(v4)),
    guard_binds_the_geometry_axis=dict(
        best_cell_overall=cname(best_any), best_success=RES[best_any][P]["k3"]["success"],
        guard=OUT["sweep"][P][cname(best_any)]["k3"]["guard"],
        verdict=bool(not OUT["sweep"][P][cname(best_any)]["k3"]["guard"])),
)
OUT["verdicts"] = V
print("=" * 118)
print("pre-registered verdicts on %s (n=%d); adopted cell %s depth %d: success %.4f, CV %.4f, reach %.4f"
      % (P, len(POP[P]), cname(ADOPTED), PUB_DEPTH, ad["success"], ad_cv, ad_reach))
for k, v in V.items():
    print("  %-34s %s" % (k, json.dumps({a: b for a, b in v.items() if a != "verdict"})))
    print("  %-34s -> %s" % ("", "YES" if v["verdict"] else "no"))

json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
print("\nwrote", sys.argv[2])
