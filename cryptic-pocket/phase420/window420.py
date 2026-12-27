#!/usr/bin/env python3
"""Phase 420: the alpha-sphere radius window sweep pre-registered in prereg420.md.

cavity416.py fixes the window at fpocket's [3.4, 6.2] and says "not swept". This sweeps it over 36 windows.

Buriedness is computed on a sphere's CENTRE and is independent of the radius window, so the spheres are
computed once with a wide window and every swept window is a subset of that cache. GATE W is what makes that
sound: filtering the wide cache to the published window must reproduce cavity416.spheres() bit-identically.

Ranking is G0 -- summed residue probability -- and only G0. Phase 419 settled the ranker question.

usage: window420.py <records.pkl> <wide_cache.pkl> <out.json>
"""
import json, sys, time, pickle
from math import comb
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay, cKDTree

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402
import cavity416                                                           # noqa: E402
from cavity416 import spheres, cluster, to_pockets, random_pockets, atoms  # noqa: E402

CUT, DEPTHS = 8.0, (1, 3)
ADOPTED = ("grow", 30, 12.0, 3)
BURY, LINK, MINSPH = 55, 3.0, 4            # Phase 416's best cell, held fixed (prereg420.md section 6)
M_PRIMARY, M_ANCHOR = 9, 10
ANCHOR = (3.4, 6.2)                        # fpocket's published window
R_MINS = (2.8, 3.0, 3.2, 3.4, 3.8, 4.2)
R_MAXS = (5.0, 5.6, 6.2, 7.0, 8.0, 10.0)
WIDE = (2.6, 12.0)
RAND_SEEDS = (4200, 4201, 4202)

# ---------------------------------------------------------------- lifted verbatim
def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "comb": comb}
exec(compile(_lift("phase416/sweep416.py", "def by_stack(", "def by_oracle("),
             "sweep416.py::by_stack", "exec"), _ns)                        # noqa: S102
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n"
             + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
exec(compile(_lift("phase417/paired417.py", "def mcnemar(", "\n\nOUT = {"),
             "paired417.py::mcnemar", "exec"), _ns)                        # noqa: S102
by_stack, measure, mcnemar = _ns["by_stack"], _ns["measure"], _ns["mcnemar"]
print("lifted by_stack + measure (sweep416) and mcnemar (paired417)", flush=True)

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if _clean(r)], "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)


def wide_spheres(r, lo, hi):
    """cavity416.spheres() with the window widened. Identical arithmetic; only `keep` differs."""
    A, own = atoms(r)
    if len(A) < 5:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64)
    S = Delaunay(A).simplices
    p0 = A[S[:, 0]]
    M = 2.0 * (A[S[:, 1:]] - p0[:, None, :])
    b = (A[S[:, 1:]] ** 2).sum(2) - (p0 ** 2).sum(1)[:, None]
    ok = np.abs(np.linalg.det(M)) > 1e-8
    c = np.full((len(S), 3), np.nan)
    if ok.any():
        c[ok] = np.linalg.solve(M[ok], b[ok])
    rad = np.linalg.norm(c - p0, axis=1)
    keep = ok & (rad >= lo) & (rad <= hi)
    c, rad = c[keep], rad[keep]
    nb = cKDTree(A).query_ball_point(c, cavity416.BURY_RADIUS, return_length=True) if len(c) else \
        np.zeros(0, dtype=np.int64)
    return c, rad, np.asarray(nb, dtype=np.int64)


def cav(r, c, rad, nb, lo, hi, m):
    """Cavities for one chain from the cached wide spheres, filtered to [lo, hi]."""
    w = (rad >= lo) & (rad <= hi)
    return to_pockets(r["cen"], cluster(c[w], nb[w], BURY, LINK, MINSPH), m)


# ================================================================ driver
t00 = time.time()
RECS = pickle.load(open(sys.argv[1], "rb"))
RECS = RECS if isinstance(RECS, list) else list(RECS.values())
CACHE = Path(sys.argv[2])

if CACHE.exists():
    SPH = pickle.load(open(CACHE, "rb"))
    print("wide sphere cache loaded: %d chains" % len(SPH), flush=True)
else:
    SPH, t0 = {}, time.time()
    for i, r in enumerate(RECS):
        c, rad, nb = wide_spheres(r, *WIDE)
        SPH[r["key"]] = (c.astype(np.float64), rad.astype(np.float64), nb.astype(np.int64))
        if (i + 1) % 250 == 0:
            print("  wide spheres %d/%d  %.0fs" % (i + 1, len(RECS), time.time() - t0), flush=True)
    pickle.dump(SPH, open(CACHE, "wb"), protocol=4)
    print("wide spheres [%.1f, %.1f] for %d chains in %.0fs, mean %.0f per chain"
          % (WIDE[0], WIDE[1], len(SPH), time.time() - t0,
             np.mean([len(v[0]) for v in SPH.values()])), flush=True)

OUT = {"config": dict(bury=BURY, link=LINK, minsph=MINSPH, m_primary=M_PRIMARY, m_anchor=M_ANCHOR,
                      anchor=list(ANCHOR), r_mins=list(R_MINS), r_maxs=list(R_MAXS), wide=list(WIDE),
                      adopted=list(ADOPTED), cut=CUT, rand_seeds=list(RAND_SEEDS)),
       "n": {k: len(v) for k, v in POP.items()}, "gates": {}, "sweep": {}, "paired": {}}
fails = []

# ---- GATE W: subsetting the wide cache equals recomputing at the published window
wf = 0
for r in RECS[:120]:
    c0, rad0, nb0, _A = spheres(r)                       # cavity416, published window
    c, rad, nb = SPH[r["key"]]
    w = (rad >= ANCHOR[0]) & (rad <= ANCHOR[1])
    if not (np.array_equal(c[w], c0) and np.array_equal(rad[w], rad0) and np.array_equal(nb[w], nb0)):
        wf += 1
if wf:
    fails.append("GATE W: the wide cache filtered to the published window differs on %d chains" % wf)
print("GATE W %s -- wide cache filtered to [3.4, 6.2] equals cavity416.spheres() on 120 chains"
      % ("PASSED" if not wf else "FAILED"), flush=True)

# ---- the reference, GATE A2
PUB = {"cv": 0.6947368421052632, "strict114": 0.6929824561404,
       "clean37": 0.6216216216216216, "testother166": 0.7771084337349398}
REF, ADOPT_HIT = {}, {}
for nm, rows in POP.items():
    JS = [judge(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in rows]
    REF[nm] = measure(JS)
    ADOPT_HIT[nm] = [any(j["dcc"] <= CUT for j in J[:3]) for J in JS]
    if abs(REF[nm]["s3"] - PUB[nm]) > 1e-12:
        fails.append("GATE A2: %s %.13f vs published %.13f" % (nm, REF[nm]["s3"], PUB[nm]))
print("GATE A2 %s -- the adopted configuration against the four published figures"
      % ("PASSED" if not any(f.startswith("GATE A2") for f in fails) else "FAILED"), flush=True)
P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
P408KEY = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37", "testother166": "testother166"}
THR = {nm: float(P408["d1"][P408KEY[nm]][0]["guard_prec_threshold"]) for nm in POP}
OUT["reference"] = {nm: {k: REF[nm][k] for k in ("s1", "s3", "prec3", "size3", "shown3")} for nm in POP}
OUT["guard_threshold"] = THR

# ---- GATE A: the anchor window reproduces Phase 416's stored figures (m=10)
P416 = json.loads((CP / "phase416" / "out" / "phase416_cavity.json").read_text())["sweep"]
failA, nA = [], 0
for nm, rows in POP.items():
    k = "%s|b55_l3_m10_s4|geom|stack" % nm
    assert k in P416, "stored key missing: " + k
    JS = [judge(r, by_stack(cav(r, *SPH[r["key"]], ANCHOR[0], ANCHOR[1], M_ANCHOR), r)) for r in rows]
    got = measure(JS)
    for f in ("s3", "s1", "prec3", "size3", "shown3", "reach"):
        nA += 1
        if abs(got[f] - P416[k][f]) > 1e-12:
            failA.append("%s %s %.13f vs stored %.13f" % (nm, f, got[f], P416[k][f]))
assert nA == 24, "GATE A compared %d cells, expected 24" % nA
if failA:
    fails.append("GATE A: " + "; ".join(failA[:4]))
print("GATE A %s -- the anchor window against Phase 416's stored geom|stack, %d cells"
      % ("PASSED" if not failA else "FAILED", nA), flush=True)

# ---- GATE B: no probability enters the generator
bf = 0
for r in RECS[:150]:
    r2 = dict(r); r2["p"] = r["p"][::-1].copy()
    a = cav(r, *SPH[r["key"]], ANCHOR[0], ANCHOR[1], M_PRIMARY)
    b = cav(r2, *SPH[r2["key"]], ANCHOR[0], ANCHOR[1], M_PRIMARY)
    if len(a) != len(b) or any(not np.array_equal(x["idx"], y["idx"]) for x, y in zip(a, b)):
        bf += 1
if bf:
    fails.append("GATE B: cavity sets changed on %d chains under reversed probabilities" % bf)
print("GATE B %s -- cavity sets bit-identical under reversed probabilities, 150 chains"
      % ("PASSED" if not bf else "FAILED"), flush=True)

# ================================================================ the sweep
print("\n%-13s %8s %8s %8s %8s %8s %8s %7s %7s %-11s"
      % ("window", "cv_s3", "rand", "strict", "clean37", "other", "prec3", "shown3", "npk", "guard"),
      flush=True)
HIT, CELLS = {}, []
for lo in R_MINS:
    for hi in R_MAXS:
        tag = "r%.1f-%.1f" % (lo, hi)
        CELLS.append(tag)
        t0 = time.time()
        rec, hits = {}, {}
        for nm, rows in POP.items():
            PK = [cav(r, *SPH[r["key"]], lo, hi, M_PRIMARY) for r in rows]
            JS = [judge(r, by_stack(pk, r)) for r, pk in zip(rows, PK)]
            rec[nm] = {k: measure(JS)[k] for k in ("s1", "s3", "prec1", "prec3", "size3", "shown3",
                                                   "reach", "n_pockets")}
            hits[nm] = [any(j["dcc"] <= CUT for j in J[:3]) for J in JS]
            rec[nm]["guard_size_ok"] = bool(rec[nm]["size3"] <= 25.0)
            rec[nm]["guard_prec_ok"] = bool(rec[nm]["prec3"] >= THR[nm])
            if nm == "cv":                      # GATE C and the matched control, CV only
                bad = sum(1 for r, pk in zip(rows, PK) for q in pk
                          if len(q["idx"]) != min(M_PRIMARY, len(r["cen"])))
                if bad:
                    fails.append("GATE C: %s has %d cavities without m residues" % (tag, bad))
                rr = []
                for sd in RAND_SEEDS:
                    rng = np.random.RandomState(sd)
                    rr.append(measure([judge(r, by_stack(random_pockets(r["cen"], len(pk), M_PRIMARY, rng), r))
                                       for r, pk in zip(rows, PK)])["s3"])
                rec["random"] = {"s3": rr, "mean_s3": float(np.mean(rr))}
        HIT[tag] = hits
        OUT["sweep"][tag] = rec
        g = rec["cv"]
        print("%-13s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %7.2f %7.1f %-11s   [%.0fs]"
              % (tag, g["s3"], rec["random"]["mean_s3"], rec["strict114"]["s3"], rec["clean37"]["s3"],
                 rec["testother166"]["s3"], g["prec3"], g["shown3"], g["n_pockets"],
                 ("size ok" if g["guard_size_ok"] else "size FAIL") +
                 (", prec ok" if g["guard_prec_ok"] else ", prec FAIL"), time.time() - t0), flush=True)

# ================================================================ paired tests and the decision
ANCHOR_TAG = "r%.1f-%.1f" % ANCHOR
for tag in CELLS:
    OUT["paired"][tag] = {
        "vs_adopted": {nm: mcnemar(ADOPT_HIT[nm], HIT[tag][nm]) for nm in POP},
        "vs_anchor": {nm: mcnemar(HIT[ANCHOR_TAG][nm], HIT[tag][nm]) for nm in POP}}

verdict, adoptable = {}, []
for tag in CELLS:
    a, m = OUT["sweep"][tag], OUT["paired"][tag]["vs_adopted"]["cv"]
    cond = dict(margin=bool(a["cv"]["s3"] - PUB["cv"] >= 0.02),
                paired=bool(m["p"] < 0.05 and m["gained"] > m["lost"]),
                guard=bool(a["cv"]["guard_size_ok"] and a["cv"]["guard_prec_ok"]),
                cryptic=bool(all(a[nm]["s3"] >= PUB[nm] for nm in ("strict114", "clean37", "testother166"))))
    cond["adoptable"] = all(cond.values())
    verdict[tag] = cond
    if cond["adoptable"]:
        adoptable.append(tag)

best = max(CELLS, key=lambda t: OUT["sweep"][t]["cv"]["s3"])
bestp = max(CELLS, key=lambda t: OUT["sweep"][t]["cv"]["prec3"])
OUT["decision"] = {"conditions": verdict, "adoptable": adoptable or None, "best_s3": best,
                   "best_prec3": bestp,
                   "rule": "prereg420.md section 4: margin >= +0.02 AND paired p < 0.05 AND both guard limbs "
                           "AND no cryptic instrument down -- all four required"}
OUT["gates"] = {"failures": fails, "all_passed": not fails}

print("\nGATES " + ("ALL PASSED" if not fails else "FAILED"), flush=True)
for f in fails:
    print("  " + f, flush=True)

pa = OUT["paired"][best]["vs_anchor"]["cv"]; pd_ = OUT["paired"][best]["vs_adopted"]["cv"]
print("\nbest success@3  %s  cv %.6f  (anchor %.6f, delta %+.6f)"
      % (best, OUT["sweep"][best]["cv"]["s3"], OUT["sweep"][ANCHOR_TAG]["cv"]["s3"],
         OUT["sweep"][best]["cv"]["s3"] - OUT["sweep"][ANCHOR_TAG]["cv"]["s3"]), flush=True)
print("   vs anchor   +%d/-%d  n=%d  p=%.4f" % (pa["gained"], pa["lost"], pa["n_discordant"], pa["p"]), flush=True)
print("   vs adopted  +%d/-%d  n=%d  p=%.4f" % (pd_["gained"], pd_["lost"], pd_["n_discordant"], pd_["p"]), flush=True)
print("best prec3      %s  prec3 %.6f  (threshold %.6f, %s)  with cv s3 %.6f"
      % (bestp, OUT["sweep"][bestp]["cv"]["prec3"], THR["cv"],
         "PASSES" if OUT["sweep"][bestp]["cv"]["guard_prec_ok"] else "still fails",
         OUT["sweep"][bestp]["cv"]["s3"]), flush=True)
n_both = sum(1 for t in CELLS if verdict[t]["guard"])
print("windows passing BOTH guard limbs: %d of %d" % (n_both, len(CELLS)), flush=True)
print("\nDECISION (prereg420.md section 4): %s"
      % (", ".join(adoptable) if adoptable else "nothing adoptable -- NULL"), flush=True)

Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote %s  [%.1f min]" % (sys.argv[3], (time.time() - t00) / 60), flush=True)
