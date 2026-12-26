#!/usr/bin/env python3
"""Phase 416: the geometric cavity sweep pre-registered in prereg416.md.

Nothing is trained and no model runs. Cavities come from atomic coordinates alone (cavity416.py);
the stack's probabilities are used only to RANK them. The primary endpoint is success@3 under the
Phase 327 guard -- not reach, which Phase 415 showed rises with candidate count whatever built them.

usage: sweep416.py <p327_records.pkl> <out.json>
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, summarise, G                        # noqa: E402
from homflags import load_flags, make_lookup                               # noqa: E402
import cavity416 as CAV                                                    # noqa: E402

CUT, BAR, BUDGET = 8.0, 0.02, 26.7
DEPTHS = (1, 3, 6, 12)
BURY, LINK, MS, MINSPH = (55, 65), (3.0, 4.0), (10, 12, 15), (4, 8)
RAND_SEEDS = (4160, 4161, 4162, 4163, 4164)
ADOPTED = ("grow", 30, 12.0, 3)
DEDUP_THR = 0.5

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
POP = {"cv": G["cv"], "strict114": G["strict"], "testother166": G["test other"]}
POP["clean37"] = [r for r in G["strict"] if not LK[r["source"]](r["key"])]
assert [len(POP[k]) for k in ("cv", "strict114", "clean37", "testother166")] == [760, 114, 37, 166]
print("populations:", {k: len(v) for k, v in POP.items()}, flush=True)

P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
THR = {}
P408KEY = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37",
           "testother166": "testother166"}
for nm in POP:
    key = P408KEY[nm]
    vals = {round(float(e["guard_prec_threshold"]), 12) for e in P408["d1"][key]}
    assert len(vals) == 1, "Phase 408 stores %d thresholds for %s" % (len(vals), key)
    THR[nm] = float(P408["d1"][key][0]["guard_prec_threshold"])
print("guard thresholds (0.8 * p20, from Phase 408):",
      json.dumps({k: round(v, 6) for k, v in sorted(THR.items())}), flush=True)

ALL = {r["key"]: r for nm in POP for r in POP[nm]}
print("distinct chains to process:", len(ALL), flush=True)

# ---------------------------------------------------------------- the sphere cache, built once
t0 = time.time()
CACHE, failB, nB = {}, [], 0
# The Delaunay pass costs ~100 s; it depends on nothing that this sweep varies, so it is cached to
# the session scratchpad. GATE B runs only when the cache is built, and its verdict is stored with it.
import pickle                                                              # noqa: E402
CF = Path("/private/tmp/claude-502/s/015024508289/scratchpad/phase416_spheres.pkl")
if CF.exists():
    _blob = pickle.loads(CF.read_bytes())
    CACHE, failB, nB = _blob["cache"], list(_blob["failB"]), int(_blob["nB"])
    assert set(CACHE) == set(ALL), "the cached sphere set does not match this population"
    print("sphere cache loaded from %s (%d chains, GATE B sampled %d)" % (CF, len(CACHE), nB),
          flush=True)
for i, (k, r) in enumerate([] if CACHE else sorted(ALL.items())):
    c, rad, nb, A = CAV.spheres(r)
    # GATE B: a kept alpha sphere contains no heavy atom (Delaunay's empty-sphere property)
    if nB < 200 and len(c):
        nB += 1
        tree = cKDTree(A)
        for j in np.random.default_rng(416 + i).choice(len(c), size=min(12, len(c)),
                                                       replace=False):
            if len(tree.query_ball_point(c[j], rad[j] - 1e-6)) > 0:
                failB.append("%s sphere %d encloses an atom" % (k, j))
    CACHE[k] = (c, nb)
    if (i + 1) % 200 == 0:
        print("  spheres %4d/%d  (%.0f s)" % (i + 1, len(ALL), time.time() - t0), flush=True)
print("GATE B %s -- %d chains sampled, no atom inside a kept alpha sphere"
      % ("PASSED" if not failB else "FAILED", nB), flush=True)
if not CF.exists():
    CF.write_bytes(pickle.dumps(dict(cache=CACHE, failB=failB, nB=nB), protocol=4))
    print("sphere cache built in %.0f s and stored at %s" % (time.time() - t0, CF), flush=True)
print("mean alpha spheres per chain: %.0f"
      % np.mean([len(v[0]) for v in CACHE.values()]), flush=True)

# GATE D: the generator is model-free -- reversing every probability changes nothing
failD = []
for k in list(sorted(ALL))[:40]:
    r = ALL[k]
    rr = dict(r)
    rr["p"] = r["p"][::-1].copy()
    a = CAV.cavities(r, 55, 3.0, 12, 4, cache=CACHE[k])
    b = CAV.cavities(rr, 55, 3.0, 12, 4, cache=CACHE[k])
    if len(a) != len(b) or any(not np.array_equal(x["idx"], y["idx"]) for x, y in zip(a, b)):
        failD.append(k)
print("GATE D %s -- cavities bit-identical under reversed probabilities, 40 chains"
      % ("PASSED" if not failD else "FAILED"), flush=True)

# ---------------------------------------------------------------- helpers
def dedup(pk, thr=DEDUP_THR):
    """Phase 415's greedy containment dedup, applied to an already-ranked list."""
    kept, sets = [], []
    for q in pk:
        s = set(q["idx"].tolist())
        if any(len(s & t) / min(len(s), len(t)) > thr for t in sets):
            continue
        kept.append(q)
        sets.append(s)
    return kept


def by_stack(pk, r):
    v = r["p"]
    return sorted(pk, key=lambda q: -v[q["idx"]].sum())


def by_oracle(pk, r):
    sc = r["cen"][r["y"]].mean(0)
    return sorted(pk, key=lambda q: float(np.linalg.norm(q["centre"] - sc)))


def measure(JS):
    n = len(JS)
    rec = dict(n=n, reach=sum(1 for J in JS if any(j["dcc"] <= CUT for j in J)) / n,
               n_pockets=float(np.mean([len(J) for J in JS])))
    for d in DEPTHS:
        nn = sum(sum(j["n"] for j in J[:d]) for J in JS)
        ns = sum(sum(j["n_site"] for j in J[:d]) for J in JS)
        rec["s%d" % d] = float(np.mean([any(j["dcc"] <= CUT for j in J[:d]) for J in JS]))
        rec["prec%d" % d] = ns / max(nn, 1)
        rec["size%d" % d] = float(np.mean([np.mean([j["n"] for j in J[:d]]) if J else 0.0
                                           for J in JS]))
        rec["shown%d" % d] = nn / n
    rec["_reach"] = {r_: None for r_ in ()}
    return rec


# ---------------------------------------------------------------- the reference
REF, STACKPK = {}, {}
for nm, rows in POP.items():
    STACKPK[nm] = [pockets(r["p"], r["cen"], *ADOPTED) for r in rows]
    REF[nm] = measure([judge(r, pk) for r, pk in zip(rows, STACKPK[nm])])
P409 = json.loads((CP / "phase409" / "out" / "phase409_rules.json").read_text())["sweep"]
PUB = {"cv": 0.6947368421052632, "strict114": 0.6929824561404,
       "clean37": 0.6216216216216216, "testother166": 0.7771084337349398}
M409 = {"cv": "cv", "strict114": "strict114", "clean37": "strict_clean",
        "testother166": "testother166"}
failA = []
for nm in POP:
    if abs(REF[nm]["s3"] - PUB[nm]) > 1e-12:
        failA.append("%s s3 %.13f vs published %.13f" % (nm, REF[nm]["s3"], PUB[nm]))
    want = P409[M409[nm]]["grow_K30_d12_m3|sum"]["pool"]["reach_dcc"]
    if abs(REF[nm]["reach"] - want) > 1e-12:
        failA.append("%s reach %.13f vs Phase409 %.13f" % (nm, REF[nm]["reach"], want))
print("GATE A %s -- the shipped configuration against the four published figures and Phase 409"
      % ("PASSED" if not failA else "FAILED"), flush=True)
for nm in POP:
    print("   %-13s stack s3 %.4f  s1 %.4f  prec3 %.4f  size3 %.1f  shown3 %.1f  reach %.4f"
          % (nm, REF[nm]["s3"], REF[nm]["s1"], REF[nm]["prec3"], REF[nm]["size3"],
             REF[nm]["shown3"], REF[nm]["reach"]), flush=True)

# ---------------------------------------------------------------- the sweep
RES, failC, failE, failF = {}, [], [], []
t0 = time.time()
for bury in BURY:
    for link in LINK:
        for minsph in MINSPH:
            GRP = {nm: [CAV.cluster(*CACHE[r["key"]], bury, link, minsph) for r in POP[nm]]
                   for nm in POP}
            for m in MS:
                tag = "b%d_l%.0f_m%d_s%d" % (bury, link, m, minsph)
                for nm, rows in POP.items():
                    gp = [CAV.to_pockets(r["cen"], g, m) for r, g in zip(rows, GRP[nm])]
                    # GATE C: pocket size is m by construction
                    for r, pk in zip(rows, gp):
                        for q in pk:
                            if len(q["idx"]) != min(m, len(r["cen"])):
                                failC.append("%s %s pocket has %d residues" % (tag, r["key"],
                                                                               len(q["idx"])))
                    RES[(nm, tag, "geom", "stack")] = measure(
                        [judge(r, by_stack(pk, r)) for r, pk in zip(rows, gp)])
                    RES[(nm, tag, "geom", "nsph")] = measure(
                        [judge(r, pk) for r, pk in zip(rows, gp)])
                    RES[(nm, tag, "geom", "oracle")] = measure(
                        [judge(r, by_oracle(pk, r)) for r, pk in zip(rows, gp)])
                    RES[(nm, tag, "stack+geom", "stack")] = measure(
                        [judge(r, dedup(by_stack(list(a) + list(b), r)))
                         for r, a, b in zip(rows, STACKPK[nm], gp)])
                    # the matched random control, five draws
                    kk = [len(pk) for pk in gp]
                    draws = []
                    for sd in RAND_SEEDS:
                        rng = np.random.default_rng(sd)
                        rp = [CAV.random_pockets(r["cen"], k, m, rng)
                              for r, k in zip(rows, kk)]
                        draws.append(measure([judge(r, by_stack(pk, r))
                                              for r, pk in zip(rows, rp)]))
                        if abs(np.mean([len(x) for x in rp]) - np.mean(kk)) > 0.01 * max(
                                np.mean(kk), 1e-9):
                            failE.append("%s %s draw %d count mismatch" % (tag, nm, sd))
                    RES[(nm, tag, "geom_rand", "stack")] = dict(
                        n=draws[0]["n"],
                        **{f: float(np.mean([d[f] for d in draws]))
                           for f in ("reach", "n_pockets") + tuple("s%d" % d for d in DEPTHS)
                           + tuple("prec%d" % d for d in DEPTHS)
                           + tuple("size%d" % d for d in DEPTHS)
                           + tuple("shown%d" % d for d in DEPTHS)},
                        s3_draws=[d["s3"] for d in draws],
                        reach_draws=[d["reach"] for d in draws])
                    o = RES[(nm, tag, "geom", "oracle")]
                    if abs(o["s1"] - o["reach"]) > 1e-12:
                        failF.append("%s %s oracle@1 %.9f vs reach %.9f" % (tag, nm, o["s1"],
                                                                           o["reach"]))
            print("  swept %s (%.0f s)" % ("b%d_l%.0f_s%d" % (bury, link, minsph),
                                           time.time() - t0), flush=True)
            del GRP

for tag_, f_, what in (("C", failC, "every geometric pocket has exactly m residues"),
                       ("E", failE, "the random control matches the geometric pocket count"),
                       ("F", failF, "oracle@1 equals pool reach for every cavity set")):
    print("GATE %s %s -- %s" % (tag_, "PASSED" if not f_ else "FAILED", what), flush=True)

FAILS = failA + failB + failC + failD + failE + failF
OUT = {"config": dict(bury=list(BURY), link=list(LINK), m=list(MS), minsph=list(MINSPH),
                      alpha_window=[CAV.R_MIN, CAV.R_MAX], bury_radius=CAV.BURY_RADIUS,
                      rand_seeds=list(RAND_SEEDS), dedup=DEDUP_THR, bar=BAR, budget=BUDGET,
                      guard_thresholds=THR, adopted=list(ADOPTED), depths=list(DEPTHS),
                      primary_endpoint="success@3 under the guard, not reach"),
       "gates": dict(A=not failA, B=not failB, C=not failC, D=not failD, E=not failE, F=not failF,
                     failures=FAILS[:40], passed=not FAILS),
       "reference": {nm: {k: v for k, v in REF[nm].items() if not k.startswith("_")}
                     for nm in POP}}
if FAILS:
    print("\nGATES FAILED, no figure is reported:", flush=True)
    for f in FAILS[:20]:
        print("  " + f, flush=True)
    Path(sys.argv[2]).write_text(json.dumps(OUT, indent=1, default=float))
    sys.exit(1)
print("GATES ALL PASSED\n", flush=True)

OUT["sweep"] = {}
for (nm, tag, gen, rk), v in RES.items():
    rec = {k: val for k, val in v.items() if not k.startswith("_")}
    rec["guard_size_ok"] = bool(v["size3"] <= 25.0)
    rec["guard_prec_ok"] = bool(v["prec3"] >= THR[nm])
    rec["guard"] = bool(rec["guard_size_ok"] and rec["guard_prec_ok"])
    rec["budget_ok"] = bool(v["shown3"] <= BUDGET)
    rec["gain_vs_stack"] = v["s3"] - REF[nm]["s3"]
    OUT["sweep"]["%s|%s|%s|%s" % (nm, tag, gen, rk)] = rec

TAGS = sorted({t for (_, t, _, _) in RES})
print("=" * 122, flush=True)
print("CV 760  success@3   stack reference %.4f   (bar +%.2f, guard, budget <= %.1f)"
      % (REF["cv"]["s3"], BAR, BUDGET), flush=True)
print("  %-16s %-9s %-9s %-9s %-9s %-7s %-7s %s"
      % ("cell", "geom", "rand", "geom-rand", "union", "prec3", "shown3", "guard"), flush=True)
for tag in TAGS:
    g = RES[("cv", tag, "geom", "stack")]
    rd = RES[("cv", tag, "geom_rand", "stack")]
    u = RES[("cv", tag, "stack+geom", "stack")]
    print("  %-16s %-9.4f %-9.4f %+-9.4f %-9.4f %-7.4f %-7.1f size %s prec %s"
          % (tag, g["s3"], rd["s3"], g["s3"] - rd["s3"], u["s3"], g["prec3"], g["shown3"],
             "ok" if g["size3"] <= 25.0 else "FAIL",
             "ok" if g["prec3"] >= THR["cv"] else "FAIL"), flush=True)

# ---------------------------------------------------------------- verdicts
best_geom = max(TAGS, key=lambda t: RES[("cv", t, "geom", "stack")]["s3"])
bg = RES[("cv", best_geom, "geom", "stack")]
V = {"V_best_geom_cell": best_geom}
V["X1_geometry_alone_is_worse"] = dict(
    stack=REF["cv"]["s3"], best_geom=bg["s3"], loss=REF["cv"]["s3"] - bg["s3"],
    predicted="loses 0.03 to 0.12",
    verdict_held=bool(0.03 <= REF["cv"]["s3"] - bg["s3"] <= 0.12))

ucells = [dict(cell=t, s3=RES[("cv", t, "stack+geom", "stack")]["s3"],
               gain=RES[("cv", t, "stack+geom", "stack")]["s3"] - REF["cv"]["s3"],
               guard=OUT["sweep"]["cv|%s|stack+geom|stack" % t]["guard"],
               budget_ok=OUT["sweep"]["cv|%s|stack+geom|stack" % t]["budget_ok"],
               shown3=RES[("cv", t, "stack+geom", "stack")]["shown3"]) for t in TAGS]
ucells.sort(key=lambda c: -c["gain"])
V["X2_union_does_not_clear_the_bar"] = dict(
    top5=ucells[:5], n_adoptable=sum(1 for c in ucells if c["gain"] >= BAR and c["guard"]
                                     and c["budget_ok"]),
    verdict_held=not any(c["gain"] >= BAR and c["guard"] and c["budget_ok"] for c in ucells))

X3 = {}
for t in TAGS:
    g = RES[("cv", t, "geom", "stack")]
    rd = RES[("cv", t, "geom_rand", "stack")]
    X3[t] = dict(geom=g["s3"], rand_mean=rd["s3"], rand_draws=rd["s3_draws"],
                 margin=g["s3"] - rd["s3"],
                 outside_spread=bool(g["s3"] > max(rd["s3_draws"])),
                 geom_reach=g["reach"], rand_reach=rd["reach"])
V["X3_geometry_beats_matched_noise"] = dict(
    per_cell=X3, best_cell=best_geom, best_margin=X3[best_geom]["margin"], threshold=0.05,
    n_cells_over_005=sum(1 for v in X3.values() if v["margin"] >= 0.05),
    n_cells_outside_spread=sum(1 for v in X3.values() if v["outside_spread"]),
    verdict_held=bool(X3[best_geom]["margin"] >= 0.05 and X3[best_geom]["outside_spread"]))

V["X4_size_passes_precision_fails"] = dict(
    all_size_ok=all(RES[("cv", t, "geom", "stack")]["size3"] <= 25.0 for t in TAGS),
    best_prec3=bg["prec3"], threshold=THR["cv"],
    n_prec_fail=sum(1 for t in TAGS if RES[("cv", t, "geom", "stack")]["prec3"] < THR["cv"]),
    verdict_held=bool(all(RES[("cv", t, "geom", "stack")]["size3"] <= 25.0 for t in TAGS)
                      and bg["prec3"] < THR["cv"]))
OUT["verdicts"] = V

print("=" * 122, flush=True)
for k, v in V.items():
    if not isinstance(v, dict) or "verdict_held" not in v:
        continue
    print("%-40s %s" % (k, "HELD" if v["verdict_held"] else "REFUTED"), flush=True)
    print("    " + json.dumps({a: b for a, b in v.items()
                               if a not in ("verdict_held", "per_cell", "top5")},
                              default=lambda o: round(float(o), 4))[:560], flush=True)
print("\nbest geometric cell: %s  s3 %.4f (stack %.4f)  matched-random %.4f  margin %+.4f"
      % (best_geom, bg["s3"], REF["cv"]["s3"], X3[best_geom]["rand_mean"],
         X3[best_geom]["margin"]), flush=True)
print("best union cells:", flush=True)
for c in ucells[:5]:
    print("    %-16s s3 %.4f  gain %+.4f  guard %s  shown %.1f%s"
          % (c["cell"], c["s3"], c["gain"], c["guard"], c["shown3"],
             "" if c["budget_ok"] else "  OVER"), flush=True)

Path(sys.argv[2]).write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote", sys.argv[2], flush=True)
