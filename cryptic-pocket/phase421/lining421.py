#!/usr/bin/env python3
"""Phase 421: the lining-atom rule pre-registered in prereg421.md.

cavity416.to_pockets() collapses a cavity to its mean and takes the m nearest residue centroids, discarding
the cavity's shape and extent. fpocket instead takes the residues owning each alpha sphere's four contact
atoms -- the vertices of its Delaunay tetrahedron -- which needs no new parameter. cavity416.spheres()
computes those vertices and throws them away; this keeps them.

Nothing is trained. Ranking is G0 (summed residue probability) for every arm, so the only thing that varies
between arms is which residues a pocket contains.

usage: lining421.py <records.pkl> <cache.pkl> <out.json>
"""
import json, sys, time, pickle
from math import comb
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay, cKDTree

CP = Path(__file__).resolve().parents[1]
for d in ("phase327", "phase377", "phase416"):
    sys.path.insert(0, str(CP / d))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402
import cavity416                                                           # noqa: E402
from cavity416 import spheres, cluster, to_pockets, atoms                   # noqa: E402

CUT = 8.0
ADOPTED = ("grow", 30, 12.0, 3)
BURY, LINK, MINSPH = 55, 3.0, 4
R_MIN, R_MAX = 3.4, 6.2                      # Phase 420: the optimum, and R_MAX is inert above 5.6
T_CONTACT = (4.5, 5.0)
RAND_SEEDS = (4210, 4211, 4212)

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
exec(compile(_lift("phase411/sweep411.py", "def truncate(", "\n\n"),
             "sweep411.py::truncate", "exec"), _ns)                        # noqa: S102
by_stack, measure, mcnemar, truncate = _ns["by_stack"], _ns["measure"], _ns["mcnemar"], _ns["truncate"]


def by_mean(pk, r):
    """Post-hoc: rank by MEAN residue probability, so a larger residue set gets no advantage from its size."""
    v = r["p"]
    return sorted(pk, key=lambda q: -float(v[q["idx"]].mean()) if len(q["idx"]) else 0.0)


POSTHOC = [("L_mean", 9), ("L_pad9_mean", 9)]
RANKER = {"L_mean": by_mean, "L_pad9_mean": by_mean}
BASE_ARM = {"L_mean": "L", "L_pad9_mean": "L_pad9"}
print("lifted by_stack + measure (sweep416), mcnemar (paired417), truncate (sweep411)", flush=True)

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if _clean(r)], "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)


# ---------------------------------------------------------------- the generator
def sph_lining(r):
    """cavity416.spheres(), additionally returning each sphere's four contact-ATOM indices and its radius.

    Identical arithmetic to cavity416.spheres(); the only addition is S[keep], the Delaunay vertices that
    circumscribe each kept sphere. Atom indices rather than residue indices, so GATE L can check the defining
    identity -- all four vertices sit at exactly the circumradius from the centre -- which is what would catch
    a misalignment between the simplex rows and the kept-sphere rows.
    """
    A, own = atoms(r)
    if len(A) < 5:
        z = np.zeros((0, 3))
        return z, np.zeros(0, dtype=np.int64), np.zeros((0, 4), dtype=np.int64), np.zeros(0), A, own
    S = Delaunay(A).simplices
    p0 = A[S[:, 0]]
    M = 2.0 * (A[S[:, 1:]] - p0[:, None, :])
    b = (A[S[:, 1:]] ** 2).sum(2) - (p0 ** 2).sum(1)[:, None]
    ok = np.abs(np.linalg.det(M)) > 1e-8
    c = np.full((len(S), 3), np.nan)
    if ok.any():
        c[ok] = np.linalg.solve(M[ok], b[ok])
    rad = np.linalg.norm(c - p0, axis=1)
    keep = ok & (rad >= R_MIN) & (rad <= R_MAX)
    c = c[keep]
    nb = cKDTree(A).query_ball_point(c, cavity416.BURY_RADIUS, return_length=True) if len(c) else \
        np.zeros(0, dtype=np.int64)
    return c, np.asarray(nb, dtype=np.int64), S[keep], rad[keep], A, own


def groups_as_rows(c, nb):
    """cluster() returns coordinate groups; recover the sphere ROW indices of each, by exact match."""
    cw = c
    gs = cluster(cw, nb, BURY, LINK, MINSPH)
    out = []
    for g in gs:
        d = np.linalg.norm(cw[:, None, :] - g[None, :, :], axis=2)
        out.append(np.where((d < 1e-9).any(1))[0])
    return gs, out


def mk(idx, cen, nsph, ctr):
    idx = np.asarray(idx, dtype=np.int64)
    return dict(idx=idx, nsph=nsph, score=float(nsph), centre=cen[idx].mean(0), cavity_centre=ctr)


def build(r, grp, lin4, arm, m=9):
    """One arm's pockets for one chain. Only `idx` varies between arms.

    grp is the (groups, sphere-rows) pair computed ONCE per chain by groups_as_rows; recomputing it per arm
    would dominate the runtime and could not change any figure.
    """
    A, own = atoms(r)
    cen = r["cen"]
    gs, rows = grp
    out = []
    for g, rw in zip(gs, rows):
        ctr = g.mean(0)
        if arm in ("C9", "C10"):
            idx = np.argsort(np.linalg.norm(cen - ctr, axis=1), kind="stable")[:m]
        elif arm.startswith("L_t") and arm[3:].isdigit():      # L_t45, L_t50 -- NOT L_trunc9 (see RESULTS)
            t = float(arm[3:]) / 10.0
            hit = cKDTree(g).query_ball_point(A, t, return_length=True) > 0
            idx = np.unique(own[hit])
            if not len(idx):                                  # never empty: fall back to the nearest centroid
                idx = np.argsort(np.linalg.norm(cen - ctr, axis=1), kind="stable")[:1]
        else:
            idx = np.unique(own[lin4[rw].ravel()])
        if arm == "L_pad9" and len(idx) < m:
            d = np.linalg.norm(cen - ctr, axis=1)
            d[idx] = np.inf
            idx = np.concatenate([idx, np.argsort(d, kind="stable")[:m - len(idx)]])
        if arm == "L_pad9" and len(idx) > m:                  # trim by distance, not probability
            idx = idx[np.argsort(np.linalg.norm(cen[idx] - ctr, axis=1), kind="stable")[:m]]
        out.append(mk(idx, cen, len(g), ctr))
    if arm == "L_trunc9":
        out = [truncate(r, q, m) for q in out]
    out.sort(key=lambda q: -q["score"])
    return out


def rand_matched(cen, k, sizes, rng):
    """GATE F: k pockets seeded at random residues, sized from this arm's OWN size distribution."""
    if k <= 0 or not len(sizes):
        return []
    seeds = rng.choice(len(cen), size=min(k, len(cen)), replace=False)
    pick = rng.choice(np.asarray(sizes), size=len(seeds), replace=True)
    out = []
    for s, sz in zip(seeds, pick):
        idx = np.argsort(np.linalg.norm(cen - cen[s], axis=1), kind="stable")[:max(1, int(sz))]
        out.append(mk(idx, cen, 0, cen[s]))
    return out


# ================================================================ driver
t00 = time.time()
RECS = pickle.load(open(sys.argv[1], "rb"))
RECS = RECS if isinstance(RECS, list) else list(RECS.values())
CACHE = Path(sys.argv[2])

if CACHE.exists():
    SPH = pickle.load(open(CACHE, "rb"))
    print("sphere+lining cache loaded: %d chains" % len(SPH), flush=True)
else:
    SPH, t0 = {}, time.time()
    for i, r in enumerate(RECS):
        c, nb, lin4, rad, _A, _own = sph_lining(r)
        SPH[r["key"]] = (c, nb, lin4, rad)
        if (i + 1) % 250 == 0:
            print("  spheres %d/%d  %.0fs" % (i + 1, len(RECS), time.time() - t0), flush=True)
    pickle.dump(SPH, open(CACHE, "wb"), protocol=4)
    print("spheres + contact atoms for %d chains in %.0fs" % (len(SPH), time.time() - t0), flush=True)

GRP, t0 = {}, time.time()
for i, r in enumerate(RECS):
    c, nb, _l, _rd = SPH[r["key"]]
    GRP[r["key"]] = groups_as_rows(c, nb)
    if (i + 1) % 250 == 0:
        print("  grouped %d/%d  %.0fs" % (i + 1, len(RECS), time.time() - t0), flush=True)
print("cavity groupings for %d chains in %.0fs, mean %.1f cavities"
      % (len(GRP), time.time() - t0, np.mean([len(v[0]) for v in GRP.values()])), flush=True)

OUT = {"config": dict(bury=BURY, link=LINK, minsph=MINSPH, window=[R_MIN, R_MAX], adopted=list(ADOPTED),
                      cut=CUT, t_contact=list(T_CONTACT), rand_seeds=list(RAND_SEEDS)),
       "n": {k: len(v) for k, v in POP.items()}, "gates": {}, "arms": {}, "paired": {}}
fails = []

# ---- GATE L: the contact-atom bookkeeping, checked against its defining geometric identity
lf = cf = nL = 0
for r in RECS[:60]:
    c0, rad0, nb0, A0 = spheres(r)
    c, nb, lin4, rad = SPH[r["key"]]
    if not (np.array_equal(c, c0) and np.array_equal(nb, nb0) and np.array_equal(rad, rad0)):
        cf += 1
        continue
    A, own = atoms(r)
    if len(c):
        # every sphere is circumscribed by its four Delaunay vertices: all four sit at exactly the
        # circumradius from the centre. A misalignment between the simplex rows and the kept-sphere rows
        # would break this at once; nothing downstream would reveal it.
        d = np.linalg.norm(A[lin4] - c[:, None, :], axis=2)
        nL += d.size
        if np.abs(d - rad[:, None]).max() > 1e-6:
            lf += 1
if cf:
    fails.append("GATE L: cached centres/radii/buriedness differ from cavity416.spheres() on %d chains" % cf)
if lf:
    fails.append("GATE L: contact atoms are not at the circumradius on %d chains" % lf)
print("GATE L %s -- cached spheres equal cavity416.spheres() and all %d contact atoms sit at the "
      "circumradius, 60 chains" % ("PASSED" if not (cf or lf) else "FAILED", nL), flush=True)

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

# ================================================================ the arms
ARMS = [("C9", 9), ("C10", 10), ("L", 9), ("L_trunc9", 9), ("L_pad9", 9)] + \
       [("L_t%d" % int(t * 10), 9) for t in T_CONTACT] + POSTHOC
OUT["declared"] = {
    "pre_registered_arms": ["C9", "C10", "L", "L_trunc9", "L_pad9"] + ["L_t%d" % int(t * 10) for t in T_CONTACT],
    "post_hoc_arms": [a for a, _ in POSTHOC],
    "why_post_hoc": "Added after v1 showed L's top-3 size is 15.96 against a per-cavity mean of 7.4: ranking "
                    "by SUMMED residue probability prefers larger residue sets, so with variable-size pockets "
                    "the ranker is itself size-biased. L_mean ranks the same cavities by MEAN probability, "
                    "which removes that bias. Phases 419 and 420 settled the ranker question for FIXED-size "
                    "pockets only; this is a different question and it was not foreseen in prereg421.md."}
HIT = {}
print("\n%-10s %8s %8s %8s %8s %8s %8s %7s %7s %-11s"
      % ("arm", "cv_s3", "rand", "strict", "clean37", "other", "prec3", "size3", "shown3", "guard"),
      flush=True)
for arm, m in ARMS:
    t0, rec, hits = time.time(), {}, {}
    for nm, rows in POP.items():
        gen = BASE_ARM.get(arm, arm)
        rank = RANKER.get(arm, by_stack)
        PK = [build(r, GRP[r["key"]], SPH[r["key"]][2], gen, m) for r in rows]
        JS = [judge(r, rank(pk, r)) for r, pk in zip(rows, PK)]
        rec[nm] = {k: measure(JS)[k] for k in ("s1", "s3", "prec1", "prec3", "size1", "size3", "shown3",
                                               "reach", "n_pockets")}
        hits[nm] = [any(j["dcc"] <= CUT for j in J[:3]) for J in JS]
        rec[nm]["guard_size_ok"] = bool(rec[nm]["size3"] <= 25.0)
        rec[nm]["guard_prec_ok"] = bool(rec[nm]["prec3"] >= THR[nm])
        if nm == "cv":
            sizes = [len(q["idx"]) for pk in PK for q in pk]
            rec["size_dist"] = {"mean": float(np.mean(sizes)), "p50": float(np.percentile(sizes, 50)),
                                "p90": float(np.percentile(sizes, 90)), "max": int(np.max(sizes))}
            if arm in ("C9", "C10") and any(s != m for s in sizes):
                fails.append("GATE C: %s has a pocket without exactly %d residues" % (arm, m))
            if gen == "L_pad9" and any(s != m for s in sizes):
                fails.append("GATE C: L_pad9 has a pocket without exactly %d residues" % m)
            if gen == "L_trunc9" and any(s > m for s in sizes):
                fails.append("GATE C: L_trunc9 has a pocket over %d residues" % m)
            rr = []
            for sd in RAND_SEEDS:
                rng = np.random.RandomState(sd)
                rr.append(measure([judge(r, rank(rand_matched(r["cen"], len(pk), [len(q["idx"]) for q in pk],
                                                              rng), r))
                                   for r, pk in zip(rows, PK)])["s3"])
            rec["random"] = {"s3": rr, "mean_s3": float(np.mean(rr))}
    HIT[arm] = hits
    OUT["arms"][arm] = rec
    g = rec["cv"]
    print("%-10s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %7.2f %7.2f %-11s   [%.0fs]"
          % (arm, g["s3"], rec["random"]["mean_s3"], rec["strict114"]["s3"], rec["clean37"]["s3"],
             rec["testother166"]["s3"], g["prec3"], g["size3"], g["shown3"],
             ("size ok" if g["guard_size_ok"] else "size FAIL") +
             (", prec ok" if g["guard_prec_ok"] else ", prec FAIL"), time.time() - t0), flush=True)

# ---- GATE A: C10 against Phase 416's stored figures, C9 against Phase 419's G0
P416 = json.loads((CP / "phase416" / "out" / "phase416_cavity.json").read_text())["sweep"]
failA, nA = [], 0
for nm in POP:
    k = "%s|b55_l3_m10_s4|geom|stack" % nm
    assert k in P416, "stored key missing: " + k
    for f in ("s3", "s1", "prec3", "size3", "shown3", "reach"):
        nA += 1
        if abs(OUT["arms"]["C10"][nm][f] - P416[k][f]) > 1e-12:
            failA.append("%s %s %.13f vs stored %.13f" % (nm, f, OUT["arms"]["C10"][nm][f], P416[k][f]))
assert nA == 24, "GATE A compared %d cells, expected 24" % nA
if abs(OUT["arms"]["C9"]["cv"]["s3"] - 0.7013157894736842) > 1e-12:
    failA.append("C9 cv s3 %.13f vs Phase 419 G0 0.7013157894736842" % OUT["arms"]["C9"]["cv"]["s3"])
if failA:
    fails.append("GATE A: " + "; ".join(failA[:4]))
print("\nGATE A %s -- C10 against Phase 416's stored geom|stack (%d cells) and C9 against Phase 419's G0"
      % ("PASSED" if not failA else "FAILED", nA), flush=True)

# ---- GATE B: no probability enters any arm but L_trunc9
bf = []
for arm, m in ARMS:
    if BASE_ARM.get(arm, arm) == "L_trunc9":
        continue
    n = 0
    for r in RECS[:80]:
        r2 = dict(r); r2["p"] = r["p"][::-1].copy()
        a = build(r, GRP[r["key"]], SPH[r["key"]][2], BASE_ARM.get(arm, arm), m)
        b = build(r2, GRP[r2["key"]], SPH[r2["key"]][2], BASE_ARM.get(arm, arm), m)
        if len(a) != len(b) or any(not np.array_equal(np.sort(x["idx"]), np.sort(y["idx"]))
                                   for x, y in zip(a, b)):
            n += 1
    if n:
        bf.append("%s on %d chains" % (arm, n))
if bf:
    fails.append("GATE B: membership changed under reversed probabilities: " + "; ".join(bf))
print("GATE B %s -- every arm but L_trunc9 bit-identical under reversed probabilities, 80 chains"
      % ("PASSED" if not bf else "FAILED"), flush=True)

# ================================================================ paired tests and the decision
for arm, _m in ARMS:
    OUT["paired"][arm] = {"vs_adopted": {nm: mcnemar(ADOPT_HIT[nm], HIT[arm][nm]) for nm in POP},
                          "vs_C9": {nm: mcnemar(HIT["C9"][nm], HIT[arm][nm]) for nm in POP}}

verdict, adoptable = {}, []
for arm, _m in ARMS:
    a, mc = OUT["arms"][arm], OUT["paired"][arm]["vs_adopted"]["cv"]
    cond = dict(margin=bool(a["cv"]["s3"] - PUB["cv"] >= 0.02),
                paired=bool(mc["p"] < 0.05 and mc["gained"] > mc["lost"]),
                guard=bool(a["cv"]["guard_size_ok"] and a["cv"]["guard_prec_ok"]),
                cryptic=bool(all(a[nm]["s3"] >= PUB[nm] for nm in ("strict114", "clean37", "testother166"))))
    cond["adoptable"] = all(cond.values())
    verdict[arm] = cond
    if cond["adoptable"]:
        adoptable.append(arm)
OUT["decision"] = {"conditions": verdict, "adoptable": adoptable or None,
                   "rule": "prereg421.md section 4: margin >= +0.02 AND paired p < 0.05 AND both guard limbs "
                           "AND no cryptic instrument down -- all four required"}
OUT["gates"] = {"failures": fails, "all_passed": not fails}

print("\nGATES " + ("ALL PASSED" if not fails else "FAILED"), flush=True)
for f in fails:
    print("  " + f, flush=True)

print("\n%-10s %-28s %-28s %s" % ("arm", "vs adopted (cv)", "vs C9 (cv)", "guard limbs"), flush=True)
for arm, _m in ARMS:
    a, d, c = OUT["arms"][arm]["cv"], OUT["paired"][arm]["vs_adopted"]["cv"], OUT["paired"][arm]["vs_C9"]["cv"]
    print("%-10s +%3d/-%3d n=%3d p=%.4f   +%3d/-%3d n=%3d p=%.4f   size %s / prec %s"
          % (arm, d["gained"], d["lost"], d["n_discordant"], d["p"],
             c["gained"], c["lost"], c["n_discordant"], c["p"],
             "ok" if a["guard_size_ok"] else "FAIL", "ok" if a["guard_prec_ok"] else "FAIL"), flush=True)
n_both = sum(1 for a, _m in ARMS if verdict[a]["guard"])
print("\narms passing BOTH guard limbs: %d of %d  (%s)"
      % (n_both, len(ARMS), ", ".join(a for a, _m in ARMS if verdict[a]["guard"]) or "none"), flush=True)
print("DECISION (prereg421.md section 4): %s"
      % (", ".join(adoptable) if adoptable else "nothing adoptable -- NULL"), flush=True)

Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote %s  [%.1f min]" % (sys.argv[3], (time.time() - t00) / 60), flush=True)
