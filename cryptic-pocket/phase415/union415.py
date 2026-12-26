#!/usr/bin/env python3
"""Phase 415: the union guard test pre-registered in prereg415.md.

Nothing is trained and no model runs. Phase 414 found that pooling the pockets built from the stack's
top-30 residues with those built from arm T's top-30 raises CV reach 0.7149 -> 0.7735 and the clean
37 from 23 to 26 of 37, computing reach only. Four phases have died on the Phase 327 guard's
precision limb; this asks whether the union is the fifth.

Pipeline per cell: build both generators' pockets -> concatenate -> rank by the STACK's summed
probability (the shipped rule) -> deduplicate greedily by residue containment -> truncate each pocket
to its m most probable residues (Phase 411's `after` arm, lifted by text) -> judge.

usage: union415.py <p327_records.pkl> <preds.pt> <out.json>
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

CUT, D, MIN_SIZE, METHOD = 8.0, 12.0, 3, "grow"
KS = (30, 40)
DEPTHS = (1, 3, 6, 12)
DEDUP = ("raw", "0.8", "0.5")
TRUNC = (None, 15, 12, 10)
BAR, BUDGET, RAND_SEED = 0.02, 26.7, 415

# Phase 411's truncate(), lifted by text so it cannot drift from the published definition.
SRC411 = (CP / "phase411" / "sweep411.py").read_text()
H = "def truncate(r, q, m):"
assert SRC411.count(H) == 1, "phase411 truncate() is not unique"
BLK = SRC411[SRC411.index(H):SRC411.index("# ------------------------------------------------------------------ build the full pockets once")]
NS = {"np": np}
exec(compile(BLK, "sweep411.py::truncate", "exec"), NS)
truncate = NS["truncate"]
print("lifted truncate() from phase411/sweep411.py", flush=True)

PRED = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
ARMS = sorted(PRED["result"])
EXTK = {k: "%s_%s" % tuple(v) for k, v in PRED["ext_key"].items()}
HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}


def resolve(a):
    res = PRED["result"][a]
    assert res.get("folds_done") == 4, "arm %s is partial" % a
    cv = {"%s_%s" % k: np.asarray(v, dtype=np.float64) for k, v in res["oof"].items()}
    ext = {}
    for k, v in res["ext"].items():
        rk = EXTK.get(k, "%s_%s" % k)
        if rk not in ext:
            ext[rk] = np.asarray(v, dtype=np.float64)       # csb013/csb025 share chain 2XB1_A
    return cv, ext


P = {a: resolve(a) for a in ARMS}


def attach(base, which):
    out = []
    for i, r in enumerate(base):
        sig = {"stack": np.asarray(r["p"], dtype=np.float64)}
        ok = True
        for a in ARMS:
            m = P[a][0] if which == "cv" else P[a][1]
            if r["key"] not in m:
                ok = False
                break
            v = m[r["key"]]
            assert len(v) == len(r["p"]), "length mismatch at " + r["key"]
            assert v.min() >= 0.0 and v.max() <= 1.0, "probability out of range at " + r["key"]
            sig[a] = v
        if not ok:
            continue
        # the null control: a signal-free residue ranking, deterministic per chain
        sig["rand"] = np.random.default_rng(RAND_SEED + i).random(len(r["p"]))
        q = dict(r)
        q["sig"] = sig
        out.append(q)
    return out


POP = {"cv": attach(G["cv"], "cv"), "strict": attach(G["strict"], "ext")}
POP["clean"] = [r for r in POP["strict"] if not LK[r["source"]](r["key"])]
assert len(POP["cv"]) == 733 and len(POP["strict"]) == 114 and len(POP["clean"]) == 37, \
    "GATE F FAILED -- %d / %d / %d" % (len(POP["cv"]), len(POP["strict"]), len(POP["clean"]))
print("GATE F PASSED -- joined 733 CV, 114 strict, 37 clean", flush=True)

GENS = ("stack", "stack+T_s0", "stack+T_s1", "stack+F_s0", "stack+F_s1", "stack+rand")

P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
THR = {}
for nm, key in (("cv", "cv760"), ("strict", "strict114"), ("clean", "clean37")):
    vals = {round(float(e["guard_prec_threshold"]), 12) for e in P408["d1"][key]}
    assert len(vals) == 1, "Phase 408 stores %d thresholds for %s" % (len(vals), key)
    THR[nm] = float(P408["d1"][key][0]["guard_prec_threshold"])
print("guard thresholds (0.8 * p20, from Phase 408):",
      json.dumps({k: round(v, 6) for k, v in THR.items()}), flush=True)


def dedup(pk, mode):
    """Greedy, on an already-ranked list: drop a pocket too contained in one already kept."""
    if mode == "raw":
        return pk
    thr = float(mode)
    kept, sets = [], []
    for q in pk:
        s = set(q["idx"].tolist())
        if any(len(s & t) / min(len(s), len(t)) > thr for t in sets):
            continue
        kept.append(q)
        sets.append(s)
    return kept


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
    return rec


# ------------------------------------------------------------------ build and score
RES, ORDERS, failD = {}, {}, []
for nm, rows in (("cv", POP["cv"]), ("strict", POP["strict"]), ("clean", POP["clean"])):
    for K in KS:
        BASE = {s: [pockets(r["sig"][s], r["cen"], METHOD, K, D, MIN_SIZE) for r in rows]
                for s in ("stack",) + tuple(ARMS) + ("rand",)}
        for gen in GENS:
            parts = gen.split("+")
            sets = [list(a) + list(b) for a, b in zip(BASE[parts[0]], BASE[parts[1]])] \
                if len(parts) == 2 else [list(a) for a in BASE[parts[0]]]
            for dd in DEDUP:
                ranked = []
                for r, pk in zip(rows, sets):
                    v = r["sig"]["stack"]
                    ranked.append(dedup(sorted(pk, key=lambda q: -v[q["idx"]].sum()), dd))
                key0 = tuple(tuple(q["idx"].tolist()) for q in ranked[0])
                for m in TRUNC:
                    cut = [[truncate(r, q, m) for q in pk] for r, pk in zip(rows, ranked)]
                    # GATE D: truncation preserves order and is a per-pocket subset
                    for r, a, b in zip(rows, ranked, cut):
                        for qa, qb in zip(a, b):
                            if not set(qb["idx"].tolist()) <= set(qa["idx"].tolist()):
                                failD.append("%s K%d %s %s m%s not a subset" % (nm, K, gen, dd, m))
                                break
                    RES[(nm, K, gen, dd, m)] = measure(
                        [judge(r, pk) for r, pk in zip(rows, cut)])
                    ORDERS[(nm, K, gen, dd, m)] = len(key0)
            # an oracle ceiling per generator, raw and untruncated
            sc = [r["cen"][r["y"]].mean(0) for r in rows]
            RES[(nm, K, gen, "raw", "oracle")] = measure(
                [judge(r, sorted(pk, key=lambda q: float(np.linalg.norm(q["centre"] - s))))
                 for r, pk, s in zip(rows, sets, sc)])
        del BASE
        print("  scored %-7s K=%-3d %d generators x %d dedup x %d truncations"
              % (nm, K, len(GENS), len(DEDUP), len(TRUNC)), flush=True)

# ------------------------------------------------------------------ gates
P414 = json.loads((CP / "phase414" / "out" / "phase414_cross.json").read_text())
failA, failB, failC, failE = [], [], [], []
for nm in ("cv", "strict", "clean"):
    ref = P414["grid"]["%s|K30|stack->stack" % nm]
    got = RES[(nm, 30, "stack", "raw", None)]
    for f in ("reach", "s1", "s3", "prec3", "size3", "shown3"):
        if abs(got[f] - ref[f]) > 1e-12:
            failA.append("%s K30 %s %.12f vs Phase414 %.12f" % (nm, f, got[f], ref[f]))
for k, u in P414["union"].items():
    nm, kk, gen = k.split("|")
    K = int(kk[1:])
    if nm not in ("cv", "strict", "clean") or K not in KS:
        continue
    got = RES[(nm, K, gen, "raw", None)]
    if abs(got["reach"] - u["reach"]) > 1e-12:
        failB.append("%s %s reach %.12f vs Phase414 %.12f" % (k, gen, got["reach"], u["reach"]))
for (nm, K, gen, dd, m), v in RES.items():
    if dd == "raw" or m == "oracle":
        continue
    raw = RES[(nm, K, gen, "raw", m)]
    if v["reach"] > raw["reach"] + 1e-12 or v["n_pockets"] > raw["n_pockets"] + 1e-12:
        failC.append("%s K%d %s dedup %s added (%.6f vs %.6f)" % (nm, K, gen, dd, v["reach"],
                                                                  raw["reach"]))
for (nm, K, gen, dd, m), v in RES.items():
    if m == "oracle" and abs(v["s1"] - v["reach"]) > 1e-12:
        failE.append("%s K%d %s oracle@1 %.9f vs reach %.9f" % (nm, K, gen, v["s1"], v["reach"]))
for tag, f, what in (("A", failA, "stack alone against Phase 414's grid, 18 cells"),
                     ("B", failB, "raw union reach against Phase 414's union diagnostic"),
                     ("C", failC, "dedup only removes pockets"),
                     ("D", failD, "truncation is a per-pocket subset, order preserved"),
                     ("E", failE, "oracle@1 equals pool reach for every generator")):
    print("GATE %s %s -- %s" % (tag, "PASSED" if not f else "FAILED", what), flush=True)

FAILS = failA + failB + failC + failD + failE
OUT = {"config": dict(generators=list(GENS), dedup=list(DEDUP),
                      truncation=[str(t) for t in TRUNC], ks=list(KS), depths=list(DEPTHS),
                      geometry=[METHOD, "K", D, MIN_SIZE], cut=CUT, bar=BAR, budget=BUDGET,
                      guard_thresholds=THR, rand_seed=RAND_SEED,
                      reference="stack alone at the same K, dedup and truncation"),
       "gates": dict(A=not failA, B=not failB, C=not failC, D=not failD, E=not failE, F=True,
                     failures=FAILS[:40], passed=not FAILS)}
if FAILS:
    print("\nGATES FAILED, no figure is reported:", flush=True)
    for f in FAILS[:20]:
        print("  " + f, flush=True)
    Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, default=float))
    sys.exit(1)
print("GATES ALL PASSED\n", flush=True)

OUT["grid"] = {}
for (nm, K, gen, dd, m), v in RES.items():
    rec = dict(v)
    rec["guard_size_ok"] = bool(v["size3"] <= 25.0)
    rec["guard_prec_ok"] = bool(v["prec3"] >= THR[nm])
    rec["guard"] = bool(rec["guard_size_ok"] and rec["guard_prec_ok"])
    rec["budget_ok"] = bool(v["shown3"] <= BUDGET)
    OUT["grid"]["%s|K%d|%s|dd%s|m%s" % (nm, K, gen, dd, m)] = rec

# ------------------------------------------------------------------ printed view
for nm in ("cv", "clean"):
    for K in KS:
        print("=" * 118, flush=True)
        print("%s n=%d  K=%d  dedup 0.8, no truncation   (bar +%.2f over stack alone)"
              % (nm, len(POP[nm]), K, BAR), flush=True)
        print("  %-13s %-8s %-8s %-8s %-8s %-7s %-7s %-6s %s"
              % ("generator", "reach", "s1", "s3", "prec3", "size3", "shown3", "pk", "guard"),
              flush=True)
        for gen in GENS:
            v = RES[(nm, K, gen, "0.8", None)]
            g = OUT["grid"]["%s|K%d|%s|dd0.8|mNone" % (nm, K, gen)]
            print("  %-13s %-8.4f %-8.4f %-8.4f %-8.4f %-7.1f %-7.1f %-6.2f size %s  prec %s"
                  % (gen, v["reach"], v["s1"], v["s3"], v["prec3"], v["size3"], v["shown3"],
                     v["n_pockets"], "ok" if g["guard_size_ok"] else "FAIL",
                     "ok" if g["guard_prec_ok"] else "FAIL"), flush=True)

# ------------------------------------------------------------------ verdicts
def s3(nm, K, gen, dd, m):
    return RES[(nm, K, gen, dd, m)]["s3"]


V = {}
base30 = s3("cv", 30, "stack", "0.8", None)
V1 = {g: s3("cv", 30, g, "0.8", None) - base30 for g in GENS if g.startswith("stack+T")}
V["V1_union_converts_part_of_its_reach"] = dict(
    reference=base30, gains=V1, predicted="+0.010 to +0.040",
    verdict_held=all(0.010 <= v <= 0.040 for v in V1.values()))

V2 = {g: dict(prec3=RES[("cv", 30, g, "0.8", None)]["prec3"], threshold=THR["cv"],
              fails=bool(RES[("cv", 30, g, "0.8", None)]["prec3"] < THR["cv"]))
      for g in GENS}
V["V2_precision_limb_fails"] = dict(per_generator=V2,
                                    verdict_held=all(V2[g]["fails"] for g in GENS
                                                     if g.startswith("stack+T")))

V3 = {g: RES[("cv", 30, g, "0.8", None)]["size3"] for g in GENS}
V["V3_size_limb_passes"] = dict(size3=V3,
                                verdict_held=all(9.0 <= v <= 14.0 for g, v in V3.items()
                                                 if g.startswith("stack+T")))

V["V4_gain_is_partly_generic"] = dict(
    T=float(np.mean([V1[g] for g in V1])),
    F=float(np.mean([s3("cv", 30, g, "0.8", None) - base30 for g in GENS
                     if g.startswith("stack+F")])),
    rand=s3("cv", 30, "stack+rand", "0.8", None) - base30,
    verdict_held=bool(abs(s3("cv", 30, "stack+rand", "0.8", None) - base30) < 0.005))

cells = []
for K in KS:
    for dd in DEDUP:
        for m in TRUNC:
            ref = s3("cv", K, "stack", dd, m)
            for gen in GENS:
                if gen == "stack":
                    continue
                key = "cv|K%d|%s|dd%s|m%s" % (K, gen, dd, m)
                g = OUT["grid"][key]
                cells.append(dict(cell="K%d|%s|dd%s|m%s" % (K, gen, dd, m), s3=s3("cv", K, gen,
                                                                                  dd, m),
                                  gain=s3("cv", K, gen, dd, m) - ref, guard=g["guard"],
                                  prec_ok=g["guard_prec_ok"], size_ok=g["guard_size_ok"],
                                  shown3=g["shown3"], budget_ok=g["budget_ok"]))
cells.sort(key=lambda c: -c["gain"])
V["V5_equal_budget_kills_it"] = dict(
    n_clearing_bar=sum(1 for c in cells if c["gain"] >= BAR),
    n_clearing_bar_and_budget=sum(1 for c in cells if c["gain"] >= BAR and c["budget_ok"]),
    verdict_held=not any(c["gain"] >= BAR and c["budget_ok"] for c in cells))
V["decision_rule"] = dict(
    bar=BAR, budget=BUDGET, top10=cells[:10],
    n_adoptable=sum(1 for c in cells if c["gain"] >= BAR and c["guard"] and c["budget_ok"]),
    adoptable=bool(any(c["gain"] >= BAR and c["guard"] and c["budget_ok"] for c in cells)))
OUT["verdicts"] = V

print("=" * 118, flush=True)
for k, v in V.items():
    if k == "decision_rule":
        continue
    print("%-42s %s" % (k, "HELD" if v["verdict_held"] else "REFUTED"), flush=True)
    print("    " + json.dumps({a: b for a, b in v.items() if a != "verdict_held"},
                              default=lambda o: round(float(o), 4))[:640], flush=True)
dr = V["decision_rule"]
print("\nsection 2 adoption: %d cells clear +%.2f on CV AND pass both guard limbs AND show <= %.1f "
      "residues -> %s" % (dr["n_adoptable"], BAR, BUDGET,
                          "ADOPTABLE" if dr["adoptable"] else "CLOSED"), flush=True)
for c in dr["top10"][:8]:
    print("    %-30s s3 %.4f gain %+.4f  size %s prec %s shown %.1f%s"
          % (c["cell"], c["s3"], c["gain"], "ok" if c["size_ok"] else "FAIL",
             "ok" if c["prec_ok"] else "FAIL", c["shown3"], "" if c["budget_ok"] else "  OVER"),
          flush=True)

Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote", sys.argv[3], flush=True)
