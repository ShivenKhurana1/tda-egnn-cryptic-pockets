#!/usr/bin/env python3
"""Phase 414: the cross-signal ranking test pre-registered in prereg414.md.

Nothing is trained and no model runs. Five per-residue probability signals -- the shipped stack's
8-seed mean from the Phase 327 records, and Phase 412a's four probe arms -- are crossed as GENERATOR
(whose top-K residues build the pockets) against RANKER (whose probabilities, summed over a pocket's
residues, order them). The Phase 327 pockets() and judge() are used unmodified.

Phase 413 found that the only rule that helped at K = 120 scored a pocket with information the pocket
was not built from. This tests that principle with the project's strongest second signal.

Unlike Phases 412a and 413, a cell here MAY be adoptable: the comparison is stack -> stack at the
same K on the same chains, the bar is +0.02 on CV, and the Phase 327 guard must pass.

usage: cross414.py <p327_records.pkl> <preds.pt> <out.json>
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

CUT, D, MIN_SIZE = 8.0, 12.0, 3
LADDER = (30, 40, 120)
DEPTHS = (1, 3, 6, 12)
BAR = 0.02
STACK = "stack"

PRED = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
ARMS = sorted(PRED["result"])
EXTK = {k: "%s_%s" % tuple(v) for k, v in PRED["ext_key"].items()}
SIGNALS = (STACK,) + tuple(ARMS)
print("signals:", SIGNALS, flush=True)

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}


def is_clean(r):
    return not LK[r["source"]](r["key"])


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
    """Record copies carrying every signal in q["sig"], keeping only chains all arms cover."""
    out = []
    for r in base:
        sig = {STACK: np.asarray(r["p"], dtype=np.float64)}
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
        q = dict(r)
        q["sig"] = sig
        out.append(q)
    return out


POP = {"cv": attach(G["cv"], "cv"), "strict": attach(G["strict"], "ext")}
POP["clean"] = [r for r in POP["strict"] if is_clean(r)]
POP["cv760"] = [dict(r, sig={STACK: np.asarray(r["p"], dtype=np.float64)}) for r in G["cv"]]
POP["strict114"] = [dict(r, sig={STACK: np.asarray(r["p"], dtype=np.float64)}) for r in G["strict"]]
POP["clean37"] = [r for r in POP["strict114"] if is_clean(r)]
# GATE F (join)
assert len(POP["cv"]) == 733 and len(POP["strict"]) == 114, \
    "GATE F FAILED -- joined %d CV and %d strict" % (len(POP["cv"]), len(POP["strict"]))
print("GATE F PASSED -- joined %d CV, %d strict, %d clean (full: %d / %d / %d)"
      % (len(POP["cv"]), len(POP["strict"]), len(POP["clean"]), len(POP["cv760"]),
         len(POP["strict114"]), len(POP["clean37"])), flush=True)


def rank(pk, r, rk):
    """Order a fixed pocket set by the ranker's probability summed over each pocket's residues."""
    if rk == "oracle":
        sc = r["cen"][r["y"]].mean(0)
        return sorted(pk, key=lambda q: float(np.linalg.norm(q["centre"] - sc)))
    v = r["sig"][rk]
    return sorted(pk, key=lambda q: -v[q["idx"]].sum())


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
    rec["_hit3"] = [bool(any(j["dcc"] <= CUT for j in J[:3])) for J in JS]
    return rec


# the guard thresholds, read out of Phase 408's artifact rather than retyped (the Phase 411 lesson)
P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
PKEY = {"cv": "cv760", "cv760": "cv760", "strict": "strict114", "strict114": "strict114",
        "clean": "clean37", "clean37": "clean37"}
THR = {}
for nm, key in PKEY.items():
    vals = {round(float(e["guard_prec_threshold"]), 12) for e in P408["d1"][key]}
    assert len(vals) == 1, "Phase 408 stores %d thresholds for %s" % (len(vals), key)
    THR[nm] = float(P408["d1"][key][0]["guard_prec_threshold"])
print("guard thresholds (0.8 * p20, from Phase 408):",
      json.dumps({k: round(v, 6) for k, v in sorted(THR.items())}), flush=True)

# -------------------------------------------------------------------------------------------
RES = {}
UNION = {}
for nm in ("cv", "strict", "clean", "cv760", "strict114", "clean37"):
    rows = POP[nm]
    sigs = [STACK] if nm.endswith(("760", "114", "37")) else list(SIGNALS)
    for K in LADDER:
        PK = {g: [pockets(r["sig"][g], r["cen"], "grow", K, D, MIN_SIZE) for r in rows]
              for g in sigs}
        for g in sigs:
            for rk in sigs + ["oracle"]:
                JS = [judge(r, rank(pk, r, rk)) for r, pk in zip(rows, PK[g])]
                RES[(nm, K, g, rk)] = measure(JS)
        # the union diagnostic: stack-generated pockets plus arm-T-generated pockets, reach only
        if STACK in PK and "T_s0" in PK:
            for a in [x for x in sigs if x.startswith("T")]:
                JS = [judge(r, ps + pa) for r, ps, pa in zip(rows, PK[STACK], PK[a])]
                UNION[(nm, K, a)] = dict(
                    n=len(rows),
                    reach=sum(1 for J in JS if any(j["dcc"] <= CUT for j in J)) / len(rows),
                    n_pockets=float(np.mean([len(J) for J in JS])),
                    reach_stack=RES[(nm, K, STACK, STACK)]["reach"],
                    reach_arm=RES[(nm, K, a, a)]["reach"])
        del PK
        print("  scored %-9s K=%-4d %d generators x %d rankers" % (nm, K, len(sigs), len(sigs) + 1),
              flush=True)

# -------------------------------------------------------------------------------------------
# GATE A (stack path): reproduce Phase 409, read from its artifact.
P409 = json.loads((CP / "phase409" / "out" / "phase409_rules.json").read_text())["sweep"]
MAPA = {"cv760": "cv", "strict114": "strict114", "clean37": "strict_clean"}
failA = []
for nm, p409 in MAPA.items():
    for K in (30, 120):
        cell = P409[p409]["grow_K%d_d12_m3|sum" % K]
        got = RES[(nm, K, STACK, STACK)]
        for field, want in (("reach", cell["pool"]["reach_dcc"]), ("s3", cell["k3"]["success"])):
            if abs(got[field] - want) > 1e-9:
                failA.append("%s K%d %s %.10f vs Phase409 %.10f" % (nm, K, field, got[field], want))
print("GATE A %s -- stack -> stack against phase409_rules.json, %d cells"
      % ("PASSED" if not failA else "FAILED", len(MAPA) * 2 * 2), flush=True)

# GATE B / C (arm and cross paths): reproduce Phase 413.
P413 = json.loads((CP / "phase413" / "out" / "phase413_convert.json").read_text())["sweep"]
PARTNER = {a: ("T" if a[0] == "F" else "F") + a[1:] for a in ARMS}
failB, failC = [], []
for a in ARMS:
    for nm in ("cv", "strict", "clean"):
        for K in LADDER:
            own = P413["%s|K%d|sum|%s" % (a, K, nm)]
            got = RES[(nm, K, a, a)]
            for f in ("reach", "s1", "s3"):
                if abs(got[f] - own[f]) > 1e-12:
                    failB.append("%s %s K%d %s %.12f vs %.12f" % (a, nm, K, f, got[f], own[f]))
            xs = P413["%s|K%d|cross_sum|%s" % (a, K, nm)]
            gx = RES[(nm, K, a, PARTNER[a])]
            for f in ("reach", "s1", "s3"):
                if abs(gx[f] - xs[f]) > 1e-12:
                    failC.append("%s->%s %s K%d %s %.12f vs %.12f"
                                 % (a, PARTNER[a], nm, K, f, gx[f], xs[f]))
print("GATE B %s -- generator == ranker against phase413 sum, %d cells"
      % ("PASSED" if not failB else "FAILED", len(ARMS) * 3 * len(LADDER) * 3), flush=True)
print("GATE C %s -- T->F against phase413 cross_sum, %d cells"
      % ("PASSED" if not failC else "FAILED", len(ARMS) * 3 * len(LADDER) * 3), flush=True)

# GATE D (pool invariance) and GATE E (oracle sanity)
failD, failE = [], []
for (nm, K, g, rk), v in RES.items():
    ref = RES[(nm, K, g, g)]
    if abs(v["reach"] - ref["reach"]) > 1e-12 or abs(v["n_pockets"] - ref["n_pockets"]) > 1e-12:
        failD.append("%s K%d %s->%s pool moved" % (nm, K, g, rk))
    if rk == "oracle" and abs(v["s1"] - v["reach"]) > 1e-12:
        failE.append("%s K%d %s oracle@1 %.9f vs reach %.9f" % (nm, K, g, v["s1"], v["reach"]))
print("GATE D %s -- pool invariance over %d cells" % ("PASSED" if not failD else "FAILED",
                                                      len(RES)), flush=True)
print("GATE E %s -- oracle@1 equals pool reach for every generator"
      % ("PASSED" if not failE else "FAILED"), flush=True)

FAILS = failA + failB + failC + failD + failE
OUT = {"config": dict(signals=list(SIGNALS), ladder=list(LADDER), depths=list(DEPTHS),
                      geometry=["grow", "K", D, MIN_SIZE], cut=CUT, bar=BAR,
                      guard_thresholds=THR, reference_cell="stack->stack at the same K",
                      n=({nm: len(POP[nm]) for nm in POP})),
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
for (nm, K, g, rk), v in RES.items():
    rec = {k: val for k, val in v.items() if not k.startswith("_")}
    rec["guard3"] = bool(v["size3"] <= 25.0 and v["prec3"] >= THR[nm])
    OUT["grid"]["%s|K%d|%s->%s" % (nm, K, g, rk)] = rec
OUT["union"] = {"%s|K%d|stack+%s" % (nm, K, a): v for (nm, K, a), v in UNION.items()}


def s3(nm, K, g, rk):
    return RES[(nm, K, g, rk)]["s3"]


# ---- printed grid: success@3 for every generator x ranker, CV 733 ----
for nm in ("cv", "clean"):
    for K in (30, 120):
        print("=" * 104, flush=True)
        print("%s n=%d  K=%d  success@3   rows = GENERATOR, columns = RANKER   (* = guard passes)"
              % (nm, len(POP[nm]), K), flush=True)
        print("  %-8s" % "" + "".join("%-13s" % r for r in list(SIGNALS) + ["oracle"]), flush=True)
        for g in SIGNALS:
            row = "  %-8s" % g
            for rk in list(SIGNALS) + ["oracle"]:
                row += "%.4f%-7s" % (s3(nm, K, g, rk),
                                     "*" if OUT["grid"]["%s|K%d|%s->%s" % (nm, K, g, rk)]["guard3"]
                                     else "")
            print(row + "   reach %.4f" % RES[(nm, K, g, g)]["reach"], flush=True)

# ---- verdicts ----
V = {}
W1 = {a: dict(t_t=s3("cv", 120, a, a), t_stack=s3("cv", 120, a, STACK),
              gain=s3("cv", 120, a, STACK) - s3("cv", 120, a, a))
      for a in ARMS if a.startswith("T")}
V["W1_better_ranker_helps"] = dict(per_arm=W1, threshold=0.04,
                                   verdict_held=all(d["gain"] >= 0.04 for d in W1.values()))

ref120 = s3("cv", 120, STACK, STACK)
W2 = {a: dict(t_stack=s3("cv", 120, a, STACK), stack_stack=ref120,
              gain=s3("cv", 120, a, STACK) - ref120)
      for a in ARMS if a.startswith("T")}
V["W2_does_not_beat_stack_on_its_own_pockets"] = dict(
    per_arm=W2, reference=ref120, verdict_held=all(d["gain"] < BAR for d in W2.values()))

mixed30 = [(s3("cv", 30, g, rk) - s3("cv", 30, STACK, STACK), "%s->%s" % (g, rk),
            OUT["grid"]["cv|K30|%s->%s" % (g, rk)]["guard3"])
           for g in SIGNALS for rk in SIGNALS if not (g == STACK and rk == STACK)]
mixed30.sort(reverse=True)
V["W3_nothing_adoptable_at_K30"] = dict(
    reference=s3("cv", 30, STACK, STACK), bar=BAR,
    best=[dict(cell=c, gain=gn, guard=gd) for gn, c, gd in mixed30[:5]],
    n_clearing=sum(1 for gn, _, gd in mixed30 if gn >= BAR and gd),
    verdict_held=not any(gn >= BAR and gd for gn, _, gd in mixed30))

W4 = {}
for a in [x for x in ARMS if x.startswith("T")]:
    u = UNION[("clean", 120, a)]
    W4[a] = dict(stack=round(u["reach_stack"] * u["n"]), arm=round(u["reach_arm"] * u["n"]),
                 union=round(u["reach"] * u["n"]), n=u["n"], union_reach=u["reach"],
                 union_pockets=u["n_pockets"])
V["W4_generators_are_complementary"] = dict(
    per_arm=W4, predicted_union_at_least=33,
    verdict_held=all(d["union"] >= 33 for d in W4.values()))

W5 = {}
for K in LADDER:
    base = s3("cv", K, STACK, STACK)
    W5["K%d" % K] = {a: s3("cv", K, STACK, a) - base for a in ARMS}
V["W5_roles_not_symmetric"] = dict(
    stack_ranked_by_arm_minus_stack=W5,
    verdict_held=all(v < 0 for d in W5.values() for v in d.values()))

# the section 5 decision rule, over every mixed cell at every K
cells = []
for K in LADDER:
    base = s3("cv", K, STACK, STACK)
    for g in SIGNALS:
        for rk in SIGNALS:
            if g == STACK and rk == STACK:
                continue
            key = "cv|K%d|%s->%s" % (K, g, rk)
            cells.append(dict(cell="K%d|%s->%s" % (K, g, rk), s3=s3("cv", K, g, rk),
                              gain=s3("cv", K, g, rk) - base, guard=OUT["grid"][key]["guard3"]))
cells.sort(key=lambda c: -c["gain"])
V["decision_rule"] = dict(
    bar=BAR, top8=cells[:8],
    n_clearing_bar_and_guard=sum(1 for c in cells if c["gain"] >= BAR and c["guard"]),
    adoptable=bool(any(c["gain"] >= BAR and c["guard"] for c in cells)))
OUT["verdicts"] = V

print("=" * 104, flush=True)
for k, v in V.items():
    if k == "decision_rule":
        continue
    print("%-44s %s" % (k, "HELD" if v["verdict_held"] else "REFUTED"), flush=True)
    print("    " + json.dumps({a: b for a, b in v.items() if a != "verdict_held"},
                              default=lambda o: round(float(o), 4))[:620], flush=True)
dr = V["decision_rule"]
print("\nsection 5: %d mixed cells clear +%.2f on CV AND pass the guard -> %s"
      % (dr["n_clearing_bar_and_guard"], BAR, "ADOPTABLE" if dr["adoptable"] else "CLOSED"),
      flush=True)
for c in dr["top8"][:6]:
    print("    %-22s s3 %.4f  gain %+.4f  guard %s" % (c["cell"], c["s3"], c["gain"], c["guard"]),
          flush=True)
print("\nunion reach (diagnostic, reach only):", flush=True)
for (nm, K, a), u in sorted(UNION.items()):
    if nm in ("cv", "clean") and K == 120:
        print("    %-7s K%d stack+%s: stack %.4f  arm %.4f  UNION %.4f  (%.1f pockets)"
              % (nm, K, a, u["reach_stack"], u["reach_arm"], u["reach"], u["n_pockets"]), flush=True)

Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote", sys.argv[3], flush=True)
