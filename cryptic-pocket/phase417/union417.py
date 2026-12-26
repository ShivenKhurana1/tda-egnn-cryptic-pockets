#!/usr/bin/env python3
"""Phase 417: the equal-budget union test pre-registered in prereg417.md.

Nothing is trained. Phase 416's geometric cavities are unioned with the shipped generator's
pockets, ranked by the stack, deduped, and then TRUNCATED to the shipped output budget with
Phase 411's machinery. The question is whether the +0.025 to +0.028 CV gain survives when the
method is not allowed to show a third more residues than the configuration it would replace.

Both the truncation and the measurement are lifted BY TEXT out of the published scripts, so
neither can drift: `truncate` from phase411/sweep411.py, and `dedup`/`by_stack`/`measure`
from phase416/sweep416.py.

usage: union417.py <p327_records.pkl> <out.json>
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G                                    # noqa: E402
from homflags import load_flags, make_lookup                                # noqa: E402
import cavity416 as CAV                                                     # noqa: E402

CUT, BAR = 8.0, 0.02
DEPTHS = (1, 3, 6, 12)
DEDUP_THR = 0.5
BURY, LINK, MS, MINSPH = (55, 65), (3.0, 4.0), (10, 12, 15), (4, 8)
TRUNCS = (None, 15, 12, 10, 9, 8)
RAND_SEEDS = (4160, 4161, 4162, 4163, 4164)
ADOPTED = ("grow", 30, 12.0, 3)
SHIPPED_CV = 0.6947368421052632

# ---------------------------------------------------------------- lift truncate from Phase 411
SRC411 = (CP / "phase411" / "sweep411.py").read_text()
H411 = "def truncate(r, q, m):"
T411 = "# ------------------------------------------------------------------ build the full pockets once"
B411 = SRC411[SRC411.index(H411):SRC411.index(T411)]
NS411 = {"np": np}
exec(compile(B411, "sweep411.py::truncate", "exec"), NS411)
truncate = NS411["truncate"]

# ---------------------------------------------------------------- lift the helpers from Phase 416
SRC416 = (CP / "phase416" / "sweep416.py").read_text()
H416 = "# ---------------------------------------------------------------- helpers"
T416 = "# ---------------------------------------------------------------- the reference"
B416 = SRC416[SRC416.index(H416) + len(H416):SRC416.index(T416)]
NS416 = {"np": np, "CUT": CUT, "DEPTHS": DEPTHS, "DEDUP_THR": DEDUP_THR}
exec(compile(B416, "sweep416.py::helpers", "exec"), NS416)
dedup, by_stack, measure = NS416["dedup"], NS416["by_stack"], NS416["measure"]
print("lifted truncate from sweep411.py (%d chars) and dedup/by_stack/measure from sweep416.py "
      "(%d chars)" % (len(B411), len(B416)), flush=True)

# ---------------------------------------------------------------- populations
HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
POP = {"cv": G["cv"], "strict114": G["strict"], "testother166": G["test other"]}
POP["clean37"] = [r for r in G["strict"] if not LK[r["source"]](r["key"])]
assert [len(POP[k]) for k in ("cv", "strict114", "clean37", "testother166")] == [760, 114, 37, 166]
print("populations:", {k: len(v) for k, v in POP.items()}, flush=True)

P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
P408KEY = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37",
           "testother166": "testother166"}
THR = {nm: float(P408["d1"][P408KEY[nm]][0]["guard_prec_threshold"]) for nm in POP}

# ---------------------------------------------------------------- the sphere cache (Phase 416's)
CF = Path("/private/tmp/claude-502/s/015024508289/scratchpad/phase416_spheres.pkl")
assert CF.exists(), "Phase 416's sphere cache is missing; re-run sweep416.py to rebuild it"
_blob = pickle.loads(CF.read_bytes())
CACHE = _blob["cache"]
ALL = {r["key"]: r for nm in POP for r in POP[nm]}
assert set(CACHE) == set(ALL), "the cached sphere set does not match this population"
print("sphere cache loaded: %d chains, mean %.0f alpha spheres"
      % (len(CACHE), np.mean([len(v[0]) for v in CACHE.values()])), flush=True)

# ---------------------------------------------------------------- the reference and the budget
REF, STACKPK = {}, {}
for nm, rows in POP.items():
    STACKPK[nm] = [pockets(r["p"], r["cen"], *ADOPTED) for r in rows]
    REF[nm] = measure([judge(r, pk) for r, pk in zip(rows, STACKPK[nm])])
BUDGET = {nm: REF[nm]["shown3"] for nm in POP}

PUB = {"cv": 0.6947368421052632, "strict114": 0.6929824561404,
       "clean37": 0.6216216216216216, "testother166": 0.7771084337349398}
P409 = json.loads((CP / "phase409" / "out" / "phase409_rules.json").read_text())["sweep"]
M409 = {"cv": "cv", "strict114": "strict114", "clean37": "strict_clean",
        "testother166": "testother166"}
PREREG_BUDGET = {"cv": 26.6986842105263, "strict114": 26.6491228070175,
                 "clean37": 25.7567567567568, "testother166": 26.5783132530120}
failA = []
for nm in POP:
    if abs(REF[nm]["s3"] - PUB[nm]) > 1e-12:
        failA.append("%s s3 %.13f vs published %.13f" % (nm, REF[nm]["s3"], PUB[nm]))
    want = P409[M409[nm]]["grow_K30_d12_m3|sum"]["pool"]["reach_dcc"]
    if abs(REF[nm]["reach"] - want) > 1e-12:
        failA.append("%s reach %.13f vs Phase409 %.13f" % (nm, REF[nm]["reach"], want))
    if abs(BUDGET[nm] - PREREG_BUDGET[nm]) > 1e-10:
        failA.append("%s budget %.13f vs prereg \u00a72 %.13f" % (nm, BUDGET[nm],
                                                                 PREREG_BUDGET[nm]))
print("GATE A %s -- the shipped reference against the published figures, Phase 409's reach, "
      "and the \u00a72 budget constants" % ("PASSED" if not failA else "FAILED"), flush=True)
for nm in ("cv", "strict114", "clean37", "testother166"):
    print("   %-13s s3 %.4f  prec3 %.4f  size3 %.2f  budget(shown3) %.4f  guard thr %.4f"
          % (nm, REF[nm]["s3"], REF[nm]["prec3"], REF[nm]["size3"], BUDGET[nm], THR[nm]),
          flush=True)


def prep(rows, pk_lists, dd=True):
    """rank, then dedup when the arm uses it. Neither step depends on the truncation, so this is
    done once per candidate set and reused across every m.

    `dd` exists because Phase 416 deduped its UNION arm and did NOT dedup its geometry-alone arm
    (sweep416.py lines `RES[(nm, tag, "geom", "stack")]` vs `RES[(nm, tag, "stack+geom",
    "stack")]`). Version 1 of this script applied dedup to both and GATE B caught it: all 40
    stored failures were on the geometry-alone arm, with n_pockets 34.48 against Phase 416's
    36.72, while every union cell reproduced bit-identically. Matching Phase 416 per arm keeps
    GATE B a real reproduction.
    """
    out = [by_stack(list(pk), r) for r, pk in zip(rows, pk_lists)]
    return [dedup(q) for q in out] if dd else out


def run(rows, kept_lists, m):
    """truncate -> judge. Phase 411's `after` mode: the list is NOT re-ranked afterwards."""
    JS, subset_fail = [], []
    for r, kept in zip(rows, kept_lists):
        cut = [truncate(r, q, m) for q in kept]
        if len(cut) != len(kept):
            subset_fail.append("%s list length changed" % r["key"])
        for a, b in zip(kept, cut):
            sa, sb = set(a["idx"].tolist()), set(b["idx"].tolist())
            if not sb <= sa or (m is not None and len(sb) > m):
                subset_fail.append("%s pocket is not a truncated subset" % r["key"])
        JS.append(judge(r, cut))
    return measure(JS), subset_fail


# ---------------------------------------------------------------- the sweep
RES, failC, failE = {}, [], []
t0 = time.time()

# the stack arm depends only on m, not on the cell
STACKKEPT = {nm: prep(rows, STACKPK[nm]) for nm, rows in POP.items()}
for m in TRUNCS:
    for nm, rows in POP.items():
        rec, sf = run(rows, STACKKEPT[nm], m)
        RES[(nm, "-", "stack", m)] = rec
        failC += sf
print("stack arm done (%.0f s)" % (time.time() - t0), flush=True)

for bury in BURY:
    for link in LINK:
        for minsph in MINSPH:
            GRP = {nm: [CAV.cluster(*CACHE[r["key"]], bury, link, minsph) for r in POP[nm]]
                   for nm in POP}
            for mm in MS:
                tag = "b%d_l%.0f_m%d_s%d" % (bury, link, mm, minsph)
                for nm, rows in POP.items():
                    gp = [CAV.to_pockets(r["cen"], g, mm) for r, g in zip(rows, GRP[nm])]
                    kk = [len(pk) for pk in gp]
                    uni = [list(a) + list(b) for a, b in zip(STACKPK[nm], gp)]
                    draws = []
                    for sd in RAND_SEEDS:
                        rng = np.random.default_rng(sd)
                        rp = [CAV.random_pockets(r["cen"], k, mm, rng)
                              for r, k in zip(rows, kk)]
                        for r, a, k in zip(rows, rp, kk):
                            if len(a) != min(k, len(r["cen"])):
                                failE.append("%s %s %d count %d vs %d"
                                             % (tag, r["key"], sd, len(a), k))
                        draws.append([list(a) + list(b) for a, b in zip(STACKPK[nm], rp)])
                    kept_g = prep(rows, gp, dd=False)       # Phase 416 does not dedup this arm
                    kept_u = prep(rows, uni)
                    kept_d = [prep(rows, d) for d in draws]
                    for m in TRUNCS:
                        rec, sf = run(rows, kept_g, m)
                        RES[(nm, tag, "geom", m)] = rec
                        failC += sf
                        rec, sf = run(rows, kept_u, m)
                        RES[(nm, tag, "stack+geom", m)] = rec
                        failC += sf
                        ds = []
                        for d in kept_d:
                            rec2, sf2 = run(rows, d, m)
                            ds.append(rec2)
                            failC += sf2
                        RES[(nm, tag, "stack+rand", m)] = dict(
                            n=ds[0]["n"],
                            **{f: float(np.mean([x[f] for x in ds]))
                               for f in ("reach", "n_pockets")
                               + tuple("s%d" % d for d in DEPTHS)
                               + tuple("prec%d" % d for d in DEPTHS)
                               + tuple("size%d" % d for d in DEPTHS)
                               + tuple("shown%d" % d for d in DEPTHS)},
                            s3_draws=[x["s3"] for x in ds],
                            shown3_draws=[x["shown3"] for x in ds])
            print("  swept b%d_l%.0f_s%d (%.0f s)" % (bury, link, minsph, time.time() - t0),
                  flush=True)
            del GRP

TAGS = sorted({t for (_, t, _, _) in RES if t != "-"})

# GATE B: at m=None the union must reproduce Phase 416 bit-identically
P416 = json.loads((CP / "phase416" / "out" / "phase416_cavity.json").read_text())["sweep"]
failB = []
for nm in POP:
    for tag in TAGS:
        for arm, k416 in (("stack+geom", "stack+geom|stack"), ("geom", "geom|stack")):
            got = RES[(nm, tag, arm, None)]
            want = P416["%s|%s|%s" % (nm, tag, k416)]
            for f in ("s3", "prec3", "size3", "shown3", "reach", "n_pockets"):
                if abs(got[f] - want[f]) > 1e-12:
                    failB.append("%s %s %s %s %.13f vs Phase416 %.13f"
                                 % (nm, tag, arm, f, got[f], want[f]))
print("GATE B %s -- %d untruncated cells against Phase 416 (%d mismatches)"
      % ("PASSED" if not failB else "FAILED", len(POP) * len(TAGS) * 2, len(failB)), flush=True)

# GATE D: the stack arm against Phase 411's published `after|K30` truncations
P411 = json.loads((CP / "phase411" / "out" / "phase411_truncate.json").read_text())["results"]
P411POP = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37",
           "testother166": "testother166"}
failD, nD = [], 0
for m in TRUNCS:
    key411 = "mnone" if m is None else "m%d" % m
    for nm in POP:
        k = "after|K30|%s|%s" % (key411, P411POP[nm])
        if k not in P411:
            continue
        nD += 1
        got, want = RES[(nm, "-", "stack", m)], P411[k]
        for a, b in (("s3", "s3"), ("prec3", "prec"), ("size3", "size"), ("shown3", "shown")):
            if abs(got[a] - want[b]) > 1e-12:
                failD.append("%s %s %s %.13f vs Phase411 %.13f" % (nm, key411, a, got[a],
                                                                  want[b]))
print("GATE D %s -- %d stack-arm cells against Phase 411's after|K30 truncations"
      % ("PASSED" if not failD else "FAILED", nD), flush=True)

# GATE F: shown3 is non-increasing as m decreases
failF = []
ORD = [None, 15, 12, 10, 9, 8]
for nm in POP:
    for tag, arm in [("-", "stack")] + [(t, a) for t in TAGS
                                        for a in ("geom", "stack+geom", "stack+rand")]:
        seq = [RES[(nm, tag, arm, m)]["shown3"] for m in ORD]
        for i in range(len(seq) - 1):
            if seq[i + 1] > seq[i] + 1e-12:
                failF.append("%s %s %s shown3 rises %.6f -> %.6f at m=%s"
                             % (nm, tag, arm, seq[i], seq[i + 1], ORD[i + 1]))
print("GATE F %s -- shown3 non-increasing in m for every arm, cell and population"
      % ("PASSED" if not failF else "FAILED"), flush=True)
print("GATE C %s -- truncation is a per-pocket subset with order preserved"
      % ("PASSED" if not failC else "FAILED"), flush=True)
print("GATE E %s -- every random draw matches the geometric pocket count per chain"
      % ("PASSED" if not failE else "FAILED"), flush=True)

FAILS = failA + failB + failC + failD + failE + failF
OUT = {"config": dict(bury=list(BURY), link=list(LINK), m=list(MS), minsph=list(MINSPH),
                      truncs=["none" if m is None else m for m in TRUNCS],
                      dedup=DEDUP_THR, rand_seeds=list(RAND_SEEDS), bar=BAR,
                      budget=BUDGET, guard_thresholds=THR, adopted=list(ADOPTED),
                      order="rank -> dedup -> truncate -> judge (Phase 411 `after`, no re-rank)",
                      shipped_cv=SHIPPED_CV),
       "gates": dict(A=not failA, B=not failB, C=not failC, D=not failD, E=not failE,
                     F=not failF, failures=FAILS[:40], passed=not FAILS),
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
for (nm, tag, arm, m), v in RES.items():
    rec = {k: val for k, val in v.items() if not k.startswith("_")}
    rec["guard_size_ok"] = bool(v["size3"] <= 25.0)
    rec["guard_prec_ok"] = bool(v["prec3"] >= THR[nm])
    rec["guard"] = bool(rec["guard_size_ok"] and rec["guard_prec_ok"])
    rec["budget_ok"] = bool(v["shown3"] <= BUDGET[nm] + 1e-12)
    rec["gain_vs_shipped"] = v["s3"] - REF[nm]["s3"]
    OUT["sweep"]["%s|%s|%s|m%s" % (nm, tag, arm, "none" if m is None else m)] = rec

# ---------------------------------------------------------------- the CV table
print("=" * 128, flush=True)
print("CV 760  success@3   shipped %.4f   budget shown3 <= %.4f   bar +%.2f"
      % (REF["cv"]["s3"], BUDGET["cv"], BAR), flush=True)
print("  %-9s %-8s %-8s %-8s %-9s %-7s %-7s %-7s %s"
      % ("m", "stack", "union", "rand", "u-rand", "gain", "prec3", "shown3", "guard/budget"),
      flush=True)
for m in TRUNCS:
    st = RES[("cv", "-", "stack", m)]
    best = max(TAGS, key=lambda t: RES[("cv", t, "stack+geom", m)]["s3"])
    u = RES[("cv", best, "stack+geom", m)]
    rd = RES[("cv", best, "stack+rand", m)]
    print("  %-9s %-8.4f %-8.4f %-8.4f %+-9.4f %+-7.4f %-7.4f %-7.2f %s / %s   [%s]"
          % ("none" if m is None else m, st["s3"], u["s3"], rd["s3"], u["s3"] - rd["s3"],
             u["s3"] - REF["cv"]["s3"], u["prec3"], u["shown3"],
             "ok" if (u["size3"] <= 25.0 and u["prec3"] >= THR["cv"]) else "FAIL",
             "ok" if u["shown3"] <= BUDGET["cv"] + 1e-12 else "FAIL", best), flush=True)

# ---------------------------------------------------------------- verdicts
V = {}
inb = [(t, m) for t in TAGS for m in TRUNCS
       if RES[("cv", t, "stack+geom", m)]["shown3"] <= BUDGET["cv"] + 1e-12]
if inb:
    bt, bm = max(inb, key=lambda c: RES[("cv", c[0], "stack+geom", c[1])]["s3"])
    bu = RES[("cv", bt, "stack+geom", bm)]
    g = bu["s3"] - SHIPPED_CV
else:
    bt, bm, bu, g = None, None, None, None
V["Y1_gain_does_not_survive"] = dict(
    n_cells_in_budget=len(inb), best_cell=bt, best_m="none" if bm is None else bm,
    best_s3=None if bu is None else bu["s3"], gain=g, predicted="-0.010 to +0.015",
    verdict_held=bool(g is not None and g < BAR))

V["Y2_guard_and_budget_both_pass"] = dict(
    n_guard_and_budget=sum(1 for t in TAGS for m in TRUNCS
                           if OUT["sweep"]["cv|%s|stack+geom|m%s"
                                           % (t, "none" if m is None else m)]["guard"]
                           and OUT["sweep"]["cv|%s|stack+geom|m%s"
                                            % (t, "none" if m is None else m)]["budget_ok"]),
    verdict_held=bool(any(OUT["sweep"]["cv|%s|stack+geom|m%s"
                                       % (t, "none" if m is None else m)]["guard"]
                          and OUT["sweep"]["cv|%s|stack+geom|m%s"
                                           % (t, "none" if m is None else m)]["budget_ok"]
                          for t in TAGS for m in TRUNCS if m is not None and m <= 10)))

if bt is not None:
    gapm = bu["s3"] - RES[("cv", bt, "stack+rand", bm)]["s3"]
else:
    gapm = None
gaps = {("none" if m is None else m): max(
    RES[("cv", t, "stack+geom", m)]["s3"] - RES[("cv", t, "stack+rand", m)]["s3"] for t in TAGS)
    for m in TRUNCS}
V["Y3_margin_over_random_union_shrinks"] = dict(
    best_cell_gap=gapm, best_gap_per_m=gaps, phase416_margin=0.2516,
    predicted="+0.000 to +0.040",
    verdict_held=bool(gapm is not None and 0.0 <= gapm <= 0.040))

V["Y4_clean37_does_not_move"] = dict(
    best_cv_cell=bt, best_m="none" if bm is None else bm,
    clean37_gain=None if bt is None else (RES[("clean37", bt, "stack+geom", bm)]["s3"]
                                          - REF["clean37"]["s3"]),
    verdict_held=bool(bt is not None
                      and RES[("clean37", bt, "stack+geom", bm)]["s3"]
                      - REF["clean37"]["s3"] <= 0.0))

adopt = []
for t in TAGS:
    for m in TRUNCS:
        k = "cv|%s|stack+geom|m%s" % (t, "none" if m is None else m)
        rec = OUT["sweep"][k]
        rmargin = (RES[("cv", t, "stack+geom", m)]["s3"]
                   - RES[("cv", t, "stack+rand", m)]["s3"])
        if (rec["gain_vs_shipped"] >= BAR and rec["guard"] and rec["budget_ok"]
                and rmargin >= BAR):
            adopt.append(dict(cell=t, m="none" if m is None else m, s3=rec["s3"],
                              gain=rec["gain_vs_shipped"], rand_margin=rmargin,
                              shown3=rec["shown3"]))
V["decision"] = dict(n_adoptable=len(adopt), adoptable=adopt,
                     rule="gain >= 0.02 AND guard AND shown3 <= budget AND "
                          "gain over the matched-random union >= 0.02")
OUT["verdicts"] = V

print("=" * 128, flush=True)
for k, v in V.items():
    if not isinstance(v, dict) or "verdict_held" not in v:
        continue
    print("%-42s %s" % (k, "HELD" if v["verdict_held"] else "REFUTED"), flush=True)
    print("    " + json.dumps({a: b for a, b in v.items() if a != "verdict_held"},
                              default=lambda o: round(float(o), 4))[:620], flush=True)

if bt is not None:
    print("\nbest in-budget union cell: %s at m=%s" % (bt, "none" if bm is None else bm),
          flush=True)
    for nm in ("cv", "strict114", "clean37", "testother166"):
        u = RES[(nm, bt, "stack+geom", bm)]
        rd = RES[(nm, bt, "stack+rand", bm)]
        st = RES[(nm, "-", "stack", bm)]
        print("   %-13s union %.4f  gain vs shipped %+.4f  vs truncated stack %+.4f  "
              "vs rand union %+.4f  shown3 %.2f  budget %s"
              % (nm, u["s3"], u["s3"] - REF[nm]["s3"], u["s3"] - st["s3"], u["s3"] - rd["s3"],
                 u["shown3"], "ok" if u["shown3"] <= BUDGET[nm] + 1e-12 else "FAIL"),
              flush=True)
print("\nADOPTABLE CELLS: %d of %d" % (len(adopt), len(TAGS) * len(TRUNCS)), flush=True)
Path(sys.argv[2]).write_text(json.dumps(OUT, indent=1, default=float))
print("wrote %s" % sys.argv[2], flush=True)
