#!/usr/bin/env python3
"""Phase 413: the K=120 convertibility sweep pre-registered in prereg413.md.

Nothing is trained and no model runs. The Phase 412a dump supplies the probabilities, the Phase 327
code builds the pockets, and this script only RE-ORDERS them -- by the 16 label-free rules and 2
references lifted out of phase381/sweep381.py by text, plus 3 cross-arm rules this phase adds.

The question: Phase 412a put a site residue in the pool for 31 of 37 homology-clean cryptic chains
at K = 120 against 23 frozen, while success@3 stayed 0.4865 for all four arms. Can any ordering of
that pool find the extra candidates?

Section 2 of the pre-registration forbids comparing any figure here to any published project figure;
only within-phase contrasts are read, and no cell is adoptable.

usage: sweep413.py <p327_records.pkl> <preds.pt> <out.json>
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

CUT = 8.0
D, MIN_SIZE = 12.0, 3               # the adopted geometry, with only K varied
LADDER = (30, 40, 120)
DEPTHS = (1, 3, 6, 12)
BAR = 0.02
PRIMARY_K = 120

# ---------------------------------------------------------------------------------------------
# The published rule family, lifted from sweep381.py by text so it cannot drift. Phase 410 lifted
# Phase 382's featurizer the same way. The block spans the two banner comments and contains _rg,
# _nlarge, make_rules, RULES, CAND, the two references, ALL_RULES and reorder.
SRC = (CP / "phase381" / "sweep381.py").read_text()
HEAD = "# ---------------------------------------------------------------- the ranking rules"
TAIL = "# ---------------------------------------------------------------- populations"
assert SRC.count(HEAD) == 1 and SRC.count(TAIL) == 1, "the sweep381 banners are not unique"
BLOCK = SRC[SRC.index(HEAD) + len(HEAD):SRC.index(TAIL)]
assert "def make_rules" in BLOCK and "def reorder" in BLOCK, "the lifted block is not the rule family"
NS = {"np": np, "print": lambda *a, **k: None}
exec(compile(BLOCK, "sweep381.py::rules", "exec"), NS)
RULES, CAND, reorder = NS["RULES"], NS["CAND"], NS["reorder"]
PUB_CAND = ("sum", "mean", "max", "median", "sum_n025", "sum_n050", "sum_n075", "top3sum", "top5sum",
            "top3mean", "sumsq", "count_top20", "rg", "sum_rg", "burial", "sum_burial")
PUB_REF = ("p2r_sum", "oracle_dcc")

# --- the three additions this phase makes, labelled as additions (prereg section 1) ---
# They order a FIXED pocket set by the partner arm's probabilities, attached to each record as "pp".
# Label-free: predictions only, never y.
RULES["cross_sum"] = lambda w, n, c, q, r, t: float(r["pp"][q["idx"]].sum())
RULES["cross_mean"] = lambda w, n, c, q, r, t: float(r["pp"][q["idx"]].mean())
RULES["geo_sum"] = lambda w, n, c, q, r, t: float(np.sqrt(w * r["pp"][q["idx"]]).sum())
ADDED = ("cross_sum", "cross_mean", "geo_sum")
LABEL_FREE = tuple(PUB_CAND) + ADDED
ALL_RULES = tuple(PUB_CAND) + ADDED + tuple(PUB_REF)

# GATE D (family integrity): the lifted block yields exactly the published names.
gateD = (tuple(CAND) == PUB_CAND and all(k in RULES for k in PUB_REF))
assert gateD, "GATE D FAILED -- lifted candidates %s" % (tuple(CAND),)
print("GATE D PASSED -- lifted %d published candidates + %d references from sweep381.py, "
      "added %d cross-arm rules" % (len(PUB_CAND), len(PUB_REF), len(ADDED)), flush=True)

# ---------------------------------------------------------------------------------------------
PRED = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
ARMS = sorted(PRED["result"])
PARTNER = {a: ("T" if a[0] == "F" else "F") + a[1:] for a in ARMS}
EXTK = {k: "%s_%s" % tuple(v) for k, v in PRED["ext_key"].items()}
print("arms:", ARMS, "| partners:", PARTNER, flush=True)

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}


def is_clean(r):
    return not LK[r["source"]](r["key"])


def resolve(arm_key):
    """One arm's dump as {record key: probability vector}, for CV and for the external sets."""
    res = PRED["result"][arm_key]
    assert res.get("folds_done") == 4, "arm %s is partial" % arm_key
    cv, ext = {}, {}
    for k, v in res["oof"].items():
        cv["%s_%s" % k] = np.asarray(v, dtype=np.float64)
    for k, v in res["ext"].items():
        rk = EXTK.get(k, "%s_%s" % k)
        if rk in ext:
            continue                   # csb013/csb025 are two sites on one chain, 2XB1_A
        ext[rk] = np.asarray(v, dtype=np.float64)
    return cv, ext


PMAP = {a: resolve(a) for a in ARMS}


def build(arm):
    """Record copies carrying this arm's probabilities in "p" and the partner's in "pp"."""
    cvp, extp = PMAP[arm]
    pcv, pext = PMAP[PARTNER[arm]]
    out = {}
    for nm, rows, mine, theirs in (("cv", G["cv"], cvp, pcv), ("strict", G["strict"], extp, pext)):
        got = []
        for r in rows:
            if r["key"] not in mine:
                continue
            p = mine[r["key"]]
            assert len(p) == len(r["p"]), "length mismatch at " + r["key"]
            assert p.min() >= 0.0 and p.max() <= 1.0, "probability out of range at " + r["key"]
            q = dict(r)
            q["p"] = p
            q["pp"] = theirs[r["key"]]
            got.append(q)
        out[nm] = got
    out["clean"] = [r for r in out["strict"] if is_clean(r)]
    # GATE E (join): the Phase 412a join, re-asserted here.
    assert len(out["cv"]) == 733 and len(out["strict"]) == 114, \
        "GATE E FAILED -- joined %d CV and %d strict" % (len(out["cv"]), len(out["strict"]))
    return out


def measure(JS):
    """Phase 412a's measure(), computed from a judged list: reach, success, and the guard terms."""
    n = len(JS)
    reach = sum(1 for J in JS if any(j["dcc"] <= CUT for j in J))
    rec = dict(n=n, reach=reach / n,
               n_pockets=float(np.mean([len(J) for J in JS])))
    for d in DEPTHS:
        hit = [any(j["dcc"] <= CUT for j in J[:d]) for J in JS]
        nn = sum(sum(j["n"] for j in J[:d]) for J in JS)
        ns = sum(sum(j["n_site"] for j in J[:d]) for J in JS)
        rec["s%d" % d] = float(np.mean(hit))
        rec["prec%d" % d] = ns / max(nn, 1)
        rec["size%d" % d] = float(np.mean([np.mean([j["n"] for j in J[:d]]) if J else 0.0
                                           for J in JS]))
        rec["shown%d" % d] = nn / n
    rec["_hit3"] = [bool(any(j["dcc"] <= CUT for j in J[:3])) for J in JS]
    rec["_reach"] = [bool(any(j["dcc"] <= CUT for j in J)) for J in JS]
    return rec


# the guard's precision thresholds, read from Phase 408's artifact (they already carry the 0.8).
P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())


def pub_threshold(name):
    """0.8 * p20 as Phase 408 stored it, read out of d1 rather than retyped (the Phase 411 lesson).

    Phase 408's cv760 is the full CV 760 while this phase's CV is the 733 that survive the Phase 386
    exclusion, so for CV this is a published constant from a slightly wider population. Each arm's
    own p20 is computed alongside it, and no cell here is adoptable either way.
    """
    key = {"cv": "cv760", "strict": "strict114", "clean": "clean37"}[name]
    vals = {round(float(e["guard_prec_threshold"]), 12) for e in P408["d1"][key]}
    assert len(vals) == 1, "Phase 408 stores %d thresholds for %s" % (len(vals), key)
    return float(P408["d1"][key][0]["guard_prec_threshold"])


THR_PUB = {nm: pub_threshold(nm) for nm in ("cv", "strict", "clean")}
print("Phase 408 guard thresholds (0.8 * p20 already applied):",
      json.dumps({k: round(v, 6) for k, v in THR_PUB.items()}), flush=True)


def own_p20(rows):
    return float(sum(r["y"][np.argsort(-r["p"], kind="stable")[:20]].sum() for r in rows)
                 / (20 * len(rows)))


# ---------------------------------------------------------------------------------------------
RES = {}
OWN_THR = {}
for arm in ARMS:
    POPS = build(arm)
    OWN_THR[arm] = {nm: 0.8 * own_p20(POPS[nm]) for nm in ("cv", "strict", "clean")}
    T20 = {nm: [float(np.sort(r["p"])[-20]) if len(r["p"]) >= 20 else float(r["p"].min())
                for r in POPS[nm]] for nm in ("cv", "strict")}
    T20["clean"] = [t for r, t in zip(POPS["strict"], T20["strict"]) if is_clean(r)]
    for K in LADDER:
        PK = {nm: [pockets(r["p"], r["cen"], "grow", K, D, MIN_SIZE) for r in POPS[nm]]
              for nm in ("cv", "strict")}
        PK["clean"] = [pk for r, pk in zip(POPS["strict"], PK["strict"]) if is_clean(r)]
        for rule in ALL_RULES:
            for nm in ("cv", "strict", "clean"):
                JS = [judge(r, reorder(pk, rule, r, t))
                      for r, pk, t in zip(POPS[nm], PK[nm], T20[nm])]
                RES[(arm, K, rule, nm)] = measure(JS)
        del PK
        print("  scored %s K=%d (%d rules x 3 populations)" % (arm, K, len(ALL_RULES)), flush=True)

# ---------------------------------------------------------------------------------------------
# GATE A (reproduction): the `sum` rule is pockets()'s own order, so it must reproduce Phase 412a.
PREV = json.loads((CP / "phase412" / "out" / "phase412a_scored.json").read_text())
failA = []
for arm in ARMS:
    for nm in ("cv", "strict", "clean"):
        for K in LADDER:
            old = PREV[arm]["pops"][nm][str(K)]
            new = RES[(arm, K, "sum", nm)]
            for f_new, f_old in (("reach", "reach"), ("s1", "s1"), ("s3", "s3")):
                if abs(new[f_new] - old[f_old]) > 1e-12:
                    failA.append("%s %s K%d %s %.12f vs %.12f"
                                 % (arm, nm, K, f_new, new[f_new], old[f_old]))
print("GATE A %s -- the sum rule against phase412a_scored.json, %d cells"
      % ("PASSED" if not failA else "FAILED", len(ARMS) * 3 * len(LADDER) * 3), flush=True)

# GATE B (pool invariance): re-ordering cannot change which pockets exist.
failB = []
for arm in ARMS:
    for K in LADDER:
        for nm in ("cv", "strict", "clean"):
            ref = RES[(arm, K, "sum", nm)]
            for rule in ALL_RULES:
                q = RES[(arm, K, rule, nm)]
                if (abs(q["reach"] - ref["reach"]) > 1e-12
                        or abs(q["n_pockets"] - ref["n_pockets"]) > 1e-12):
                    failB.append("%s K%d %s %s pool moved" % (arm, K, nm, rule))
print("GATE B %s -- pool invariance across %d rules, %d K, %d populations, %d arms"
      % ("PASSED" if not failB else "FAILED", len(ALL_RULES), len(LADDER), 3, len(ARMS)), flush=True)

# GATE C (oracle sanity): the oracle ranks the closest pocket first.
failC = []
for arm in ARMS:
    for K in LADDER:
        for nm in ("cv", "strict", "clean"):
            o = RES[(arm, K, "oracle_dcc", nm)]
            if abs(o["s1"] - o["reach"]) > 1e-12:
                failC.append("%s K%d %s oracle@1 %.9f vs reach %.9f" % (arm, K, nm, o["s1"],
                                                                       o["reach"]))
print("GATE C %s -- oracle@1 equals pool reach everywhere"
      % ("PASSED" if not failC else "FAILED"), flush=True)

FAILS = failA + failB + failC
OUT = {"config": dict(ladder=list(LADDER), depths=list(DEPTHS), geometry=["grow", "K", D, MIN_SIZE],
                      cut=CUT, bar=BAR, primary_k=PRIMARY_K, arms=list(ARMS),
                      published_candidates=list(PUB_CAND), added=list(ADDED),
                      references=list(PUB_REF), guard_threshold_published=THR_PUB,
                      guard_threshold_own_p20=OWN_THR,
                      no_cell_is_adoptable=True, no_comparison_to_published_figures=True),
       "gates": dict(A=not failA, B=not failB, C=not failC, D=gateD, E=True, failures=FAILS[:40],
                     passed=not FAILS)}
if FAILS:
    print("\nGATES FAILED, no ranking figure is reported:", flush=True)
    for f in FAILS[:20]:
        print("  " + f, flush=True)
    Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, default=float))
    sys.exit(1)
print("GATES ALL PASSED\n", flush=True)

# ---------------------------------------------------------------------------------------------
OUT["sweep"] = {}
for (arm, K, rule, nm), v in RES.items():
    rec = {k: val for k, val in v.items() if not k.startswith("_")}
    rec["guard3_published"] = bool(v["size3"] <= 25.0 and v["prec3"] >= THR_PUB[nm])
    rec["guard3_own_p20"] = bool(v["size3"] <= 25.0 and v["prec3"] >= OWN_THR[arm][nm])
    OUT["sweep"]["%s|K%d|%s|%s" % (arm, K, rule, nm)] = rec


def get(arm, K, rule, nm, field="s3"):
    return RES[(arm, K, rule, nm)][field]


# ---- printed view: every rule at K=120, depth 3, both arms, CV and the clean 37 ----
for nm in ("cv", "clean"):
    print("=" * 112, flush=True)
    print("%s  n=%d  K=%d  depth 3   (reach is identical across rules by GATE B)"
          % (nm, RES[(ARMS[0], PRIMARY_K, "sum", nm)]["n"], PRIMARY_K), flush=True)
    print("  %-12s" % "rule" + "".join("%-16s" % a for a in ARMS), flush=True)
    for rule in ALL_RULES:
        row = "  %-12s" % rule
        for arm in ARMS:
            row += "%.4f%-10s" % (get(arm, PRIMARY_K, rule, nm),
                                  "*" if OUT["sweep"]["%s|K%d|%s|%s"
                                                      % (arm, PRIMARY_K, rule, nm)]["guard3_published"]
                                  else "")
        tag = ""
        if rule == "sum":
            tag = "  <- the shipped rule"
        elif rule in ADDED:
            tag = "  <- added by Phase 413"
        elif rule in PUB_REF:
            tag = "  <- reference, not adoptable"
        print(row + tag, flush=True)
    print("  %-12s" % "POOL REACH" + "".join("%.4f%-10s" % (get(a, PRIMARY_K, "sum", nm, "reach"), "")
                                             for a in ARMS), flush=True)

# ---------------------------------------------------------------------------------------------
# verdicts
V = {}
best_sum_cv = max(get(a, PRIMARY_K, "sum", "cv") for a in ARMS)

v1 = {}
for arm in ARMS:
    base = get(arm, PRIMARY_K, "sum", "cv")
    gains = sorted(((get(arm, PRIMARY_K, rl, "cv") - base, rl) for rl in PUB_CAND), reverse=True)
    v1[arm] = dict(base=base, best_rule=gains[0][1], best_gain=gains[0][0],
                   n_clearing_bar=sum(1 for g, _ in gains if g >= BAR))
V["V1_no_published_rule_converts"] = dict(
    per_arm=v1, bar=BAR,
    best_gain_any_arm=max(d["best_gain"] for d in v1.values()),
    verdict_held=all(d["n_clearing_bar"] == 0 for d in v1.values()))

v2 = {}
for arm in ARMS:
    reach = get(arm, PRIMARY_K, "sum", "cv", "reach")
    base = get(arm, PRIMARY_K, "sum", "cv")
    bestlf = max(get(arm, PRIMARY_K, rl, "cv") for rl in LABEL_FREE)
    gap = reach - base
    v2[arm] = dict(reach=reach, sum_s3=base, best_label_free=bestlf, gap=gap,
                   fraction_closed=((bestlf - base) / gap if gap > 0 else 0.0))
V["V2_oracle_gap_stays_open"] = dict(
    per_arm=v2, threshold=0.25,
    max_fraction_closed=max(d["fraction_closed"] for d in v2.values()),
    verdict_held=all(d["fraction_closed"] < 0.25 for d in v2.values()))

v3 = {}
for arm in ARMS:
    if arm[0] != "T":
        continue
    base = get(arm, PRIMARY_K, "sum", "cv")
    v3[arm] = dict(sum_s3=base, cross_sum=get(arm, PRIMARY_K, "cross_sum", "cv"),
                   cross_mean=get(arm, PRIMARY_K, "cross_mean", "cv"),
                   geo_sum=get(arm, PRIMARY_K, "geo_sum", "cv"),
                   d_cross_sum=get(arm, PRIMARY_K, "cross_sum", "cv") - base,
                   partner_sum_s3=get(PARTNER[arm], PRIMARY_K, "sum", "cv"))
V["V3_cross_arm_helps_but_misses_bar"] = dict(
    per_arm=v3, bar=BAR,
    verdict_held=all(0.0 < d["d_cross_sum"] < BAR for d in v3.values()))

v4 = {}
for arm in ARMS:
    v4[arm] = get(arm, PRIMARY_K, "sum", "cv", "reach") - get(arm, PRIMARY_K, "sum", "cv")
V["V4_extra_coverage_is_low_ranked"] = dict(
    gap_per_arm=v4,
    mean_T=float(np.mean([v for a, v in v4.items() if a[0] == "T"])),
    mean_F=float(np.mean([v for a, v in v4.items() if a[0] == "F"])),
    verdict_held=bool(np.mean([v for a, v in v4.items() if a[0] == "T"])
                      > np.mean([v for a, v in v4.items() if a[0] == "F"])))

# the decision rule of section 5
cells = []
for arm in ARMS:
    for rl in LABEL_FREE:
        s = get(arm, PRIMARY_K, rl, "cv")
        cells.append(dict(cell="%s|K%d|%s" % (arm, PRIMARY_K, rl), s3=s, gain=s - best_sum_cv,
                          guard=OUT["sweep"]["%s|K%d|%s|cv" % (arm, PRIMARY_K, rl)]["guard3_published"]))
cells.sort(key=lambda c: -c["s3"])
V["decision_rule"] = dict(best_sum_cv=best_sum_cv, bar=BAR, top10=cells[:10],
                          n_clearing=sum(1 for c in cells if c["gain"] >= BAR),
                          reopens=bool(any(c["gain"] >= BAR for c in cells)))
OUT["verdicts"] = V

print("=" * 112, flush=True)
for k, v in V.items():
    if k == "decision_rule":
        continue
    print("%-38s %s" % (k, "HELD" if v["verdict_held"] else "REFUTED"), flush=True)
    print("    " + json.dumps({a: b for a, b in v.items() if a != "verdict_held"},
                              default=lambda o: round(float(o), 4))[:600], flush=True)
dr = V["decision_rule"]
print("\nsection 5 decision rule: best sum-rule CV cell %.4f | %d label-free cells clear +%.2f -> %s"
      % (dr["best_sum_cv"], dr["n_clearing"], BAR, "REOPENS" if dr["reopens"] else "CLOSED"),
      flush=True)
for c in dr["top10"][:5]:
    print("    %-26s s3 %.4f  gain %+.4f  guard %s" % (c["cell"], c["s3"], c["gain"], c["guard"]),
          flush=True)

Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote", sys.argv[3], flush=True)
