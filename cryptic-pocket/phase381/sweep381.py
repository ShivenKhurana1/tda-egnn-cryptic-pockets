#!/usr/bin/env python3
"""Phase 381: the pocket-ranking sweep pre-registered in prereg381.md.

No model is run, no grouping is changed. For each geometry the Phase 327 code produces exactly the same
set of pockets it always did; this script only re-ORDERS them, by each of 16 label-free rules plus two
references (P2Rank's own residue scores, and an oracle on the true distance).

Phase 380 showed the pool holds hits the top of the list never shows: at `grow_K60_d6_m2`, guard-passing,
CV pool reach is 0.875 against success@3 0.609. The ranking rule has been summed residue probability
since Phase 327 and has never been varied.

usage: sweep381.py <p327_records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
# pockets327.py is a script: it reads the records pickle from sys.argv[1] at import, which is the file this
# script is given, so the import both loads the Phase 327 code and builds its groups.
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, summarise, G                      # noqa: E402
from homflags import load_flags, make_lookup, describe                   # noqa: E402

# (method, K, d, min_size) -> name, from Phase 380
GEOMS = {"grow_K30_d12_m3": ("grow", 30, 12.0, 3),     # adopted since Phase 327
         "grow_K30_d12_m2": ("grow", 30, 12.0, 2),     # Phase 380 candidate B
         "grow_K30_d6_m2":  ("grow", 30, 6.0, 2),      # Phase 380 candidate A
         "grow_K60_d6_m2":  ("grow", 60, 6.0, 2)}      # largest guard-passing headroom
# Phase 409: optional high-K override. Unset, the published grid above and every published number
# are unchanged; set, the named cells are ADDED to the published grid, which the scripts own gates need.
# Format: "name=method,K,d,min_size;name2=..."  e.g. "grow_K120_d12_m3=grow,120,12.0,3"
import os as _os
_ov = _os.environ.get("P409_GEOMS")
if _ov:
    _g = dict(GEOMS)          # union, not replacement: the scripts' own gates name published cells
    for _spec in [s for s in _ov.split(";") if s.strip()]:
        _nm, _rest = _spec.split("=", 1)
        _m, _K, _d, _ms = _rest.split(",")
        _g[_nm.strip()] = (_m.strip(), int(_K), float(_d), int(_ms))
    GEOMS = _g
    print("P409_GEOMS override active: " + " ".join(sorted(GEOMS)), flush=True)
ADOPTED_GEOM, ADOPTED_RULE, PUB_DEPTH = "grow_K30_d12_m3", "sum", 3
DEPTHS = (1, 3, 6, 12)
B, SEED = 10000, 0
BAR = 0.02                      # the project's adopt bar
BUDGET = 26.7                   # the adopted cell's CV output budget, residues shown (V5)


# ---------------------------------------------------------------- the ranking rules
def _rg(c):
    """Radius of gyration of a pocket's residue centroids."""
    return float(np.sqrt(((c - c.mean(0)) ** 2).sum(1).mean()))


def _nlarge(w, m):
    return np.sort(w)[-m:] if len(w) > m else w


def make_rules():
    """score(w, n, c, q, r, t20) -> float; pockets are ordered by descending score.

    Ties keep the order `pockets()` produced, which is descending summed probability, so a rule with many
    ties degrades to the adopted rule rather than to an arbitrary order."""
    R = {}
    R["sum"] = lambda w, n, c, q, r, t: w.sum()
    R["mean"] = lambda w, n, c, q, r, t: w.mean()
    R["max"] = lambda w, n, c, q, r, t: w.max()
    R["median"] = lambda w, n, c, q, r, t: float(np.median(w))
    for a in (0.25, 0.50, 0.75):
        R["sum_n%03d" % (a * 100)] = (lambda a: lambda w, n, c, q, r, t: w.sum() / n ** a)(a)
    R["top3sum"] = lambda w, n, c, q, r, t: _nlarge(w, 3).sum()
    R["top5sum"] = lambda w, n, c, q, r, t: _nlarge(w, 5).sum()
    R["top3mean"] = lambda w, n, c, q, r, t: _nlarge(w, 3).mean()
    R["sumsq"] = lambda w, n, c, q, r, t: float((w ** 2).sum())
    R["count_top20"] = lambda w, n, c, q, r, t: float((w >= t).sum())
    R["rg"] = lambda w, n, c, q, r, t: -_rg(c)
    R["sum_rg"] = lambda w, n, c, q, r, t: w.sum() / (1.0 + _rg(c))
    # burial: how many of the chain's residues sit within 10 A of the pocket centre. (prereg section 1
    # wrote "mean count"; there is one centre per pocket, so it is that single count.)
    R["burial"] = lambda w, n, c, q, r, t: float((np.linalg.norm(r["cen"] - q["centre"], axis=1) <= 10.0).sum())
    R["sum_burial"] = lambda w, n, c, q, r, t: w.sum() * float(
        (np.linalg.norm(r["cen"] - q["centre"], axis=1) <= 10.0).sum()) / 100.0
    return R


RULES = make_rules()
CAND = tuple(RULES)                                     # label-free, adoptable
# references, explicitly not adoptable (prereg section 1)
RULES["p2r_sum"] = lambda w, n, c, q, r, t: float(r["p2r"][q["idx"]].sum())
RULES["oracle_dcc"] = lambda w, n, c, q, r, t: -float(np.linalg.norm(q["centre"] - r["cen"][r["y"]].mean(0)))
ALL_RULES = tuple(RULES)
print("rules: %d label-free candidates + %d references" % (len(CAND), len(ALL_RULES) - len(CAND)))


def reorder(pk, rule, r, t20):
    f = RULES[rule]
    return sorted(pk, key=lambda q: -f(r["p"][q["idx"]], len(q["idx"]), r["cen"][q["idx"]], q, r, t20))


# ---------------------------------------------------------------- populations
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}


def clean(r):
    return not LK[r["source"]](r["key"])


POP = {"cv": G["cv"], "strict114": G["strict"], "strict_clean": [r for r in G["strict"] if clean(r)],
       "testother166": G["test other"], "testother_clean": [r for r in G["test other"] if clean(r)]}
BASE = {"cv": "cv", "strict114": "strict", "strict_clean": "strict",
        "testother166": "test other", "testother_clean": "test other"}
_ID = {p: {id(r) for r in POP[p]} for p in POP}
SEL = {p: [i for i, r in enumerate(G[BASE[p]]) if id(r) in _ID[p]] for p in POP}

RNG = np.random.default_rng(SEED)
IDX = {p: RNG.integers(0, len(POP[p]), (B, len(POP[p]))) for p in POP}
BOOT = tuple(p for p in POP if p != "cv")               # CV is the selection instrument only


def ci(v, p):
    m = np.asarray(v, float)[IDX[p]].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(a, b, p):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = d[IDX[p]].mean(1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)))


def p20(rows):
    return sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in rows) / (20 * len(rows))


THR = {p: 0.8 * p20(POP[p]) for p in POP}


# ---------------------------------------------------------------- scoring
def at_depth(JS, k):
    n = len(JS)
    hit = np.array([any(j["dcc"] <= 8.0 for j in J[:k]) for J in JS])
    hit6 = np.array([any(j["dcc"] <= 6.0 for j in J[:k]) for J in JS])
    ov = np.array([any(j["overlap"] for j in J[:k]) for J in JS])
    cls = np.where(hit, "hit", np.where(ov, "near", "far"))
    sn = sum(sum(j["n"] for j in J[:k]) for J in JS)
    ss = sum(sum(j["n_site"] for j in J[:k]) for J in JS)
    return dict(n=n, success=float(hit.mean()), success6=float(hit6.mean()), overlap=float(ov.mean()),
                hit=int((cls == "hit").sum()), near=int((cls == "near").sum()), far=int((cls == "far").sum()),
                size=float(np.mean([np.mean([j["n"] for j in J[:k]]) if J else 0.0 for J in JS])),
                precision=ss / max(sn, 1), shown=sn / n,
                n_shown_pockets=float(np.mean([min(len(J), k) for J in JS])), _hit=hit)


def pool(JS):
    rd = np.array([any(j["dcc"] <= 8.0 for j in J) for J in JS])
    ro = np.array([any(j["overlap"] for j in J) for J in JS])
    return dict(reach_dcc=float(rd.mean()), reach_overlap=float(ro.mean()),
                n_pockets=float(np.mean([len(J) for J in JS])), _reach=rd)


T20 = {g: [float(np.sort(r["p"])[-20]) if len(r["p"]) >= 20 else float(r["p"].min()) for r in G[g]]
       for g in ("cv", "strict", "test other")}

RES = {}            # (geom, rule) -> population -> dict
for gname, cfg in GEOMS.items():
    PK = {g: [pockets(r["p"], r["cen"], *cfg) for r in G[g]] for g in ("cv", "strict", "test other")}
    for rule in ALL_RULES:
        J = {g: [judge(r, reorder(pk, rule, r, t))
                 for r, pk, t in zip(G[g], PK[g], T20[g])] for g in PK}
        per = {}
        for p in POP:
            JS = [J[BASE[p]][i] for i in SEL[p]]
            rec = {"pool": pool(JS)}
            for k in DEPTHS:
                rec["k%d" % k] = at_depth(JS, k)
            per[p] = rec
        RES[(gname, rule)] = per
    del PK
    print("scored geometry %s" % gname)

OUT = {"config": dict(geometries={k: list(v) for k, v in GEOMS.items()}, candidates=list(CAND),
                      references=[r for r in ALL_RULES if r not in CAND], depths=list(DEPTHS),
                      adopted=[ADOPTED_GEOM, ADOPTED_RULE, PUB_DEPTH], bootstrap=B, seed=SEED,
                      adopt_bar=BAR, cv_budget_residues=BUDGET, cv_is_selection_only=True),
       "n": {p: len(POP[p]) for p in POP}, "p20": {p: float(p20(POP[p])) for p in POP},
       "guard_threshold": {p: float(THR[p]) for p in POP}}

# ---------------------------------------------------------------- gates
G2PUB = {"strict114": dict(s1=0.500, s3=0.693, s3_6=0.526, o3=0.851, prec=0.342, size=10.3, shown=26.6),
         "testother166": dict(s1=0.572, s3=0.777, s3_6=0.554, o3=0.867, prec=0.377, size=10.0, shown=26.6)}
G2TOL = {"s1": 5.1e-4, "s3": 5.1e-4, "s3_6": 5.1e-4, "o3": 5.1e-4, "prec": 5.1e-4, "size": 5.1e-2, "shown": 5.1e-2}
G3PUB = {"strict114": (79, 19, 16), "testother166": (129, 15, 22)}
G6PUB = {("grow_K30_d6_m2", 12): dict(strict_clean=0.7027, testother_clean=0.8403),
         ("grow_K30_d12_m2", 6): dict(strict_clean=0.6757, testother_clean=0.8264)}
fails = []
AD = RES[(ADOPTED_GEOM, ADOPTED_RULE)]

g1 = {p: len(POP[p]) for p in ("cv", "testother166", "strict114")}
ok1 = g1 == {"cv": 760, "testother166": 166, "strict114": 114}
print("\nG1 chain counts", g1, "PASSED" if ok1 else "FAILED")
if not ok1:
    fails.append("G1 %s" % g1)

g2 = {}
for p, pub in G2PUB.items():
    m = summarise([judge(r, pockets(r["p"], r["cen"], *GEOMS[ADOPTED_GEOM])) for r in POP[p]], top=PUB_DEPTH)
    g2[p] = {k: float(m[k]) for k in pub}
    bad = {k: (round(float(m[k]), 4), pub[k]) for k in pub if abs(float(m[k]) - pub[k]) > G2TOL[k]}
    print("G2 %-14s %s | %s" % (p, "ok" if not bad else "MISMATCH %s" % bad,
                                "  ".join("%s %.4f/%s" % (k, float(m[k]), pub[k]) for k in pub)))
    if bad:
        fails.append("G2 %s %s" % (p, bad))

g3 = {}
for p, pub in G3PUB.items():
    d = AD[p]["k%d" % PUB_DEPTH]
    g3[p] = (d["hit"], d["near"], d["far"])
    print("G3 %-14s %s vs published %s %s" % (p, g3[p], pub, "ok" if g3[p] == pub else "MISMATCH"))
    if g3[p] != pub:
        fails.append("G3 %s %s vs %s" % (p, g3[p], pub))

# G4: reordering cannot change the pocket set
g4 = {}
for gname in GEOMS:
    for p in POP:
        ref = RES[(gname, ADOPTED_RULE)][p]["pool"]
        for rule in ALL_RULES:
            q = RES[(gname, rule)][p]["pool"]
            same = (abs(q["reach_dcc"] - ref["reach_dcc"]) < 1e-12
                    and abs(q["reach_overlap"] - ref["reach_overlap"]) < 1e-12
                    and abs(q["n_pockets"] - ref["n_pockets"]) < 1e-12)
            if not same:
                fails.append("G4 %s %s %s pool moved" % (gname, p, rule))
            g4["%s|%s" % (gname, p)] = ref["reach_dcc"]
print("G4 pool invariance across all %d rules, %d geometries, %d populations: %s"
      % (len(ALL_RULES), len(GEOMS), len(POP), "ok" if not any(f.startswith("G4") for f in fails) else "MISMATCH"))

# G5: the oracle ranks the closest pocket first, so its success@1 is the reach
g5 = {}
for gname in GEOMS:
    for p in POP:
        o1 = RES[(gname, "oracle_dcc")][p]["k1"]["success"]
        rd = RES[(gname, "oracle_dcc")][p]["pool"]["reach_dcc"]
        g5["%s|%s" % (gname, p)] = [o1, rd]
        if abs(o1 - rd) > 1e-12:
            fails.append("G5 %s %s oracle@1 %.6f vs reach %.6f" % (gname, p, o1, rd))
print("G5 oracle@1 == pool reach everywhere: %s"
      % ("ok" if not any(f.startswith("G5") for f in fails) else "MISMATCH"))

g6 = {}
for (gname, k), pub in G6PUB.items():
    for p, v in pub.items():
        got = RES[(gname, ADOPTED_RULE)][p]["k%d" % k]["success"]
        g6["%s|k%d|%s" % (gname, k, p)] = got
        okk = abs(got - v) <= 1e-3
        print("G6 %-16s k=%-2d %-16s %.4f vs Phase 380 %.4f %s" % (gname, k, p, got, v, "ok" if okk else "MISMATCH"))
        if not okk:
            fails.append("G6 %s k%d %s %.4f vs %.4f" % (gname, k, p, got, v))

OUT["gates"] = dict(G1=g1, G2=g2, G3={k: list(v) for k, v in g3.items()}, G4=g4, G5=g5, G6=g6,
                    failures=fails, passed=not fails)
if fails:
    print("\nGATES FAILED, no ranking figure is reported:")
    for f in fails:
        print("  " + f)
    json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
    sys.exit(1)
print("\nall hard gates passed\n")

# ---------------------------------------------------------------- the sweep
OUT["sweep"] = {}
adbase = {p: AD[p]["k%d" % PUB_DEPTH]["_hit"] for p in POP}
for p in POP:
    OUT["sweep"][p] = {}
    for gname in GEOMS:
        for rule in ALL_RULES:
            key = "%s|%s" % (gname, rule)
            rec = {"pool": {k: v for k, v in RES[(gname, rule)][p]["pool"].items() if not k.startswith("_")}}
            for k in DEPTHS:
                d = RES[(gname, rule)][p]["k%d" % k]
                r = {kk: v for kk, v in d.items() if not kk.startswith("_")}
                r["guard"] = bool(d["size"] <= 25.0 and d["precision"] >= THR[p])
                if p in BOOT:
                    r["success_ci"] = ci(d["_hit"], p)
                    r["vs_adopted"] = paired(d["_hit"], adbase[p], p)
                rec["k%d" % k] = r
            OUT["sweep"][p][key] = rec

# ---- printed view: every rule at every geometry, depth 3, on CV and the clean 37
for p in ("cv", "strict_clean"):
    print("=" * 120)
    print("%s  n=%d  depth 3  guard: size <= 25 and precision >= %.4f   (* = guard-passing)"
          % (p, len(POP[p]), THR[p]))
    print("  %-14s " % "rule" + "".join("%-24s" % g for g in GEOMS))
    for rule in ALL_RULES:
        row = "  %-14s " % rule
        for gname in GEOMS:
            d = OUT["sweep"][p]["%s|%s" % (gname, rule)]["k3"]
            row += "%.3f%s sh%5.1f pr%.2f  " % (d["success"], "*" if d["guard"] else " ", d["shown"], d["precision"])
        print(row + ("   <- ADOPTED RULE" if rule == ADOPTED_RULE else ""))
    print("  %-14s " % "POOL REACH" + "".join("%-24s" % ("%.3f  (%.2f pockets)" % (
        OUT["sweep"][p]["%s|sum" % g]["pool"]["reach_dcc"], OUT["sweep"][p]["%s|sum" % g]["pool"]["n_pockets"]))
        for g in GEOMS))

# ---------------------------------------------------------------- verdicts
cv = OUT["sweep"]["cv"]
ad_cv = cv["%s|%s" % (ADOPTED_GEOM, ADOPTED_RULE)]["k%d" % PUB_DEPTH]["success"]


def guard_cells(pop, rules=CAND, geoms=tuple(GEOMS), depths=DEPTHS, budget=None):
    out = []
    for gname in geoms:
        for rule in rules:
            for k in depths:
                d = OUT["sweep"][pop]["%s|%s" % (gname, rule)]["k%d" % k]
                if d["guard"] and (budget is None or d["shown"] <= budget):
                    out.append((gname, rule, k, d))
    return sorted(out, key=lambda t: -t[3]["success"])


v1 = [t for t in guard_cells("cv", geoms=(ADOPTED_GEOM,), depths=(PUB_DEPTH,)) if t[3]["success"] - ad_cv >= BAR]
v2 = [t for t in guard_cells("cv") if t[3]["success"] - ad_cv >= BAR]
hr_reach = cv["grow_K60_d6_m2|sum"]["pool"]["reach_dcc"]
v3 = [t for t in guard_cells("cv", geoms=("grow_K60_d6_m2",)) if t[3]["success"] >= hr_reach - 0.05]
bestlf = guard_cells("cv")[0] if guard_cells("cv") else None
v4 = None
if bestlf:
    pr = OUT["sweep"]["cv"]["%s|p2r_sum" % bestlf[0]]["k%d" % bestlf[2]]
    v4 = dict(p2r=pr["success"], best_label_free=bestlf[3]["success"], geom=bestlf[0], depth=bestlf[2],
              guard=pr["guard"], verdict=bool(pr["guard"] and pr["success"] - bestlf[3]["success"] >= BAR))
v5 = [t for t in guard_cells("cv", budget=BUDGET) if t[3]["success"] - ad_cv >= BAR]
V = dict(
    drop_in_rule_at_adopted_geometry=dict(
        adopted_cv=ad_cv, n_beating=len(v1),
        best=({"rule": v1[0][1], "cv": v1[0][3]["success"]} if v1 else
              {"rule": guard_cells("cv", geoms=(ADOPTED_GEOM,), depths=(PUB_DEPTH,))[0][1],
               "cv": guard_cells("cv", geoms=(ADOPTED_GEOM,), depths=(PUB_DEPTH,))[0][3]["success"]}),
        verdict=bool(v1)),
    rule_and_geometry_together=dict(
        adopted_cv=ad_cv, n_beating=len(v2),
        best=({"cell": "%s|%s|k%d" % v2[0][:3], "cv": v2[0][3]["success"], "shown": v2[0][3]["shown"]} if v2 else None),
        verdict=bool(v2)),
    headroom_closable_label_free=dict(
        geometry="grow_K60_d6_m2", reach=hr_reach, n_within_005=len(v3),
        best=({"cell": "%s|%s|k%d" % v3[0][:3], "cv": v3[0][3]["success"]} if v3 else
              {"cell": "%s|%s|k%d" % guard_cells("cv", geoms=("grow_K60_d6_m2",))[0][:3],
               "cv": guard_cells("cv", geoms=("grow_K60_d6_m2",))[0][3]["success"]}),
        verdict=bool(v3)),
    p2rank_adds_beyond_the_model=v4,
    gain_survives_equal_output_budget=dict(
        budget=BUDGET, adopted_cv=ad_cv, n_beating=len(v5),
        best=({"cell": "%s|%s|k%d" % v5[0][:3], "cv": v5[0][3]["success"], "shown": v5[0][3]["shown"]} if v5 else None),
        verdict=bool(v5)),
)
OUT["verdicts"] = V
OUT["cv_selection"] = [dict(cell="%s|%s|k%d" % t[:3], success=t[3]["success"], shown=t[3]["shown"],
                            precision=t[3]["precision"]) for t in guard_cells("cv")[:40]]
print("=" * 120)
print("pre-registered verdicts; adopted cell %s|%s k%d: CV %.4f" % (ADOPTED_GEOM, ADOPTED_RULE, PUB_DEPTH, ad_cv))
for k, v in V.items():
    print("  %-36s %s" % (k, json.dumps({a: b for a, b in v.items() if a != "verdict"})))
    print("  %-36s -> %s" % ("", "YES" if v["verdict"] else "no"))

json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
print("\nwrote", sys.argv[2])
