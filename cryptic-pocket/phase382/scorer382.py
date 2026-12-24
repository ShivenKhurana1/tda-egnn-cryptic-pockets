#!/usr/bin/env python3
"""Phase 382: the learned pocket-level scorer pre-registered in prereg382.md.

No EGNN is retrained and no grouping changes. For each geometry the Phase 327 code produces exactly the
pockets it always does; this script learns, from 27 label-free pocket features, a score that re-orders
them, and asks whether anything learnable closes the rank-1 gap Phase 381 measured.

Training data is the 760 CV chains (held-out Phase 322b predictions, so out-of-fold w.r.t. the EGNN).
Within-CV estimates are GroupKFold(5) by chain; the once-report refits on all 760 and applies the model
unchanged to the evaluation populations.

usage: scorer382.py <p327_records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, summarise, G                      # noqa: E402
from homflags import load_flags, make_lookup, describe                   # noqa: E402

GEOMS = {"grow_K30_d12_m3": ("grow", 30, 12.0, 3),
         "grow_K30_d6_m2":  ("grow", 30, 6.0, 2),
         "grow_K60_d6_m2":  ("grow", 60, 6.0, 2)}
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
ADOPTED_GEOM, PUB_DEPTH = "grow_K30_d12_m3", 3
DEPTHS = (1, 3, 6, 12)
B, SEED, BAR = 10000, 0, 0.02
FOLDS = 5

FEATS = ("n", "sum", "mean", "max", "min", "median", "std", "top3sum", "top5sum", "top3mean", "sumsq",
         "count_top20", "rg",
         "rank_by_sum", "sum_frac", "max_frac", "n_frac", "n_pockets", "chain_len", "chain_mean_p",
         "chain_p20", "sum_minus_best",
         "burial", "burial_rel", "centre_offset", "dist_nearest", "dist_best")


def features(p, cen, pk):
    """27 label-free features per pocket. Reads only probabilities, coordinates and the pocket sets.

    `y` is never touched; gate G4 enforces that by recomputing on permuted labels."""
    m = len(pk)
    t20 = float(np.sort(p)[-20]) if len(p) >= 20 else float(p.min())
    sums = np.array([float(p[q["idx"]].sum()) for q in pk])
    cents = np.array([q["centre"] for q in pk]) if m else np.zeros((0, 3))
    bur = np.array([float((np.linalg.norm(cen - c, axis=1) <= 10.0).sum()) for c in cents])
    order = np.argsort(-sums, kind="stable")
    rank = np.empty(m, int); rank[order] = np.arange(m)
    gcen = cen.mean(0)
    grg = float(np.sqrt(((cen - gcen) ** 2).sum(1).mean()))
    best_c = cents[order[0]] if m else gcen
    X = np.zeros((m, len(FEATS)), float)
    for i, q in enumerate(pk):
        w = p[q["idx"]]; n = len(q["idx"]); c = cen[q["idx"]]
        big = np.sort(w)
        d_other = [float(np.linalg.norm(cents[i] - cents[j])) for j in range(m) if j != i]
        X[i] = (n, w.sum(), w.mean(), w.max(), w.min(), float(np.median(w)), float(w.std()),
                big[-3:].sum(), big[-5:].sum(), big[-3:].mean(), float((w ** 2).sum()),
                float((w >= t20).sum()), float(np.sqrt(((c - c.mean(0)) ** 2).sum(1).mean())),
                rank[i], sums[i] / max(sums.sum(), 1e-9), w.max() / max(p.max(), 1e-9),
                n / len(p), m, len(p), float(p.mean()), t20, sums[i] - sums.max(),
                bur[i], bur[i] / max(bur.mean(), 1e-9),
                float(np.linalg.norm(cents[i] - gcen)) / max(grg, 1e-9),
                min(d_other) if d_other else 0.0, float(np.linalg.norm(cents[i] - best_c)))
    return X


def hits(r, pk):
    sc = r["cen"][r["y"]].mean(0)
    return np.array([float(np.linalg.norm(q["centre"] - sc)) <= 8.0 for q in pk], float)


# ---------------------------------------------------------------- populations
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
POP = {"cv": G["cv"], "strict114": G["strict"],
       "strict_clean": [r for r in G["strict"] if not LK[r["source"]](r["key"])],
       "testother166": G["test other"],
       "testother_clean": [r for r in G["test other"] if not LK[r["source"]](r["key"])]}
BASE = {"cv": "cv", "strict114": "strict", "strict_clean": "strict",
        "testother166": "test other", "testother_clean": "test other"}
_ID = {p: {id(r) for r in POP[p]} for p in POP}
SEL = {p: [i for i, r in enumerate(G[BASE[p]]) if id(r) in _ID[p]] for p in POP}
RNG = np.random.default_rng(SEED)
IDX = {p: RNG.integers(0, len(POP[p]), (B, len(POP[p]))) for p in POP}
BOOT = tuple(p for p in POP if p != "cv")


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


def at_depth(JS, k):
    n = len(JS)
    hit = np.array([any(j["dcc"] <= 8.0 for j in J[:k]) for J in JS])
    sn = sum(sum(j["n"] for j in J[:k]) for J in JS)
    ss = sum(sum(j["n_site"] for j in J[:k]) for J in JS)
    return dict(n=n, success=float(hit.mean()),
                success6=float(np.mean([any(j["dcc"] <= 6.0 for j in J[:k]) for J in JS])),
                overlap=float(np.mean([any(j["overlap"] for j in J[:k]) for J in JS])),
                size=float(np.mean([np.mean([j["n"] for j in J[:k]]) if J else 0.0 for J in JS])),
                precision=ss / max(sn, 1), shown=sn / n, _hit=hit)


def reach(JS):
    rd = np.array([any(j["dcc"] <= 8.0 for j in J) for J in JS])
    return dict(reach_dcc=float(rd.mean()), n_pockets=float(np.mean([len(J) for J in JS])), _reach=rd)


def rank_by(Jset, s):
    return [Jset[i] for i in np.argsort(-np.asarray(s), kind="stable")]


# ---------------------------------------------------------------- per-geometry data
DATA = {}
for gname, cfg in GEOMS.items():
    d = {}
    for g in ("cv", "strict", "test other"):
        PK = [pockets(r["p"], r["cen"], *cfg) for r in G[g]]
        JJ = [judge(r, pk) for r, pk in zip(G[g], PK)]
        d[g] = dict(pk=PK,
                    X=[features(r["p"], r["cen"], pk) for r, pk in zip(G[g], PK)],
                    y=[hits(r, pk) for r, pk in zip(G[g], PK)],
                    J=JJ,
                    s_sum=[np.array([q["score"] for q in pk]) for pk in PK],
                    dcc=[np.array([j["dcc"] for j in J1]) for J1 in JJ])
    DATA[gname] = d
    print("built features for %s: cv pockets %d" % (gname, sum(len(x) for x in d["cv"]["X"])))

OUT = {"config": dict(geometries={k: list(v) for k, v in GEOMS.items()}, features=list(FEATS),
                      depths=list(DEPTHS), folds=FOLDS, bootstrap=B, seed=SEED, adopt_bar=BAR,
                      adopted=[ADOPTED_GEOM, "sum", PUB_DEPTH],
                      note="cv uses out-of-fold predictions; other populations use a model refit on all 760 cv chains"),
       "n": {p: len(POP[p]) for p in POP}, "guard_threshold": {p: float(THR[p]) for p in POP}}

# ---------------------------------------------------------------- gates
fails = []
g1 = {p: len(POP[p]) for p in ("cv", "testother166", "strict114")}
if g1 != {"cv": 760, "testother166": 166, "strict114": 114}:
    fails.append("G1 %s" % g1)
print("\nG1 chain counts", g1, "PASSED" if not fails else "FAILED")

G2PUB = {"grow_K30_d12_m3": (0.6947, 0.6216), "grow_K30_d6_m2": (0.6263, 0.5946),
         "grow_K60_d6_m2": (0.6092, 0.5676)}
g2 = {}
for gname, (pcv, pcl) in G2PUB.items():
    got = []
    for p, want in (("cv", pcv), ("strict_clean", pcl)):
        JS = [rank_by(DATA[gname][BASE[p]]["J"][i], DATA[gname][BASE[p]]["s_sum"][i]) for i in SEL[p]]
        v = at_depth(JS, PUB_DEPTH)["success"]
        got.append(v)
        if abs(v - want) > 1e-3:
            fails.append("G2 %s %s %.4f vs %.4f" % (gname, p, v, want))
    g2[gname] = got
    print("G2 %-16s cv %.4f/%.4f  strict_clean %.4f/%.4f  %s"
          % (gname, got[0], pcv, got[1], pcl, "ok" if abs(got[0] - pcv) <= 1e-3 and abs(got[1] - pcl) <= 1e-3 else "MISMATCH"))

# G4: features must not read the labels
perm = np.random.default_rng(382)
g4bad = 0
for gname in GEOMS:
    for g in ("cv", "strict", "test other"):
        for i, (r, pk) in enumerate(zip(G[g], DATA[gname][g]["pk"])):
            if i % 97:                      # every 97th chain, all three geometries: 33 chains per group
                continue
            yp = r["y"][perm.permutation(len(r["y"]))]
            r2 = dict(r); r2["y"] = yp
            if not np.array_equal(features(r2["p"], r2["cen"], pk), DATA[gname][g]["X"][i]):
                g4bad += 1
print("G4 features bit-identical under permuted labels: %s (%d mismatches)"
      % ("ok" if not g4bad else "MISMATCH", g4bad))
if g4bad:
    fails.append("G4 %d feature mismatches under permuted labels" % g4bad)

# ---------------------------------------------------------------- fit
def fit_predict(gname):
    """Out-of-fold predictions on CV, plus models refit on all 760 CV chains."""
    d = DATA[gname]["cv"]
    nch = len(d["X"])
    gi = np.concatenate([[i] * len(d["X"][i]) for i in range(nch)])
    X = np.vstack(d["X"]); y = np.concatenate(d["y"])
    oof = {k: np.zeros(len(y)) for k in ("logreg", "hgb", "shuffled")}
    folds = np.full(nch, -1, int)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=FOLDS).split(X, y, groups=gi)):
        folds[np.unique(gi[te])] = f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        lr = LogisticRegression(penalty="l2", C=1.0, max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
        oof["logreg"][te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
        hb = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                            min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        oof["hgb"][te] = hb.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        ysh = np.random.default_rng(1000 + f).permutation(y[tr])
        hs = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                            min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        oof["shuffled"][te] = hs.fit(X[tr], ysh).predict_proba(X[te])[:, 1]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    full = {"logreg": (LogisticRegression(penalty="l2", C=1.0, max_iter=2000).fit((X - mu) / sd, y), mu, sd),
            "hgb": (HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                                   min_samples_leaf=20, l2_regularization=1.0,
                                                   random_state=0).fit(X, y), None, None)}
    cut = np.cumsum([0] + [len(x) for x in d["X"]])
    oofc = {k: [v[cut[i]:cut[i + 1]] for i in range(nch)] for k, v in oof.items()}
    return oofc, full, folds, (X, y, gi)


SC = {}
for gname in GEOMS:
    oofc, full, folds, (X, y, gi) = fit_predict(gname)
    if (folds < 0).any():
        fails.append("G5 %s unassigned chains" % gname)
    SC[gname] = dict(oof=oofc, full=full, folds=folds)
    print("fitted %s: %d pockets, hit rate %.3f, folds %s"
          % (gname, len(y), y.mean(), np.bincount(folds).tolist()))
print("G5 every cv chain in exactly one held-out fold: %s"
      % ("ok" if not any(f.startswith("G5") for f in fails) else "MISMATCH"))

# ---------------------------------------------------------------- score every population
SCORERS = ("sum", "logreg", "hgb", "shuffled", "oracle_dcc")
OUT["sweep"] = {}
AD = None
for p in POP:
    OUT["sweep"][p] = {}
    for gname in GEOMS:
        d = DATA[gname][BASE[p]]
        for sc in SCORERS:
            if sc == "sum":
                S = [d["s_sum"][i] for i in SEL[p]]
            elif sc == "oracle_dcc":
                S = [-d["dcc"][i] for i in SEL[p]]
            elif p == "cv":
                S = [SC[gname]["oof"][sc][i] for i in SEL[p]]
            elif sc == "shuffled":
                continue                    # control is defined within CV only
            else:
                mdl, mu, sd = SC[gname]["full"][sc]
                Z = np.vstack([d["X"][i] for i in SEL[p]])
                PR = mdl.predict_proba((Z - mu) / sd if mu is not None else Z)[:, 1]
                cu = np.cumsum([0] + [len(d["X"][i]) for i in SEL[p]])
                S = [PR[cu[j]:cu[j + 1]] for j in range(len(SEL[p]))]
            JS = [rank_by(d["J"][i], s) for i, s in zip(SEL[p], S)]
            rec = {k: v for k, v in reach(JS).items() if not k.startswith("_")}
            key = "%s|%s" % (gname, sc)
            OUT["sweep"][p][key] = {"pool": rec}
            for k in DEPTHS:
                a = at_depth(JS, k)
                r = {kk: v for kk, v in a.items() if not kk.startswith("_")}
                r["guard"] = bool(a["size"] <= 25.0 and a["precision"] >= THR[p])
                if p in BOOT:
                    r["success_ci"] = ci(a["_hit"], p)
                OUT["sweep"][p][key]["k%d" % k] = r
                if (gname, sc, k) == (ADOPTED_GEOM, "sum", PUB_DEPTH):
                    OUT["sweep"][p][key]["k%d" % k]["_is_adopted"] = True
                    if p in BOOT:
                        AD = AD or {}
                        AD[p] = a["_hit"]
# paired differences against the adopted cell. The ranking does not depend on the depth, so the scores and
# the ranked judgements are computed once per (population, cell) and reused across depths.
def score_vectors(p, gname, sc):
    d = DATA[gname][BASE[p]]
    if sc == "sum":
        return [d["s_sum"][i] for i in SEL[p]]
    if sc == "oracle_dcc":
        return [-d["dcc"][i] for i in SEL[p]]
    mdl, mu, sd = SC[gname]["full"][sc]
    Z = np.vstack([d["X"][i] for i in SEL[p]])
    P = mdl.predict_proba((Z - mu) / sd if mu is not None else Z)[:, 1]
    cut = np.cumsum([0] + [len(d["X"][i]) for i in SEL[p]])
    return [P[cut[j]:cut[j + 1]] for j in range(len(SEL[p]))]


for p in BOOT:
    HITS = {}
    for key in OUT["sweep"][p]:
        gname, sc = key.split("|")
        JS = [rank_by(DATA[gname][BASE[p]]["J"][i], s)
              for i, s in zip(SEL[p], score_vectors(p, gname, sc))]
        HITS[key] = {k: at_depth(JS, k)["_hit"] for k in DEPTHS}
    for key, rec in OUT["sweep"][p].items():
        gname, sc = key.split("|")
        for k in DEPTHS:
            rec["k%d" % k]["vs_adopted"] = paired(HITS[key][k], AD[p], p)
            # prereg sections 6 V1/V2 compare a learned scorer with `sum` at the SAME geometry and depth:
            # that isolates the scorer. `vs_adopted` instead mixes in the geometry and depth change.
            rec["k%d" % k]["vs_sum_same_geom"] = paired(HITS[key][k], HITS["%s|sum" % gname][k], p)

# G3 / G6
for gname in GEOMS:
    for p in POP:
        ref = OUT["sweep"][p]["%s|sum" % gname]["pool"]["reach_dcc"]
        for sc in SCORERS:
            key = "%s|%s" % (gname, sc)
            if key not in OUT["sweep"][p]:
                continue
            if abs(OUT["sweep"][p][key]["pool"]["reach_dcc"] - ref) > 1e-12:
                fails.append("G3 %s %s %s pool moved" % (gname, p, sc))
        o1 = OUT["sweep"][p]["%s|oracle_dcc" % gname]["k1"]["success"]
        if abs(o1 - ref) > 1e-12:
            fails.append("G6 %s %s oracle@1 %.6f vs reach %.6f" % (gname, p, o1, ref))
print("G3 pool invariance across scorers: %s" % ("ok" if not any(f.startswith("G3") for f in fails) else "MISMATCH"))
print("G6 oracle@1 == pool reach: %s" % ("ok" if not any(f.startswith("G6") for f in fails) else "MISMATCH"))

OUT["gates"] = dict(G1=g1, G2=g2, G4_mismatches=g4bad, failures=fails, passed=not fails)
if fails:
    print("\nGATES FAILED, no scorer figure is reported:")
    for f in fails:
        print("  " + f)
    json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
    sys.exit(1)
print("\nall hard gates passed\n")

# ---------------------------------------------------------------- printed views
for p in ("cv", "strict_clean", "testother_clean"):
    print("=" * 118)
    print("%s  n=%d  guard: size <= 25 and precision >= %.4f   (* = guard-passing)%s"
          % (p, len(POP[p]), THR[p], "   [out-of-fold]" if p == "cv" else "   [model refit on all 760 cv]"))
    print("  %-16s %-10s %8s %8s %8s %8s %8s %7s" % ("geometry", "scorer", "succ@1", "succ@3", "succ@6", "succ@12", "shown@3", "reach"))
    for gname in GEOMS:
        for sc in SCORERS:
            key = "%s|%s" % (gname, sc)
            if key not in OUT["sweep"][p]:
                continue
            r = OUT["sweep"][p][key]
            print("  %-16s %-10s %8.4f %8.4f %8.4f %8.4f %7.1f%s %7.4f"
                  % (gname, sc, r["k1"]["success"], r["k3"]["success"], r["k6"]["success"],
                     r["k12"]["success"], r["k3"]["shown"], "*" if r["k3"]["guard"] else " ",
                     r["pool"]["reach_dcc"]))

# ---------------------------------------------------------------- verdicts
cv = OUT["sweep"]["cv"]
# learned minus `sum` at the same geometry and depth, out-of-fold: the quantity V1/V2 are about.
OUT["same_geom_gain_cv"] = {
    "%s|k%d|%s" % (g, k, sc): cv["%s|%s" % (g, sc)]["k%d" % k]["success"] - cv["%s|sum" % g]["k%d" % k]["success"]
    for g in GEOMS for k in DEPTHS for sc in ("logreg", "hgb")}
ad = cv["%s|sum" % ADOPTED_GEOM]["k%d" % PUB_DEPTH]["success"]
ad1 = cv["%s|sum" % ADOPTED_GEOM]["k1"]["success"]
learn = ("logreg", "hgb")
def gain(g, sc, k):
    return cv["%s|%s" % (g, sc)]["k%d" % k]["success"] - cv["%s|sum" % g]["k%d" % k]["success"]


# V1/V2: the largest same-geometry, same-depth gain a learned scorer makes, among guard-passing cells.
best3 = max(((g, s, k) for g in GEOMS for s in learn for k in DEPTHS
             if cv["%s|%s" % (g, s)]["k%d" % k]["guard"]), key=lambda t: gain(*t))
best1 = max(((g, s, 1) for g in GEOMS for s in learn if cv["%s|%s" % (g, s)]["k1"]["guard"]),
            key=lambda t: gain(*t))
hg = "grow_K60_d6_m2"
gap1 = cv["%s|sum" % hg]["pool"]["reach_dcc"] - cv["%s|sum" % hg]["k1"]["success"]
cl1 = max(cv["%s|%s" % (hg, s)]["k1"]["success"] for s in learn) - cv["%s|sum" % hg]["k1"]["success"]
shuf = {g: cv["%s|shuffled" % g]["k%d" % PUB_DEPTH]["success"] for g in GEOMS}
sumk3 = {g: cv["%s|sum" % g]["k%d" % PUB_DEPTH]["success"] for g in GEOMS}
selkey = "%s|%s" % (best3[0], best3[1])
V = dict(
    learned_beats_sum_at3=dict(
        best="%s|%s|k%d" % best3, gain_vs_sum_same_geom=gain(*best3),
        cv=cv["%s|%s" % (best3[0], best3[1])]["k%d" % best3[2]]["success"],
        sum_same_cell=cv["%s|sum" % best3[0]]["k%d" % best3[2]]["success"],
        also_vs_adopted_cell=cv["%s|%s" % (best3[0], best3[1])]["k%d" % best3[2]]["success"] - ad,
        verdict=bool(gain(*best3) >= BAR)),
    learned_beats_sum_at1=dict(
        best="%s|%s|k1" % best1[:2], gain_vs_sum_same_geom=gain(*best1),
        cv=cv["%s|%s" % (best1[0], best1[1])]["k1"]["success"],
        sum_same_cell=cv["%s|sum" % best1[0]]["k1"]["success"],
        adopted_cell_at1=ad1,
        reaches_adopted_level=bool(cv["%s|%s" % (best1[0], best1[1])]["k1"]["success"] >= ad1),
        verdict=bool(gain(*best1) >= BAR)),
    closes_rank1_gap=dict(geometry=hg, gap=gap1, closed=cl1,
                          frac=(cl1 / gap1 if gap1 > 1e-9 else 0.0),
                          verdict=bool(gap1 > 1e-9 and cl1 / gap1 >= 0.25)),
    shuffled_control_clean=dict(shuffled=shuf, sum=sumk3,
                                verdict=bool(all(shuf[g] <= sumk3[g] + 0.01 for g in GEOMS))),
    survives_on_testother_clean=dict(
        cell="%s|k%d" % (selkey, best3[2]),
        note="paired against `sum` at the same geometry and depth, so the geometry change is not counted",
        diff=OUT["sweep"]["testother_clean"][selkey]["k%d" % best3[2]]["vs_sum_same_geom"],
        verdict=bool(OUT["sweep"]["testother_clean"][selkey]["k%d" % best3[2]]["vs_sum_same_geom"]["lo"] > 0)),
)
OUT["verdicts"] = V
print("=" * 118)
print("pre-registered verdicts; adopted cell %s|sum k%d: CV succ@3 %.4f, succ@1 %.4f"
      % (ADOPTED_GEOM, PUB_DEPTH, ad, ad1))
for k, v in V.items():
    print("  %-30s %s" % (k, json.dumps({a: b for a, b in v.items() if a != "verdict"})))
    print("  %-30s -> %s" % ("", "YES" if v["verdict"] else "no"))

# feature importances of the full-fit logreg, for the write-up
mdl, mu, sd = SC[hg]["full"]["logreg"]
co = sorted(zip(FEATS, mdl.coef_[0]), key=lambda t: -abs(t[1]))
OUT["logreg_coefs_%s" % hg] = {a: float(b) for a, b in co}
print("\nlogreg standardised coefficients at %s (largest 10):" % hg)
for a, b in co[:10]:
    print("  %-16s %+.3f" % (a, b))

json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
print("\nwrote", sys.argv[2])
