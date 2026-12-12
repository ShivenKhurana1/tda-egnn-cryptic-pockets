#!/usr/bin/env python3
"""Phase 379: the candidate-count and report-depth headroom sweep pre-registered in prereg379.md.

No model is run. The deployed 8-seed probabilities are regrouped into pockets with the Phase 327 code
verbatim, varying only the candidate count K (the K most probable residues) and the report depth k.

The phase exists to measure something the repo has never measured: the ceiling of the candidate POOL.
Phase 335's `hit + near` is a re-centring ceiling, because all three of its classes are defined on the
top 3 pockets, so its `far` class means "not reached by the top 3", not "absent from the pool".

usage: sweep379.py <p327_records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
# pockets327.py is a script: it reads the records pickle from sys.argv[1] at import. That is the file this
# script is given, so the import both loads the Phase 327 code and builds its groups. precheck335.py does
# the same thing for the same reason.
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, summarise, G                      # noqa: E402
from homflags import load_flags, make_lookup, describe                   # noqa: E402

KS = (20, 30, 40, 60, 80, 120)
DEPTHS = (1, 3, 6, 12)
METHOD, D = "grow", 12.0
PUB_K, PUB_DEPTH = 30, 3
B, SEED = 10000, 0

# ---------------------------------------------------------------- populations
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}


def clean(r):
    """Homology-clean per the corrected flag files, never the `clean` field baked into the pickle."""
    return not LK[r["source"]](r["key"])


POP = {"cv": G["cv"], "strict114": G["strict"], "strict_clean": [r for r in G["strict"] if clean(r)],
       "testother166": G["test other"], "testother_clean": [r for r in G["test other"] if clean(r)]}

# ---------------------------------------------------------------- per-chain scoring
def score(rows, K):
    """Every judged pocket for every chain at this candidate count, plus the chain's site size."""
    out = []
    for r in rows:
        pk = pockets(r["p"], r["cen"], METHOD, K, D)
        out.append((r, pk, judge(r, pk)))
    return out


def at_depth(S, k):
    """The Phase 327 metrics and the Phase 335 classes, with only the first k pockets shown."""
    n = len(S)
    hit = np.array([any(j["dcc"] <= 8.0 for j in J[:k]) for _, _, J in S])
    hit6 = np.array([any(j["dcc"] <= 6.0 for j in J[:k]) for _, _, J in S])
    ov = np.array([any(j["overlap"] for j in J[:k]) for _, _, J in S])
    cls = np.where(hit, "hit", np.where(ov, "near", "far"))
    shown_n = sum(sum(j["n"] for j in J[:k]) for _, _, J in S)
    shown_site = sum(sum(j["n_site"] for j in J[:k]) for _, _, J in S)
    size = float(np.mean([np.mean([j["n"] for j in J[:k]]) if J else 0.0 for _, _, J in S]))
    return dict(n=n, success=float(hit.mean()), success6=float(hit6.mean()), overlap=float(ov.mean()),
                hit=int((cls == "hit").sum()), near=int((cls == "near").sum()), far=int((cls == "far").sum()),
                reach_top=float(((cls == "hit") | (cls == "near")).mean()),
                size=size, precision=shown_site / max(shown_n, 1), shown=shown_n / n,
                n_shown_pockets=float(np.mean([min(len(J), k) for _, _, J in S])),
                _hit=hit)


def pool(S):
    """Over every pocket at this K regardless of rank: the ceiling of the candidate pool itself."""
    rd = np.array([any(j["dcc"] <= 8.0 for j in J) for _, _, J in S])
    ro = np.array([any(j["overlap"] for j in J) for _, _, J in S])
    return dict(reach_dcc=float(rd.mean()), reach_overlap=float(ro.mean()),
                n_pockets=float(np.mean([len(J) for _, _, J in S])),
                size_all=float(np.mean([np.mean([j["n"] for j in J]) if J else 0.0 for _, _, J in S])),
                _reach=rd)


def p20(rows):
    """Pooled top-20 residue precision, the guard's reference, exactly as pockets327.py computes it."""
    return sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in rows) / (20 * len(rows))


def ci(v, rng):
    """Nonparametric chain bootstrap of a mean."""
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(a, b, rng):
    """Paired chain bootstrap of a difference: the same chains are scored at every K."""
    d = np.asarray(a, float) - np.asarray(b, float)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)))


# ---------------------------------------------------------------- run
SC = {(p, K): score(POP[p], K) for p in POP for K in KS}
OUT = {"config": dict(method=METHOD, d=D, Ks=list(KS), depths=list(DEPTHS), bootstrap=B, seed=SEED,
                      published=dict(K=PUB_K, depth=PUB_DEPTH)),
       "n": {p: len(POP[p]) for p in POP}, "p20": {p: float(p20(POP[p])) for p in POP},
       "guard_threshold": {p: float(0.8 * p20(POP[p])) for p in POP}, "sweep": {}}

# ---- G1/G2/G3, the reproduction gates fixed in prereg379.md section 5
G2PUB = {"strict114": dict(s1=0.500, s3=0.693, s3_6=0.526, o3=0.851, prec=0.342, size=10.3, shown=26.6),
         "testother166": dict(s1=0.572, s3=0.777, s3_6=0.554, o3=0.867, prec=0.377, size=10.0, shown=26.6)}
# Tolerance is the half-ulp of the precision p327a.log actually printed, not a single number: fmt() writes
# the rates to 3 decimals and `size`/`shown` to 1, so 10.3 is a rounded display of anything in
# [10.25, 10.35). Gating a 1-decimal display at 1e-3, as the first run of this script did, fails on the
# transcription rather than on the instrument.
G2TOL = {"s1": 5.1e-4, "s3": 5.1e-4, "s3_6": 5.1e-4, "o3": 5.1e-4, "prec": 5.1e-4, "size": 5.1e-2, "shown": 5.1e-2}
G3PUB = {"cv": (528, 108, 124), "strict114": (79, 19, 16), "testother166": (129, 15, 22)}
fails = []

g1 = {"cv": len(POP["cv"]), "testother166": len(POP["testother166"]), "strict114": len(POP["strict114"])}
if g1 != {"cv": 760, "testother166": 166, "strict114": 114}:
    fails.append("G1 chain counts %s" % g1)
print("G1 chain counts", g1, "PASSED" if not fails else "FAILED")

g2 = {}
for p, pub in G2PUB.items():
    m = summarise([J for _, _, J in SC[(p, PUB_K)]], top=PUB_DEPTH)
    g2[p] = {k: float(m[k]) for k in pub}
    bad = {k: (round(float(m[k]), 4), pub[k]) for k in pub if abs(float(m[k]) - pub[k]) > G2TOL[k]}
    print("G2 %-14s %s | %s" % (p, "ok" if not bad else "MISMATCH %s" % bad,
                                "  ".join("%s %.4f/%s" % (k, float(m[k]), pub[k]) for k in pub)))
    if bad:
        fails.append("G2 %s %s" % (p, bad))

g3 = {}
for p, pub in G3PUB.items():
    d = at_depth(SC[(p, PUB_K)], PUB_DEPTH)
    g3[p] = (d["hit"], d["near"], d["far"])
    print("G3 %-14s %s vs published %s %s" % (p, g3[p], pub, "ok" if g3[p] == pub else "MISMATCH"))
    if g3[p] != pub:
        fails.append("G3 %s %s vs %s" % (p, g3[p], pub))

OUT["gates"] = dict(G1=g1, G2=g2, G3={k: list(v) for k, v in g3.items()}, failures=fails,
                    passed=not fails)
if fails:
    print("\nGATES FAILED, no sweep figure is reported:")
    for f in fails:
        print("  " + f)
    json.dump(OUT, open(sys.argv[2], "w"), indent=1)
    sys.exit(1)
print("\nall gates passed; the rebuilt instrument is the published one\n")

# ---- the sweep
rng = np.random.default_rng(SEED)
for p in POP:
    thr = 0.8 * p20(POP[p])
    OUT["sweep"][p] = {}
    base = at_depth(SC[(p, PUB_K)], PUB_DEPTH)["_hit"]
    print("=" * 108)
    print("%s  n=%d  guard: size <= 25 and precision >= %.4f" % (p, len(POP[p]), thr))
    print("  K   k   success@8A           succ@6A  overlap  hit/near/far   reach_top  poolreach  pockets  size   prec    guard")
    for K in KS:
        S = SC[(p, K)]
        pl = pool(S)
        OUT["sweep"][p]["K%d" % K] = {"pool": {k: v for k, v in pl.items() if not k.startswith("_")}}
        OUT["sweep"][p]["K%d" % K]["pool"]["reach_dcc_ci"] = ci(pl["_reach"], rng)
        for k in DEPTHS:
            d = at_depth(S, k)
            guard = bool(d["size"] <= 25.0 and d["precision"] >= thr)
            rec = {kk: v for kk, v in d.items() if not kk.startswith("_")}
            rec.update(guard=guard, success_ci=ci(d["_hit"], rng),
                       vs_published=paired(d["_hit"], base, rng))
            OUT["sweep"][p]["K%d" % K]["k%d" % k] = rec
            print("  %3d %3d   %.3f [%.3f, %.3f]   %.3f    %.3f   %3d/%3d/%3d    %.3f      %.3f     %.1f    %5.1f  %.3f  %s"
                  % (K, k, d["success"], rec["success_ci"][0], rec["success_ci"][1], d["success6"], d["overlap"],
                     d["hit"], d["near"], d["far"], d["reach_top"], pl["reach_dcc"], pl["n_pockets"],
                     d["size"], d["precision"], "ok " if guard else "OUT"))

# ---- the pre-registered verdicts
P = "strict_clean"
pub = OUT["sweep"][P]["K%d" % PUB_K]["k%d" % PUB_DEPTH]
ceil_pub = 0.730
gp = [(K, k) for K in KS for k in DEPTHS if OUT["sweep"][P]["K%d" % K]["k%d" % k]["guard"]]
reach_ok = [(K, OUT["sweep"][P]["K%d" % K]["pool"]["reach_dcc"]) for K in KS
            if any(kk == K for kk, _ in gp)]
best_reach = max(reach_ok, key=lambda t: t[1]) if reach_ok else (None, 0.0)
best_s3 = max([(K, OUT["sweep"][P]["K%d" % K]["k3"]) for K in KS if OUT["sweep"][P]["K%d" % K]["k3"]["guard"]],
              key=lambda t: t[1]["success"], default=(None, None))
depth30 = [(k, OUT["sweep"][P]["K%d" % PUB_K]["k%d" % k]) for k in DEPTHS]
V = dict(
    pool_ceiling_above_730=dict(
        best_guard_passing_K=best_reach[0], reach_dcc=best_reach[1],
        verdict=bool(best_reach[1] - ceil_pub >= 0.05)),
    candidate_count_live=dict(
        best_K=best_s3[0], success=(best_s3[1]["success"] if best_s3[1] else None),
        vs_published=(best_s3[1]["vs_published"] if best_s3[1] else None),
        verdict=bool(best_s3[1] and best_s3[1]["success"] - pub["success"] >= 0.05
                     and best_s3[1]["vs_published"]["lo"] > 0)),
    guard_binds_first=dict(
        verdict=bool(all(not OUT["sweep"][P]["K%d" % K]["k3"]["guard"] for K in KS if K > PUB_K
                         and OUT["sweep"][P]["K%d" % K]["pool"]["reach_dcc"] >
                         OUT["sweep"][P]["K%d" % PUB_K]["pool"]["reach_dcc"]))),
    depth_live=dict(
        gains={"k%d" % k: d["success"] - pub["success"] for k, d in depth30},
        verdict=bool(any(d["success"] - pub["success"] >= 0.05 for k, d in depth30 if k > PUB_DEPTH))),
)
OUT["verdicts"] = V
print("\n" + "=" * 108)
print("pre-registered verdicts on %s (n=%d), published arm K=%d k=%d success %.3f"
      % (P, len(POP[P]), PUB_K, PUB_DEPTH, pub["success"]))
for k, v in V.items():
    print("  %-28s %s" % (k, json.dumps({a: b for a, b in v.items() if a != "verdict"})))
    print("  %-28s -> %s" % ("", "YES" if v["verdict"] else "no"))

json.dump(OUT, open(sys.argv[2], "w"), indent=1)
print("\nwrote", sys.argv[2])
