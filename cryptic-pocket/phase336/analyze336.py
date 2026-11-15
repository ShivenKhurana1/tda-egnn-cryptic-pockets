#!/usr/bin/env python3
"""Phase 336d analysis, written before the kernel finished and before any prediction was read.

The statistics are Phase 332b's, reused deliberately: deployed combination per seed = mean over apo, PDB siblings and the
AlphaFold model; ensemble = mean over seeds; cryptic-enriched = the Phase 300 filter (apo cavity-voxel count at the site
<= 414), with unmeasured chains counting as not enriched exactly as in training; the same `ci` paired bootstrap of 2000
per-protein resamples, and the same one-draw-both-arms bootstrap for the pooled-PR guard.

Decision rule, from prereg336.md:
  PRIMARY  cryptic-enriched per-protein ROC-AUC, expand against base, paired, 95% interval excluding zero.
  ADOPT BAR pocket success@3 must improve by at least +0.02; this is the bar from Phases 331b, 334 and 335.
  GUARD    pooled held-out PR must not fall with a 95% interval entirely below zero (Phase 332c rule).
  WATCHED  candidate existence at K=100, pre-registered as the quantity every closed route ran into (CV 0.833). A success@3
           gain without an existence gain is a reranking accident and is to be reported as one.
usage: analyze336.py <preds.pt[,preds2.pt,...]> <p327_records.pkl> [out.json]"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
A = sys.argv[1:]
sys.argv = sys.argv[:1] + [A[1]]
from pockets327 import pockets, judge                                                                    # noqa: E402

BAR = 0.02
P = {}
for f in A[0].split(","):
    for a, sd in torch.load(f, map_location="cpu", weights_only=False)["preds"].items():
        if a.endswith("_sib"):
            continue
        for s_, v in sd.items():
            assert s_ not in P.get(a, {}), f"arm {a} seed {s_} appears in more than one file"
            P.setdefault(a, {})[s_] = v
print("merged", len(A[0].split(",")), "prediction file(s):", {a: sorted(sd) for a, sd in sorted(P.items())})
CNT = json.load(open(CP / "phase300/crypticity_counts.json"))
ENR = {k for k, v in CNT.items() if v["apo"] <= 414}
CEN = {r["key"]: r for r in pickle.load(open(A[1], "rb")) if r["group"] == "cv"}
ARMS = [a for a in ("base", "expand", "expand_all") if a in P]
assert "base" in ARMS and len(ARMS) > 1, ARMS
SEEDS = sorted(set.intersection(*[set(P[a]) for a in ARMS]))
K = sorted(P["base"][SEEDS[0]])
print("arms", ARMS, "| seeds", SEEDS, "| chains", len(K))


def dep(v):
    return np.concatenate([v["p"][None], v["ps"].astype(np.float32), v["pa"].astype(np.float32)]).mean(0)


ENS = {a: {k: np.mean([dep(P[a][s][k]) for s in SEEDS], 0) for k in K} for a in ARMS}
Y = {k: P["base"][SEEDS[0]][k]["y"].astype(int) for k in K}
ok = [k for k in K if 0 < Y[k].sum() < len(Y[k])]
enr = [k for k in ok if f"{k[0]}_{k[1]}" in ENR]
rest = [k for k in ok if f"{k[0]}_{k[1]}" not in ENR]
print(f"held-out cryptic-enriched {len(enr)}, rest {len(rest)}")


def pp(e, ks, f=roc_auc_score):
    return np.array([f(Y[k], e[k]) for k in ks])


def pooled(e, ks):
    return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([e[k] for k in ks]))


def pocket_arrays(e):
    """Per-protein success@3 and candidate existence at K=100, the Phase 327 grouping and the 8 A hit rule."""
    s3, ex = [], []
    for k in K:
        r = CEN.get(f"{k[0]}_{k[1]}")
        if r is None:
            continue
        q = dict(r, p=e[k])
        s3.append(float(any(j["dcc"] <= 8.0 for j in judge(q, pockets(e[k], r["cen"], "grow", 30, 12.0))[:3])))
        ex.append(float(any(j["dcc"] <= 8.0 for j in judge(q, pockets(e[k], r["cen"], "grow", 100, 12.0)))))
    return np.array(s3), np.array(ex)


rng = np.random.default_rng(0)


def ci(d, n=2000):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


POC = {a: pocket_arrays(ENS[a]) for a in ARMS}
for a in ARMS:
    s3, ex = POC[a]
    print(f"  {a:11s} cryptic-enriched AUC {pp(ENS[a], enr).mean():.4f} | rest {pp(ENS[a], rest).mean():.4f} | "
          f"pooled PR {pooled(ENS[a], K):.4f} | success@3 {s3.mean():.3f} | exists@K100 {ex.mean():.3f}")

res, ps = {}, []
for a in [x for x in ARMS if x != "base"]:
    d = pp(ENS[a], enr) - pp(ENS["base"], enr)
    m, lo, hi = ci(d)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    ps.append((a, p))
    g = {}
    for nm, x, y in (("AP", pp(ENS[a], enr, average_precision_score), pp(ENS["base"], enr, average_precision_score)),
                     ("rest AUC", pp(ENS[a], rest), pp(ENS["base"], rest)),
                     ("success@3", POC[a][0], POC["base"][0]),
                     ("exists@K100", POC[a][1], POC["base"][1])):
        g[nm] = ci(x - y)
    gp = pooled(ENS[a], K) - pooled(ENS["base"], K)
    bsp = []
    for _ in range(500):
        ks = [K[i] for i in rng.integers(0, len(K), len(K))]        # one draw, both arms: the paired bootstrap
        bsp.append(pooled(ENS[a], ks) - pooled(ENS["base"], ks))
    sd = np.array([pp({k: dep(P[a][s][k]) for k in enr}, enr).mean() - pp({k: dep(P["base"][s][k]) for k in enr}, enr).mean()
                   for s in SEEDS])
    res[a] = dict(primary=(m, lo, hi), p=float(p), secondary=g, seed=sd.tolist(),
                  guard=(gp, float(np.percentile(bsp, 2.5)), float(np.percentile(bsp, 97.5))),
                  success3=(float(POC[a][0].mean()), float(POC["base"][0].mean())),
                  exists100=(float(POC[a][1].mean()), float(POC["base"][1].mean())))
ps.sort(key=lambda x: x[1])
holm = {}
for r_, (a, p) in enumerate(ps):
    holm[a] = min(1.0, max(p * (len(ps) - r_), max([holm[b] for b, _ in ps[:r_]] or [0])))
for a, r in res.items():
    m, lo, hi = r["primary"]
    conf = holm[a] < 0.05 and m > 0
    guard = r["guard"][2] >= 0
    gain3 = r["success3"][0] - r["success3"][1]
    print(f"\n{a} vs base: PRIMARY cryptic-enriched AUC {m:+.4f} [{lo:+.4f}, {hi:+.4f}] p {r['p']:.4f} "
          f"Holm {holm[a]:.4f} -> {'CONFIRMED' if conf else 'not confirmed'}; GUARD pooled PR {r['guard'][0]:+.4f} "
          f"[{r['guard'][1]:+.4f}, {r['guard'][2]:+.4f}] {'passes' if guard else 'FAILS'}")
    for nm, (mm, l2, h2) in r["secondary"].items():
        print(f"  {nm:12s} {mm:+.4f} [{l2:+.4f}, {h2:+.4f}]")
    sd = np.array(r["seed"])
    print(f"  per-seed primary {sd.mean():+.4f}, {int((sd > 0).sum())}/{len(sd)} up, "
          f"t p {ttest_rel(sd, np.zeros_like(sd))[1]:.3f}, W p {wilcoxon(sd)[1]:.3f}")
    print(f"  ADOPT BAR success@3 {r['success3'][0]:.3f} vs base {r['success3'][1]:.3f} = {gain3:+.3f} "
          f"against {BAR:+.2f}: {'MET' if gain3 >= BAR else 'NOT MET'}")
    print(f"  WATCHED exists@K100 {r['exists100'][0]:.3f} vs base {r['exists100'][1]:.3f} "
          f"= {r['exists100'][0]-r['exists100'][1]:+.3f}")
    adopt = gain3 >= BAR and guard
    print(f"  DECISION: {'ADOPT pending a deployment run on test' if adopt else 'not adopted'}")
if len(A) > 2:
    json.dump({a: dict(r, holm=holm[a], bar=BAR) for a, r in res.items()}, open(A[2], "w"), indent=1, default=float)
