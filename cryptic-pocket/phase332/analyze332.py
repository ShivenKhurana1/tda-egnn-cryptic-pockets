#!/usr/bin/env python3
"""Phase 332b analysis, written before the kernel ran (pre-registration in build_nb332.py). Deployed combination per seed = mean over apo,
PDB siblings and AlphaFold model; ensemble = mean over the 8 seeds. Cryptic-enriched = Phase 300 filter (our apo cavity-voxel count at the
site <= 414); unmeasured chains count as not enriched, as in training.
Two implementation bugs were corrected before any Phase 332 result existed (found by a dry run on synthetic predictions while the CPU
kernels were still training): the guard bootstrap drew its resample indices separately for the two arms, which is unpaired, and the guard
was coded as "point estimate or lower bound at least zero" instead of the pre-registered "CI not entirely below zero" (upper end >= 0).
Mechanical change after the run moved to CPU (Phase 332c, four kernels by seed; the statistical design is untouched): the first argument
takes several comma-separated prediction files and they are merged by arm and seed, with an error on any duplicated arm/seed.
usage: analyze332.py <preds.pt[,preds2.pt,...]> <p327_records.pkl> [out.json]"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
A = sys.argv[1:]; sys.argv = sys.argv[:1] + [A[1]]
from pockets327 import pockets, judge  # noqa: E402
P = {}
for f in A[0].split(","):
    for a, sd in torch.load(f, map_location="cpu", weights_only=False)["preds"].items():
        for s_, v in sd.items():
            assert s_ not in P.get(a, {}), f"arm {a} seed {s_} appears in more than one file"
            P.setdefault(a, {})[s_] = v
print("merged", len(A[0].split(",")), "prediction file(s):", {a: sorted(sd) for a, sd in sorted(P.items())})
CNT = json.load(open(CP / "phase300/crypticity_counts.json")); ENR = {k for k, v in CNT.items() if v["apo"] <= 414}
CEN = {r["key"]: r for r in pickle.load(open(A[1], "rb")) if r["group"] == "cv"}
ARMS = [a for a in ("base", "cw3", "cw10") if a in P]; SEEDS = sorted(set.intersection(*[set(P[a]) for a in ARMS]))
K = sorted(P["base"][SEEDS[0]]); print("arms", ARMS, "| seeds", SEEDS, "| chains", len(K))


def dep(v): return np.concatenate([v["p"][None], v["ps"].astype(np.float32), v["pa"].astype(np.float32)]).mean(0)


ENS = {a: {k: np.mean([dep(P[a][s][k]) for s in SEEDS], 0) for k in K} for a in ARMS}
Y = {k: P["base"][SEEDS[0]][k]["y"].astype(int) for k in K}
ok = [k for k in K if 0 < Y[k].sum() < len(Y[k])]
enr = [k for k in ok if f"{k[0]}_{k[1]}" in ENR]; rest = [k for k in ok if f"{k[0]}_{k[1]}" not in ENR]
print(f"held-out cryptic-enriched {len(enr)}, rest {len(rest)}")


def pp(e, ks, f=roc_auc_score): return np.array([f(Y[k], e[k]) for k in ks])
def p20(e, ks): return np.array([Y[k][np.argsort(-e[k])[:20]].mean() for k in ks])
def pooled(e, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([e[k] for k in ks]))
def succ3(e):
    out = []
    for k in K:
        r = CEN.get(f"{k[0]}_{k[1]}")
        if r is None: continue
        q = dict(r, p=e[k]); pk = pockets(e[k], r["cen"], "grow", 30, 12.0)
        out.append(any(j["dcc"] <= 8 for j in judge(q, pk)[:3]))
    return np.array(out, float)


rng = np.random.default_rng(0)
def ci(d, n=2000):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


for a in ARMS:
    print(f"  {a:5s} cryptic-enriched per-protein AUC {pp(ENS[a], enr).mean():.4f} | rest {pp(ENS[a], rest).mean():.4f} | "
          f"pooled PR (all) {pooled(ENS[a], K):.4f} | pocket success@3 {succ3(ENS[a]).mean():.3f}")
res, ps = {}, []
for a in [x for x in ARMS if x != "base"]:
    d = pp(ENS[a], enr) - pp(ENS["base"], enr); m, lo, hi = ci(d)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    p = 2 * min((np.array(bs) <= 0).mean(), (np.array(bs) >= 0).mean()); ps.append((a, p))
    g = {}
    for nm, x, y in (("AP", pp(ENS[a], enr, average_precision_score), pp(ENS["base"], enr, average_precision_score)),
                     ("P@20", p20(ENS[a], enr), p20(ENS["base"], enr)), ("rest AUC", pp(ENS[a], rest), pp(ENS["base"], rest)),
                     ("success@3", succ3(ENS[a]), succ3(ENS["base"]))):
        g[nm] = ci(x - y)
    gp = pooled(ENS[a], K) - pooled(ENS["base"], K); bsp = []
    for _ in range(500):
        ks = [K[i] for i in rng.integers(0, len(K), len(K))]        # one draw, both arms: the paired bootstrap
        bsp.append(pooled(ENS[a], ks) - pooled(ENS["base"], ks))
    sd = np.array([pp({k: dep(P[a][s][k]) for k in enr}, enr).mean() - pp({k: dep(P["base"][s][k]) for k in enr}, enr).mean() for s in SEEDS])
    res[a] = dict(primary=(m, lo, hi), p=p, secondary=g, seed=sd.tolist(),
                  guard=(gp, float(np.percentile(bsp, 2.5)), float(np.percentile(bsp, 97.5))))
ps.sort(key=lambda x: x[1]); holm = {}
for r, (a, p) in enumerate(ps): holm[a] = min(1.0, max(p * (len(ps) - r), max([holm[b] for b, _ in ps[:r]] or [0])))
for a, r in res.items():
    m, lo, hi = r["primary"]; conf = holm[a] < 0.05 and m > 0; guard = r["guard"][2] >= 0
    print(f"\n{a} vs base: PRIMARY cryptic-enriched per-protein AUC {m:+.4f} [{lo:+.4f}, {hi:+.4f}] p {r['p']:.4f} Holm {holm[a]:.4f} -> "
          f"{'CONFIRMED' if conf else 'not confirmed'}; GUARD pooled PR {r['guard'][0]:+.4f} "
          f"[{r['guard'][1]:+.4f}, {r['guard'][2]:+.4f}] {'passes' if guard else 'FAILS'}")
    for nm, (mm, l2, h2) in r["secondary"].items(): print(f"  {nm:10s} {mm:+.4f} [{l2:+.4f}, {h2:+.4f}]")
    sd = np.array(r["seed"]); print(f"  per-seed primary {sd.mean():+.4f}, {int((sd > 0).sum())}/{len(sd)} up, t p {ttest_rel(sd, np.zeros_like(sd))[1]:.3f}, W p {wilcoxon(sd)[1]:.3f}")
    print(f"  DECISION: {'ADOPT pending a deployment run on test' if conf and guard else 'not adopted'}")
if len(A) > 2: json.dump({a: dict(r, holm=holm[a]) for a, r in res.items()}, open(A[2], "w"), indent=1, default=float)
