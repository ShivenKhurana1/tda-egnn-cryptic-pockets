#!/usr/bin/env python3
"""Phase 330b analysis, written before the kernel ran (pre-registration in build_nb330.py). Deployed combination per seed = mean over apo,
PDB siblings and AlphaFold model; ensemble = mean over the 8 seeds. usage: analyze330.py <phase330_cv_preds.pt> <families330.json> [out.json]"""
import json, sys
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
P = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["preds"]; FAM = json.load(open(sys.argv[2]))["chains"]
ARMS = [a for a in ("base", "fam", "famsqrt") if a in P]; SEEDS = sorted(set.intersection(*[set(P[a]) for a in ARMS]))
K = sorted(P["base"][SEEDS[0]]); print("arms", ARMS, "| seeds", SEEDS, "| chains", len(K))


def dep(v): return np.concatenate([v["p"][None], v["ps"].astype(np.float32), v["pa"].astype(np.float32)]).mean(0)


ENS = {a: {k: np.mean([dep(P[a][s][k]) for s in SEEDS], 0) for k in K} for a in ARMS}
Y = {k: P["base"][SEEDS[0]][k]["y"].astype(int) for k in K}
ok = [k for k in K if 0 < Y[k].sum() < len(Y[k])]
def per_protein(e):
    auc = np.array([roc_auc_score(Y[k], e[k]) for k in ok]); ap = np.array([average_precision_score(Y[k], e[k]) for k in ok])
    p20 = np.array([Y[k][np.argsort(-e[k])[:20]].mean() for k in ok]); return auc, ap, p20
def pooled(e, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([e[k] for k in ks]))
rng = np.random.default_rng(0); B = [rng.integers(0, len(K), len(K)) for _ in range(2000)]
res = {}
for a in ARMS: print(f"  {a:8s} ensemble pooled PR {pooled(ENS[a], K):.4f}  per-protein AUC {per_protein(ENS[a])[0].mean():.4f}")
ps = []
for a in [x for x in ARMS if x != "base"]:
    d0 = pooled(ENS[a], K) - pooled(ENS["base"], K); bs = []
    for idx in B:
        ks = [K[i] for i in idx]; bs.append(pooled(ENS[a], ks) - pooled(ENS["base"], ks))
    bs = np.array(bs); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); ps.append((a, p))
    A1, A2 = per_protein(ENS[a]), per_protein(ENS["base"]); g = {}
    for name, x, y in zip(("AUC", "AP", "P@20"), A1, A2):
        dd = x - y; bb = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
        g[name] = (dd.mean(), np.percentile(bb, 2.5), np.percentile(bb, 97.5))
    sz = np.array([FAM[f"{k[0]}_{k[1]}"]["size"] for k in ok]); dA = A1[0] - A2[0]
    seed_d = [average_precision_score(np.concatenate([Y[k] for k in K]), np.concatenate([dep(P[a][s][k]) for k in K])) -
              average_precision_score(np.concatenate([Y[k] for k in K]), np.concatenate([dep(P["base"][s][k]) for k in K])) for s in SEEDS]
    res[a] = dict(d_pr=d0, ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), p=p, per_protein=g, seed=seed_d,
                  singleton=(float(dA[sz == 1].mean()), int((sz == 1).sum())), larger=(float(dA[sz > 1].mean()), int((sz > 1).sum())))
ps.sort(key=lambda x: x[1]); holm = {}
for r, (a, p) in enumerate(ps): holm[a] = min(1.0, max(p * (len(ps) - r), max([holm[b] for b, _ in ps[:r]] or [0])))
for a, r in res.items():
    g = r["per_protein"]; conf = holm[a] < 0.05 and r["d_pr"] > 0; guard = g["AUC"][2] >= 0
    print(f"\n{a} vs base: PRIMARY pooled PR {r['d_pr']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] p {r['p']:.4f} Holm {holm[a]:.4f} -> "
          f"{'CONFIRMED' if conf else 'not confirmed'}; GUARD per-protein AUC {'passes' if guard else 'FAILS'}")
    for n, (m, lo, hi) in g.items(): print(f"  per-protein {n:5s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"  per-protein AUC change, held-out singleton families {r['singleton'][0]:+.4f} (n={r['singleton'][1]}) vs larger {r['larger'][0]:+.4f} (n={r['larger'][1]})")
    sd = np.array(r["seed"]); print(f"  per-seed pooled PR {sd.mean():+.4f}, {np.sum(sd > 0)}/{len(sd)} up, t p {ttest_rel(sd, np.zeros_like(sd))[1]:.3f}, Wilcoxon p {wilcoxon(sd)[1]:.3f}")
    print(f"  DECISION: {'ADOPT pending a 322e-style deployment run' if conf and guard else 'not adopted'}")
if len(sys.argv) > 3: json.dump({a: dict(r, holm=holm[a]) for a, r in res.items()}, open(sys.argv[3], "w"), indent=1, default=float)
