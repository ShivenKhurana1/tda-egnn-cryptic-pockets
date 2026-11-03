"""Phase 318 analysis (pre-registered in build_nb318.py). PRIMARY: pooled held-out PR-AUC of the 8-seed ensemble over the 760 CV chains, nested-smoothed
vs raw, paired 95% bootstrap over chains (2000 resamples) excluding zero. Secondary: per-seed pooled PR paired t/Wilcoxon (each seed smoothed with its
own nested parameters); ensemble per-protein AUC/AP/P@20 overall, on the cryptic-enriched chains (Phase 300 instrument) and on the rest.
usage: python3 analyze318.py <phase318_smoothed.pt> <phase315b_cv_preds.pt> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
Z = torch.load(sys.argv[1], map_location="cpu", weights_only=False); OUT = sys.argv[3]
A = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["preds"]["stack3"]
C = json.load(open(Path(__file__).resolve().parents[1] / "phase300" / "crypticity_counts.json"))
SEEDS = sorted(A); K = sorted(A[SEEDS[0]]); Y = {k: A[SEEDS[0]][k]["y"] for k in K}
RAW = {"ens": {k: np.mean([A[s][k]["p"] for s in SEEDS], 0) for k in K}, **{s: {k: A[s][k]["p"] for k in K} for s in SEEDS}}
SM = Z["preds"]; assert all(sorted(SM[t]) == K for t in RAW)
print("chosen (sigma, alpha) per fold: " + "; ".join(f"{t}: {Z['params'][t]}" for t in RAW))
def pooled(P, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([P[k] for k in ks]))
rng = np.random.default_rng(0); boot = []
for _ in range(2000):
    ks = [K[j] for j in rng.integers(0, len(K), len(K))]
    boot.append(pooled(SM["ens"], ks) - pooled(RAW["ens"], ks))
e0, e1 = pooled(RAW["ens"], K), pooled(SM["ens"], K); lo, hi = np.percentile(boot, [2.5, 97.5])
verdict = "CONFIRMED" if lo > 0 else "not confirmed"
print(f"\nPRIMARY ensemble pooled PR: raw {e0:.4f}, smoothed {e1:.4f}, diff {e1 - e0:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}) -> {verdict}")
S = dict(params={str(t): v for t, v in Z["params"].items()}, primary=dict(raw=e0, smoothed=e1, diff=e1 - e0, ci=[lo, hi], verdict=verdict))
x = np.array([pooled(SM[s], K) for s in SEEDS]); y = np.array([pooled(RAW[s], K) for s in SEEDS])
S["per_seed_pooled_pr"] = dict(raw=y.mean(), smoothed=x.mean(), delta=float((x - y).mean()), up=int((x > y).sum()), t_p=float(ttest_rel(x, y).pvalue),
                               w_p=float(wilcoxon(x - y).pvalue) if np.any(x != y) else 1.0)
v = S["per_seed_pooled_pr"]; print(f"per-seed pooled PR: raw {v['raw']:.4f}, smoothed {v['smoothed']:.4f}, {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g}")
ENR = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] <= 414]; REST = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] > 414]
p20 = lambda y_, p_: y_[np.argsort(-p_)[:20]].mean()
for tag, ks in (("all", K), ("enr", ENR), ("rest", REST)):
    ks = [k for k in ks if 0 < Y[k].sum() < len(Y[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score), ("p20", p20)):
        a = np.array([fn(Y[k], SM["ens"][k]) for k in ks]); b = np.array([fn(Y[k], RAW["ens"][k]) for k in ks]); d = a - b
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        S[f"ens_{tag}_{met}"] = dict(n=len(ks), raw=float(b.mean()), smoothed=float(a.mean()), diff=float(d.mean()),
                                     ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
        r = S[f"ens_{tag}_{met}"]; print(f"  ensemble per-protein {met.upper():3s} {tag:4s} n={r['n']:3d}: raw {r['raw']:.4f}, smoothed {r['smoothed']:.4f}, "
                                          f"{r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}), up {r['up']} / down {r['down']}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
