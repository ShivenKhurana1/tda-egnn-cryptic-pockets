"""Phase 316 analysis (pre-registered in build_nb316.py). PRIMARY: pooled held-out PR-AUC of the 8-seed ensemble (mean probability over
seeds), stack3_kd vs stack3, paired 95% bootstrap over the 760 CV chains (2000 resamples) excluding zero. Secondary: per-seed pooled PR
paired t/Wilcoxon; ensemble per-protein AUC/AP overall, on the cryptic-enriched chains (Phase 300 instrument) and on the rest.
usage: python3 analyze316.py <phase316_cv_preds.pt> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
Z = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A, EP = Z["preds"], Z["epochs"]; OUT = sys.argv[2]
C = json.load(open(Path(__file__).resolve().parents[1] / "phase300" / "crypticity_counts.json"))
SEEDS = sorted(set(A["stack3"]) & set(A["stack3_kd"])); K = sorted(A["stack3"][SEEDS[0]])
print("early-stopping epochs: " + ", ".join(f"{a} median {np.median(v):.0f} ({min(v)}-{max(v)})" for a, v in EP.items()))
print(f"seeds {SEEDS}; CV chains {len(K)}")
ENS = {a: {k: np.mean([A[a][s][k]["p"] for s in SEEDS], 0) for k in K} for a in ("stack3", "stack3_kd")}
Y = {k: A["stack3"][SEEDS[0]][k]["y"] for k in K}
def pooled(P, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([P[k] for k in ks]))
rng = np.random.default_rng(0); KA = np.array(K, dtype=object); boot = []
for _ in range(2000):
    ks = [tuple(x) for x in KA[rng.integers(0, len(K), len(K))]]
    boot.append(pooled(ENS["stack3_kd"], ks) - pooled(ENS["stack3"], ks))
e0, e1 = pooled(ENS["stack3"], K), pooled(ENS["stack3_kd"], K); lo, hi = np.percentile(boot, [2.5, 97.5])
verdict = "CONFIRMED" if lo > 0 else "not confirmed"
print(f"\nPRIMARY ensemble pooled PR: stack3 {e0:.4f}, stack3_kd {e1:.4f}, diff {e1 - e0:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}) -> {verdict}")
S = dict(primary=dict(stack3=e0, kd=e1, diff=e1 - e0, ci=[lo, hi], verdict=verdict))
x = np.array([pooled({k: A["stack3_kd"][s][k]["p"] for k in K}, K) for s in SEEDS]); y = np.array([pooled({k: A["stack3"][s][k]["p"] for k in K}, K) for s in SEEDS])
S["per_seed_pooled_pr"] = dict(stack3=y.mean(), kd=x.mean(), delta=float((x - y).mean()), up=int((x > y).sum()), t_p=float(ttest_rel(x, y).pvalue), w_p=float(wilcoxon(x - y).pvalue))
v = S["per_seed_pooled_pr"]; print(f"per-seed pooled PR: stack3 {v['stack3']:.4f}, kd {v['kd']:.4f}, {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g}")
ENR = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] <= 414]; REST = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] > 414]
for tag, ks in (("all", K), ("enr", ENR), ("rest", REST)):
    ks = [k for k in ks if 0 < Y[k].sum() < len(Y[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score)):
        a = np.array([fn(Y[k], ENS["stack3_kd"][k]) for k in ks]); b = np.array([fn(Y[k], ENS["stack3"][k]) for k in ks]); d = a - b
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        S[f"ens_{tag}_{met}"] = dict(n=len(ks), stack3=float(b.mean()), kd=float(a.mean()), diff=float(d.mean()), ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()))
        r = S[f"ens_{tag}_{met}"]; print(f"  ensemble per-protein {met.upper():3s} {tag:4s} n={r['n']:3d}: stack3 {r['stack3']:.4f}, kd {r['kd']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}), up {r['up']}/{r['n']}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
