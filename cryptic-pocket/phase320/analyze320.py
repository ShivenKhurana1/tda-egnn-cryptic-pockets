"""Phase 320 analysis (pre-registered in build_nb320.py). PRIMARY: pooled held-out PR-AUC of the 8-seed ensemble on the 379 cryptic-enriched
CV chains (Phase 300, apo <= 414), stack3_cw vs stack3, paired 95% chain bootstrap (2000) excluding zero. GUARD: the same on all 760 chains
must not have its CI entirely below zero. Secondary: per-seed pooled PR on the enriched chains; ensemble per-protein AUC/AP/P@20 on
enriched, rest and all; pooled PR on the rest.
usage: python3 analyze320.py <phase320_cv_preds.pt> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
P = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A = P["preds"]; OUT = sys.argv[2]
C = json.load(open(Path(__file__).resolve().parents[1] / "phase300" / "crypticity_counts.json"))
B, T = A["stack3"], A["stack3_cw"]; SEEDS = sorted(set(B) & set(T)); K = sorted(B[SEEDS[0]]); Y = {k: B[SEEDS[0]][k]["y"] for k in K}
print(f"seeds {SEEDS}; early-stopping epochs: " + "; ".join(f"{a} median {np.median(P['epochs'][a]):.0f}" for a in ("stack3", "stack3_cw")))
ens = lambda D: {k: np.mean([D[s][k]["p"] for s in SEEDS], 0) for k in K}
EB, ET = ens(B), ens(T)
ENR = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] <= 414]; REST = [k for k in K if k not in ENR]
print(f"CV {len(K)} chains, cryptic-enriched {len(ENR)}, rest {len(REST)}")
def pooled(Pd, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([Pd[k] for k in ks]))
rng = np.random.default_rng(0)
def boot(ks, n=2000):
    b = [pooled(ET, s) - pooled(EB, s) for s in ([ks[j] for j in rng.integers(0, len(ks), len(ks))] for _ in range(n))]
    return pooled(EB, ks), pooled(ET, ks), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
S = {}
for tag, ks in (("enr", ENR), ("all", K), ("rest", REST)):
    e0, e1, ci = boot(ks); S[f"pooled_{tag}"] = dict(n=len(ks), base=e0, cw=e1, diff=e1 - e0, ci=ci)
    print(f"ensemble pooled PR {tag:4s} n={len(ks)}: stack3 {e0:.4f}, stack3_cw {e1:.4f}, {e1 - e0:+.4f} (95% CI {ci[0]:+.4f} to {ci[1]:+.4f})")
pri, grd = S["pooled_enr"], S["pooled_all"]
verdict = "CONFIRMED" if pri["ci"][0] > 0 and grd["ci"][1] >= 0 else ("confirmed on cryptic chains but FAILS the overall guard" if pri["ci"][0] > 0 else "not confirmed")
print(f"PRIMARY -> {verdict}"); S["verdict"] = verdict
x = np.array([pooled({k: T[s][k]["p"] for k in K}, ENR) for s in SEEDS]); y = np.array([pooled({k: B[s][k]["p"] for k in K}, ENR) for s in SEEDS])
S["per_seed_enr"] = dict(base=y.mean(), cw=x.mean(), delta=float((x - y).mean()), up=int((x > y).sum()), t_p=float(ttest_rel(x, y).pvalue),
                         w_p=float(wilcoxon(x - y).pvalue) if np.any(x != y) else 1.0)
v = S["per_seed_enr"]; print(f"per-seed pooled PR on enriched: {v['base']:.4f} -> {v['cw']:.4f}, {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g}")
p20 = lambda y_, p_: y_[np.argsort(-p_)[:20]].mean()
for tag, ks in (("enr", ENR), ("rest", REST), ("all", K)):
    ks = [k for k in ks if 0 < Y[k].sum() < len(Y[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score), ("p20", p20)):
        a = np.array([fn(Y[k], ET[k]) for k in ks]); b = np.array([fn(Y[k], EB[k]) for k in ks]); d = a - b
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        S[f"ens_{tag}_{met}"] = r = dict(n=len(ks), base=float(b.mean()), cw=float(a.mean()), diff=float(d.mean()),
                                         ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
        print(f"  ensemble per-protein {met.upper():3s} {tag:4s} n={r['n']:3d}: {r['base']:.4f} -> {r['cw']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}), up {r['up']} / down {r['down']}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
