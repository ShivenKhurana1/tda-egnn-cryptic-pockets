"""Phase 317d analysis (pre-registered in build_nb317d.py), Phase 306 deployment-matched instrument. PRIMARY: pooled held-out PR-AUC of the 8-seed
ensemble (mean probability over seeds) over the 760 CV chains, stack3_big vs stack3_br (both in this kernel), paired 95% bootstrap over chains (2000
resamples) excluding zero. Changed from the per-seed paired t/Wilcoxon before any 317d data existed: 315b's per-seed differences (SD ~0.025) leave 8
seeds able to detect only gains >= ~0.02, while early-stopping noise mostly cancels in the ensemble (Phase 316's paired CI was about +-0.009).
Secondary: per-seed pooled PR t/Wilcoxon; per-protein AUC/AP/P@20 overall, on the cryptic-enriched chains (Phase 300) and on the rest; stack3_big vs
stack3 from Phase 315b (cross-kernel), ensemble and per seed.
usage: python3 analyze317d.py <phase317d_cv_preds.pt> <phase315b_cv_preds.pt> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
Z = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A, EP = Z["preds"], Z["epochs"]; OUT = sys.argv[3]
A["stack3"] = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["preds"]["stack3"]
C = json.load(open(Path(__file__).resolve().parents[1] / "phase300" / "crypticity_counts.json"))
SEEDS = sorted(set.intersection(*[set(v) for v in A.values()])); K = sorted(A["stack3"][SEEDS[0]])
ENR = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] <= 414]
REST = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] > 414]
def sub(P, ks, tag):
    ks = [k for k in ks if 0 < P[k]["y"].sum() < len(P[k]["y"])]
    return {f"{tag}_auc": np.mean([roc_auc_score(P[k]["y"], P[k]["p"]) for k in ks]), f"{tag}_ap": np.mean([average_precision_score(P[k]["y"], P[k]["p"]) for k in ks]),
            f"{tag}_p20": np.mean([P[k]["y"][np.argsort(-P[k]["p"])[:20]].mean() for k in ks])}
M = {a: {s: dict(pooled_pr=average_precision_score(np.concatenate([A[a][s][k]["y"] for k in K]), np.concatenate([A[a][s][k]["p"] for k in K])),
                 **sub(A[a][s], K, "all"), **sub(A[a][s], ENR, "enr"), **sub(A[a][s], REST, "rest")) for s in SEEDS} for a in A}
METS = list(M["stack3"][SEEDS[0]])
print("early-stopping epochs: " + ", ".join(f"{a} median {np.median(v):.0f} ({min(v)}-{max(v)})" for a, v in EP.items()))
print(f"seeds {SEEDS}; CV {len(K)}, cryptic-enriched {len(ENR)}, rest {len(REST)}\n{'arm':20s} " + " ".join(f"{m:>9s}" for m in METS))
for a in A: print(f"{a:20s} " + " ".join(f"{np.mean([M[a][s][m] for s in SEEDS]):9.4f}" for m in METS))
PAIRS = [("stack3_big", "stack3_br"), ("stack3_big", "stack3"), ("stack3_br", "stack3")]; S = {}
Y = {k: A["stack3"][SEEDS[0]][k]["y"] for k in K}
ENS = {a: {k: np.mean([A[a][s][k]["p"] for s in SEEDS], 0) for k in K} for a in A}
def pooled(P, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([P[k] for k in ks]))
rng = np.random.default_rng(0); IDX = [rng.integers(0, len(K), len(K)) for _ in range(2000)]
for a, c in PAIRS:
    boot = [pooled(ENS[a], [K[j] for j in ix]) - pooled(ENS[c], [K[j] for j in ix]) for ix in IDX]
    e1, e0 = pooled(ENS[a], K), pooled(ENS[c], K); lo, hi = np.percentile(boot, [2.5, 97.5])
    verdict = ("CONFIRMED" if lo > 0 else "not confirmed") if (a, c) == PAIRS[0] else "secondary"
    S[f"ens_{a}_vs_{c}"] = dict(arm=e1, comparator=e0, diff=e1 - e0, ci=[lo, hi], verdict=verdict)
    print(f"[{a} vs {c}] {'PRIMARY ' if (a, c) == PAIRS[0] else ''}ensemble pooled PR {e1:.4f} vs {e0:.4f}, {e1 - e0:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}) -> {verdict}")
for a, c in PAIRS:
    S[f"{a}_vs_{c}"] = r_ = {}
    for m in METS:
        x = np.array([M[a][s][m] for s in SEEDS]); y = np.array([M[c][s][m] for s in SEEDS]); d = x - y
        r_[m] = dict(delta=float(d.mean()), up=int((d > 0).sum()), t_p=float(ttest_rel(x, y).pvalue), w_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
    v = r_["pooled_pr"]
    v["verdict"] = "secondary"
    print(f"\n[{a} vs {c}] per-seed pooled PR {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g} -> {v['verdict']}")
    for m in METS[1:]:
        r = r_[m]; print(f"    {m:9s} {r['delta']:+.4f}  {r['up']}/{len(SEEDS)}  t p={r['t_p']:.3g}  W p={r['w_p']:.3g}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
