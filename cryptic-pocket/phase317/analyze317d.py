"""Phase 317d analysis (pre-registered in build_nb317d.py), Phase 306 deployment-matched instrument. PRIMARY: pooled held-out PR-AUC over the 760 CV chains,
stack3_big vs stack3_br (both in this kernel), paired by seed, t AND Wilcoxon < .05 (one test). Secondary: per-protein AUC/AP/P@20 overall, on the
cryptic-enriched chains (Phase 300 instrument) and on the rest; stack3_big vs stack3 from Phase 315b (cross-kernel).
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
for a, c in PAIRS:
    S[f"{a}_vs_{c}"] = r_ = {}
    for m in METS:
        x = np.array([M[a][s][m] for s in SEEDS]); y = np.array([M[c][s][m] for s in SEEDS]); d = x - y
        r_[m] = dict(delta=float(d.mean()), up=int((d > 0).sum()), t_p=float(ttest_rel(x, y).pvalue), w_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
    v = r_["pooled_pr"]
    v["verdict"] = ("CONFIRMED" if v["t_p"] < .05 and v["w_p"] < .05 and v["delta"] > 0 else "not confirmed") if (a, c) == PAIRS[0] else "secondary"
    print(f"\n[{a} vs {c}] {'PRIMARY ' if (a, c) == PAIRS[0] else ''}pooled PR {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g} -> {v['verdict']}")
    for m in METS[1:]:
        r = r_[m]; print(f"    {m:9s} {r['delta']:+.4f}  {r['up']}/{len(SEEDS)}  t p={r['t_p']:.3g}  W p={r['w_p']:.3g}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
