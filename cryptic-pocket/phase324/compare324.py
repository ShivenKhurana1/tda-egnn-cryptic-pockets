"""Phase 324 check: the CPU-trained release (324) against Phase 322e (GPU), structure-averaged 8-seed ensembles. usage: compare324.py <322e preds> <324 preds>"""
import sys, numpy as np, torch
from sklearn.metrics import roc_auc_score as roc, average_precision_score as ap, matthews_corrcoef as mcc
L = lambda p: torch.load(p, map_location="cpu", weights_only=False)["stack3"]["seeds"]
A, B = L(sys.argv[1]), L(sys.argv[2])   # A = 322e GPU, B = 324 CPU
def comb(v): return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)
print("val PR per seed  322e", [round(float(A[s]["val_pr"]), 4) for s in sorted(A)])
print("val PR per seed  324 ", [round(float(B[s]["val_pr"]), 4) for s in sorted(B)])
for split in ("test", "pocketminer", "csb_cryptic", "prospective"):
    if split not in A[0] or split not in B[0]: print(split, "missing"); continue
    K = sorted(set(A[0][split]) & set(B[0][split]))
    y = {k: A[0][split][k]["y"].astype(int) for k in K}
    ea = {k: np.mean([comb(A[s][split][k]) for s in A], 0) for k in K}
    eb = {k: np.mean([comb(B[s][split][k]) for s in B], 0) for k in K}
    ya = np.concatenate([y[k] for k in K]); pa_ = np.concatenate([ea[k] for k in K]); pb = np.concatenate([eb[k] for k in K])
    r = np.corrcoef(pa_, pb)[0, 1]
    line = f"{split:12s} {len(K):4d} chains | ROC {roc(ya,pa_):.4f} -> {roc(ya,pb):.4f} | PR {ap(ya,pa_):.4f} -> {ap(ya,pb):.4f} | prob corr {r:.4f}"
    if split == "test":
        rng = np.random.default_rng(0); d = []
        for _ in range(1000):
            ks = [K[i] for i in rng.integers(0, len(K), len(K))]
            yy = np.concatenate([y[k] for k in ks]); d.append(ap(yy, np.concatenate([eb[k] for k in ks])) - ap(yy, np.concatenate([ea[k] for k in ks])))
        line += f" | dPR CI {np.percentile(d,2.5):+.4f} to {np.percentile(d,97.5):+.4f} | MCC@0.74 {mcc(ya,pa_>=0.74):.4f} -> {mcc(ya,pb>=0.74):.4f}"
        pp = lambda e: np.mean([roc(y[k], e[k]) for k in K if 0 < y[k].sum() < len(y[k])])
        line += f" | per-protein AUC {pp(ea):.4f} -> {pp(eb):.4f}"
    print(line)
