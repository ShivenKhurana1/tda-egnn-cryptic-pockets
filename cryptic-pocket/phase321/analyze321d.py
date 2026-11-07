"""Phase 321d analysis (pre-registered in build_nb321d.py). PRIMARY: pooled held-out PR-AUC of the 8-seed ensemble over all 760 CV chains,
stack3_aug_sib vs stack3_sib (sibling-augmented training vs control, both with the deployed sibling-averaged inference), paired 95% chain
bootstrap (2000) excluding zero. GUARD: the same on the 379 cryptic-enriched chains (Phase 300, apo <= 414) must not have its CI entirely
below zero. Secondary: apo-only comparison (stack3_aug vs stack3); the 490 chains with a sibling; per-seed pooled PR (t and Wilcoxon);
ensemble per-protein AUC/AP/P@20 on all, enriched and rest; the within-arm sibling gain (stack3_aug_sib vs stack3_aug, and stack3_sib vs stack3).
usage: python3 analyze321d.py <phase321d_cv_preds.pt> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
P = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A = P["preds"]; OUT = sys.argv[2]
C = json.load(open(Path(__file__).resolve().parents[1] / "phase300" / "crypticity_counts.json"))
ARMS = ("stack3", "stack3_sib", "stack3_aug", "stack3_aug_sib")
SEEDS = sorted(set.intersection(*[set(A[a]) for a in ARMS])); K = sorted(A["stack3"][SEEDS[0]]); Y = {k: A["stack3"][SEEDS[0]][k]["y"] for k in K}
print(f"seeds {SEEDS}; early-stopping epochs: " + "; ".join(f"{a} median {np.median(P['epochs'][a]):.0f}" for a in ("stack3", "stack3_aug")))
ens = lambda a: {k: np.mean([A[a][s][k]["p"] for s in SEEDS], 0) for k in K}
E = {a: ens(a) for a in ARMS}
ENR = [k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] <= 414]; REST = [k for k in K if k not in ENR]
COV = [k for k in K if not np.array_equal(E["stack3_sib"][k], E["stack3"][k])]
print(f"CV {len(K)} chains, cryptic-enriched {len(ENR)}, rest {len(REST)}, with a sibling {len(COV)}")
def pooled(Pd, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([Pd[k] for k in ks]))
rng = np.random.default_rng(0)
def boot(t, b, ks, n=2000):
    d = [pooled(E[t], s) - pooled(E[b], s) for s in ([ks[j] for j in rng.integers(0, len(ks), len(ks))] for _ in range(n))]
    return pooled(E[b], ks), pooled(E[t], ks), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
S = {}
PAIRS = (("stack3_aug_sib", "stack3_sib"), ("stack3_aug", "stack3"), ("stack3_sib", "stack3"), ("stack3_aug_sib", "stack3_aug"))
for t, b in PAIRS:
    for tag, ks in (("all", K), ("enr", ENR), ("rest", REST), ("cov", COV)):
        e0, e1, ci = boot(t, b, ks); S[f"pooled_{t}_vs_{b}_{tag}"] = dict(n=len(ks), base=e0, treat=e1, diff=e1 - e0, ci=ci)
        print(f"[{t} vs {b}] ensemble pooled PR {tag:4s} n={len(ks)}: {e0:.4f} -> {e1:.4f}, {e1 - e0:+.4f} (95% CI {ci[0]:+.4f} to {ci[1]:+.4f})")
pri, grd = S["pooled_stack3_aug_sib_vs_stack3_sib_all"], S["pooled_stack3_aug_sib_vs_stack3_sib_enr"]
verdict = "CONFIRMED" if pri["ci"][0] > 0 and grd["ci"][1] >= 0 else ("confirmed overall but FAILS the cryptic-enriched guard" if pri["ci"][0] > 0 else "not confirmed")
print(f"PRIMARY -> {verdict}"); S["verdict"] = verdict
for t, b in PAIRS[:2]:
    x = np.array([pooled({k: A[t][s][k]["p"] for k in K}, K) for s in SEEDS]); y = np.array([pooled({k: A[b][s][k]["p"] for k in K}, K) for s in SEEDS])
    S[f"per_seed_{t}_vs_{b}"] = v = dict(base=y.mean(), treat=x.mean(), delta=float((x - y).mean()), up=int((x > y).sum()), t_p=float(ttest_rel(x, y).pvalue),
                                        w_p=float(wilcoxon(x - y).pvalue) if np.any(x != y) else 1.0)
    print(f"[{t} vs {b}] per-seed pooled PR all: {v['base']:.4f} -> {v['treat']:.4f}, {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g}")
p20 = lambda y_, p_: y_[np.argsort(-p_)[:20]].mean()
t, b = PAIRS[0]
for tag, ks in (("all", K), ("enr", ENR), ("rest", REST)):
    ks = [k for k in ks if 0 < Y[k].sum() < len(Y[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score), ("p20", p20)):
        a = np.array([fn(Y[k], E[t][k]) for k in ks]); bb = np.array([fn(Y[k], E[b][k]) for k in ks]); d = a - bb
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        S[f"ens_{tag}_{met}"] = r = dict(n=len(ks), base=float(bb.mean()), treat=float(a.mean()), diff=float(d.mean()),
                                         ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
        print(f"  [{t} vs {b}] ensemble per-protein {met.upper():3s} {tag:4s} n={r['n']:3d}: {r['base']:.4f} -> {r['treat']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}), up {r['up']} / down {r['down']}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
