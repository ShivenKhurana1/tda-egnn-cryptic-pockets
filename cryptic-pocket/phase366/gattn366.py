"""Phase 366c: the architecture inversion. 287gattn (global attention) ranks LAST of five arms on
pre-formed pockets and FIRST on cryptic ones. If real, that is the most actionable finding available:
a closed pocket's signal has to come from long-range context, not local geometry.

One post-hoc paired comparison, flagged as post-hoc, not pre-registered: 287gattn vs 284w1 (the arm
that wins overall) on the cryptic chains and on the pre-formed chains, paired by chain.

usage: python3 -I gattn366.py
"""
import json
from pathlib import Path
import numpy as np, torch
from scipy.stats import rankdata, wilcoxon, ttest_rel

CP = Path(__file__).resolve().parent.parent
L = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))
ARMS = [("284w1", "phase284/results/phase284w1_full_preds.pt"),
        ("284w2", "phase284/results/phase284w2_full_preds.pt"),
        ("286", "phase286/results/phase286_full_preds.pt"),
        ("287base", "phase287/results/phase287_base_preds.pt"),
        ("287gattn", "phase287/results/phase287_global_attn_preds.pt")]
REPS, SEEDS = 5000, (366, 1366, 2366)


def auc(p, y):
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0: return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


P, Y = {}, {}
for name, rel in ARMS:
    S = torch.load(CP / rel, map_location="cpu", weights_only=False)["seeds"]
    for k in sorted(S[0]["test"]):
        key = f"{k[0]}_{k[1]}"
        P.setdefault(name, {})[key] = np.mean([S[s]["test"][k]["p"] for s in S], 0).astype(float)
        Y[key] = S[0]["test"][k]["y"].astype(int)
KEYS = sorted(set.intersection(*[set(P[n]) for n in [n for n, _ in ARMS]]))
CR = [k for k in KEYS if L.get(k, {}).get("label") == "cryptic" and 0 < Y[k].sum() < len(Y[k])]
PF = [k for k in KEYS if L.get(k, {}).get("label") == "preformed" and 0 < Y[k].sum() < len(Y[k])]

print("rank of each arm within each group (macro AUC, main-site labels):")
for g, ks in (("cryptic", CR), ("preformed", PF)):
    sc = sorted(((np.nanmean([auc(P[n][k], Y[k]) for k in ks]), n) for n, _ in ARMS), reverse=True)
    print(f"  {g:10s} " + "  ".join(f"{i+1}.{n}({v:.4f})" for i, (v, n) in enumerate(sc)))

res = {}
for g, ks in (("cryptic", CR), ("preformed", PF)):
    a = np.array([auc(P["287gattn"][k], Y[k]) for k in ks])
    b = np.array([auc(P["284w1"][k], Y[k]) for k in ks])
    d = a - b
    boots = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(REPS)])
        boots.append([float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    lo = float(np.mean([b_[0] for b_ in boots])); hi = float(np.mean([b_[1] for b_ in boots]))
    tp = float(ttest_rel(a, b).pvalue)
    wp = float(wilcoxon(a, b).pvalue) if len(d) > 5 else float("nan")
    res[g] = dict(n=len(ks), gattn=float(a.mean()), w1=float(b.mean()), diff=float(d.mean()),
                  ci=[lo, hi], t_p=tp, wilcoxon_p=wp,
                  better=int((d > 0).sum()), worse=int((d < 0).sum()))
    print(f"\n{g}: n={len(ks)}  287gattn {a.mean():.4f}  284w1 {b.mean():.4f}  "
          f"diff {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    print(f"   paired t p={tp:.4f}   wilcoxon p={wp:.4f}   "
          f"gattn better on {int((d>0).sum())}/{len(d)} chains")

print(f"\ninteraction: the gattn-minus-w1 difference is {res['cryptic']['diff']:+.4f} on cryptic "
      f"and {res['preformed']['diff']:+.4f} on pre-formed")
json.dump(res, open(Path(__file__).resolve().parent / "p366_gattn.json", "w"), indent=1, default=float)
print("wrote p366_gattn.json")
