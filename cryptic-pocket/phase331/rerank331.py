#!/usr/bin/env python3
"""Phase 331b: learned pocket ranker. Target (set before any ranker result): success@3 on the 114 strictly cryptic proteins, Phase 327
definition unchanged (a top-3 pocket centre within 8 A of the site centre); baseline = Phase 327 tool (K 30, summed-probability order),
strict 0.693. Pre-registered:
  Grid: candidates K in {60, 100} (top 10 pockets each) x features {P probability only; A = P + head + burial + composition (standalone);
        B = A + P2Rank} x model {logistic (standardised, C 1); gradient boosting (depth 3, 200 iterations, learning rate 0.05)}.
        Pointwise, label = hit. Variants AH / BH add the head distance; the benchmark set has no head centre, so they are scored on
        CV and test other only and cannot be the selected configuration. Also the head-centre order alone (closest to the localization-head centre first).
  Selection: 5-fold CV over the 760 CV chains (folds by chain, seed 0), success@3. The best configuration is adopted only if its CV
        success@3 beats the baseline's CV 0.699 by >= 0.02, and among configurations within 0.005 of the best, the standalone one (no
        P2Rank) is preferred.
  Report once: fitted on all CV chains, success@1 and @3 on test other and strict, paired protein bootstrap vs the baseline.
usage: rerank331.py <p331_feats.pkl> <p327_records.pkl>"""
import pickle, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase327"))
A = sys.argv[1:]; sys.argv = sys.argv[:1] + [A[1]]
from pockets327 import pockets, judge, G as G327  # noqa: E402
T = pickle.load(open(A[0], "rb")); GROUPS = ("cv", "test other", "strict")
G = {g: [t for t in T if t["group"] == g] for g in GROUPS}
BASE = {r["key"]: [j["dcc"] <= 8 for j in judge(r, pockets(r["p"], r["cen"], "grow", 30, 12.0))] for g in GROUPS for r in G327[g]}
P = ["lsum", "mean", "max", "lsize", "rank", "rel"]
FA = P + ["vox", "vox_atom", "depth", "nbr", "hyd", "aro", "chg", "pol", "gly"]
FS = {"P": P, "A": FA, "B": FA + ["p2r_mean", "p2r_max"], "AH": FA + ["head"], "BH": FA + ["p2r_mean", "p2r_max", "head"]}
MODELS = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
          "gbm": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, random_state=0)}


def xy(ts, K, cols):
    X = np.array([[p["f"][c] for c in cols] for t in ts for p in t["pockets"][K]]); y = np.array([p["hit"] for t in ts for p in t["pockets"][K]], int)
    return X, y


def hits_ranked(ts, K, cols, m):
    out = []
    for t in ts:
        ps = t["pockets"][K]
        if not ps: out.append([]); continue
        s = m.predict_proba(np.array([[p["f"][c] for c in cols] for p in ps]))[:, 1]
        out.append([ps[i]["hit"] for i in np.argsort(-s, kind="stable")])
    return out


def succ(H, k): return np.array([any(h[:k]) for h in H], float)


cv = G["cv"]; base_cv = succ([BASE[t["key"]] for t in cv], 3).mean()
print(f"baseline (K30 summed order) CV success@3 {base_cv:.3f}; adopt bar {base_cv + 0.02:.3f}")
for K in (60, 100):
    H = [[p["hit"] for p in sorted(t["pockets"][K], key=lambda p: p["f"]["head"])] for t in cv]
    print(f"  head-centre order K={K}: CV success@1 {succ(H, 1).mean():.3f} @3 {succ(H, 3).mean():.3f}")
res = {}
for K in (60, 100):
    for fs, cols in FS.items():
        for mn, mk in MODELS.items():
            H = [None] * len(cv)
            for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(len(cv))):
                m = mk().fit(*xy([cv[i] for i in tr], K, cols))
                for i, h in zip(te, hits_ranked([cv[i] for i in te], K, cols, m)): H[i] = h
            res[(K, fs, mn)] = (succ(H, 1).mean(), succ(H, 3).mean())
            print(f"  K={K:3d} features {fs} {mn:8s} CV success@1 {res[(K, fs, mn)][0]:.3f} @3 {res[(K, fs, mn)][1]:.3f}")
top = max(v[1] for c, v in res.items() if "H" not in c[1])
pick = sorted([c for c in res if "H" not in c[1] and res[c][1] >= top - 0.005], key=lambda c: (c[1] == "B", -res[c][1]))[0]
print(f"SELECTED {pick}: CV success@3 {res[pick][1]:.3f} ({'ADOPT' if res[pick][1] >= base_cv + 0.02 else 'below the bar, not adopted'})")
K, fs, mn = pick; m = MODELS[mn]().fit(*xy(cv, K, FS[fs]))
rng = np.random.default_rng(0)
for g in ("test other", "strict"):
    H = hits_ranked(G[g], K, FS[fs], m); b = [BASE[t["key"]] for t in G[g]]
    for k in (1, 3):
        d = succ(H, k) - succ(b, k); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"  {g:10s} success@{k}: ranker {succ(H, k).mean():.3f} vs baseline {succ(b, k).mean():.3f}, {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
pickle.dump(dict(pick=pick, model=m, cols=FS[fs]), open(Path(__file__).with_name("ranker331.pkl"), "wb"))
