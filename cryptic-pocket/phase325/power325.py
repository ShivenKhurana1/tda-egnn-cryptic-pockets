#!/usr/bin/env python3
"""Phase 325d: what the strictly-cryptic instrument can detect. Proteins labelled cryptic by the external benchmark's own rule: the 16
CryptoBench test proteins (main-site labels) and the 98 chains of its independent cryptic set (all cryptic by construction), 16 of them
with no training homolog. For each set: per-protein AUC of the deployed 8-seed ensemble with a protein bootstrap CI, and the paired 95%
CI half-width of two real comparisons: an inference-time change (deployed vs apo-only, same models) and a full retrain (Phase 322e GPU
vs Phase 324 CPU ensembles, same recipe; the noise floor for any change that retrains the model).
usage: power325.py <phase322e_all_preds.pt> <phase324_all_preds.pt>"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
CP = Path(__file__).resolve().parents[1]
A = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]
B = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["stack3"]["seeds"]
LAB = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))


def dep(v): return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)


def ens(S, split, k, how): return np.mean([(dep(S[s][split][k]) if how == "dep" else S[s][split][k]["p"]) for s in S], 0)


sets = {"test strict 16": ("test", [k for k in A[0]["test"] if LAB.get(f"{k[0]}_{k[1]}", {}).get("label") == "cryptic"], "y_main"),
        "benchmark cryptic 98": ("csb_cryptic", sorted(A[0]["csb_cryptic"]), "y")}
sets["both, 114"] = None
rng = np.random.default_rng(0)
rows = {}
for name, spec in sets.items():
    if spec is None: continue
    split, ks, yf = spec; R = []
    for k in ks:
        y = A[0][split][k][yf].astype(int)
        if "eval_mask" in A[0][split][k]: m = A[0][split][k]["eval_mask"].astype(bool)
        else: m = np.ones(len(y), bool)
        if not 0 < y[m].sum() < m.sum(): continue
        R.append([roc_auc_score(y[m], ens(S, split, k, h)[m]) for S, h in ((A, "dep"), (A, "apo"), (B, "dep"))])
    rows[name] = np.array(R)
rows["both, 114"] = np.concatenate([rows["test strict 16"], rows["benchmark cryptic 98"]])


def ci(x):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


for name, R in rows.items():
    lo, hi = ci(R[:, 0]); d1 = R[:, 0] - R[:, 1]; d2 = R[:, 2] - R[:, 0]; c1 = ci(d1); c2 = ci(d2)
    print(f"{name:22s} n={len(R):3d} | per-protein AUC {R[:, 0].mean():.3f} (95% CI {lo:.3f}-{hi:.3f}, half-width {(hi - lo) / 2:.3f})"
          f" | deployed - apo {d1.mean():+.4f} (CI {c1[0]:+.4f} to {c1[1]:+.4f}) | retrain 324 - 322e {d2.mean():+.4f} (CI {c2[0]:+.4f} to {c2[1]:+.4f})")
