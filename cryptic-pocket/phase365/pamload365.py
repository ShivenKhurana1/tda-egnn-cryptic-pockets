"""Reproduce PAM's published pooled AUC from its per-residue fold-context files, to establish how
the four contexts combine. Data dir passed as argv[1]; this script lives outside it."""
import sys, json, os
import numpy as np
from scipy.stats import rankdata
FE1 = os.path.join(sys.argv[1], "build/ftemb_stack/fe1")

def auc(p, y):
    npos = int(y.sum()); nneg = len(y) - npos
    r = rankdata(p)
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)

def ap(p, y):
    o = np.argsort(-p, kind="mergesort"); yt = y[o]
    tp = np.cumsum(yt); fp = np.cumsum(1 - yt)
    return float(np.sum(np.diff(np.r_[0.0, tp / yt.sum()]) * (tp / (tp + fp))))

ks = {}
for k in range(4):
    d = json.load(open(os.path.join(FE1, f"ft117_k{k}_test.json")))
    key = [f"{a}|{c}|{s}|{i}" for a, c, s, i in zip(d["apo_id"], d["chain"], d["seq_id"], d["icode"])]
    ks[k] = dict(key=key, y=np.array([int(v) for v in d["y"]]),
                 s=np.array([float(v) for v in d["score"]]))
    print(f"k{k}: n={len(key)} pos={int(ks[k]['y'].sum())} auc={auc(ks[k]['s'], ks[k]['y']):.5f}")

assert all(ks[k]["key"] == ks[0]["key"] for k in ks), "key order differs across folds"
assert all((ks[k]["y"] == ks[0]["y"]).all() for k in ks), "labels differ across folds"
y = ks[0]["y"]
mean_s = np.mean([ks[k]["s"] for k in range(4)], 0)
print(f"\nmean of 4 contexts: n={len(y)} pos={int(y.sum())} AUC={auc(mean_s, y):.5f} AUPRC={ap(mean_s, y):.5f}")
print(f"published CB-records pooled: AUC 0.903007 AUPRC 0.423508")
np.save("/private/tmp/claude-502/s/015024508289/scratchpad/p365/pam_score.npy", mean_s)
np.save("/private/tmp/claude-502/s/015024508289/scratchpad/p365/pam_y.npy", y)
json.dump(ks[0]["key"], open("/private/tmp/claude-502/s/015024508289/scratchpad/p365/pam_key.json", "w"))
print("saved pam_score.npy / pam_y.npy / pam_key.json")
