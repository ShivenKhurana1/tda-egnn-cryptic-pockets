#!/usr/bin/env python3
"""Phase 329: calibrated outputs for the public tool (no retraining). The tool reports the deployed probability (mean over structures,
then seeds) of the released Phase 324 models. Pre-registered:
  Residue calibrator, isotonic on residue labels y (CryptoBench union, the training label):
    primary  fitted on the 760 held-out CV chains, deployed predictions (Phase 322b; deployment-matched as Phase 306 requires)
    compare  fitted on the 60 validation chains of the released models (apo chain only, the only form saved)
  Reported on the released models' deployed test predictions (182 chains): ECE (15 equal bins), Brier, and that ranking is unchanged.
  Pocket confidence: isotonic P(pocket centre within 8 A of the labelled site | summed probability) fitted on CV pockets (Phase 327
  grouping, top 3 per chain), reported on test pockets as ECE and reliability by bin. Labelled-site hits undercount real sites (Phase
  326), so the number is a lower bound and is named that way in the tool.
  Deviation recorded after the first run: both isotonic fits ended in a step to 1.0 resting on a handful of CV points (residues p >= 0.987,
  pockets score >= 21.7). The tail is pooled: above the lowest x with at least N CV samples beyond it (N = 1000 residues, 50 pockets) the
  curve is the pooled observed rate of those samples, never below the curve just under it.
usage: calib329.py <phase324_all_preds.pt> <phase322b_cv_preds.pt> <p327_records.pkl> <out.json>"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase327"))
A, ARGS = sys.argv[1:], sys.argv; sys.argv = sys.argv[:1] + [A[2]]
from pockets327 import pockets, judge  # noqa: E402
E = torch.load(A[0], map_location="cpu", weights_only=False)["stack3"]["seeds"]
V = torch.load(A[1], map_location="cpu", weights_only=False)["preds"]["stack3"]
REC = pickle.load(open(A[2], "rb"))


def dep(v): return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)


class Pooled:
    def __init__(self, iso, x, y, n):
        xs = np.sort(x); t = xs[-n]; tail = float(np.asarray(y)[x >= t].mean())
        X, Y = iso.X_thresholds_, iso.y_thresholds_.copy(); keep = X < t
        below = float(Y[keep][-1]) if keep.any() else 0.0
        self.X_thresholds_ = np.append(X[keep], t); self.y_thresholds_ = np.append(Y[keep], max(tail, below))
    def predict(self, q): return np.interp(np.asarray(q, float), self.X_thresholds_, self.y_thresholds_)


def ece(p, y, n=15):
    b = np.minimum((p * n).astype(int), n - 1)
    return sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(n) if (b == i).any())


cvp = np.concatenate([np.mean([np.concatenate([V[s][k]["p"][None], V[s][k]["ps"].astype(np.float32), V[s][k]["pa"].astype(np.float32)]).mean(0)
                               for s in range(8)], 0) for k in sorted(V[0])])
cvy = np.concatenate([V[0][k]["y"] for k in sorted(V[0])]).astype(int)
vk = sorted(E[0]["val"]); vp = np.concatenate([np.mean([E[s]["val"][k]["p"] for s in E], 0) for k in vk]); vy = np.concatenate([E[0]["val"][k]["y"] for k in vk]).astype(int)
tk = sorted(E[0]["test"]); tp = np.concatenate([np.mean([dep(E[s]["test"][k]) for s in E], 0) for k in tk]); ty = np.concatenate([E[0]["test"][k]["y"] for k in tk]).astype(int)
print(f"residues: CV {len(cvy)} (pos {cvy.mean():.3f}), val {len(vy)} (pos {vy.mean():.3f}), test {len(ty)} (pos {ty.mean():.3f})")
cal = {"CV deployed (primary)": Pooled(IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(cvp, cvy), cvp, cvy, 1000),
       "val apo-only": Pooled(IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(vp, vy), vp, vy, 1000)}
print(f"test raw:                 ECE {ece(tp, ty):.4f}  Brier {brier_score_loss(ty, tp):.4f}  ROC {roc_auc_score(ty, tp):.4f}")
for n, c in cal.items():
    q = c.predict(tp); print(f"test {n:22s}: ECE {ece(q, ty):.4f}  Brier {brier_score_loss(ty, q):.4f}  ROC {roc_auc_score(ty, q):.4f} (ties from the step function)")
c = cal["CV deployed (primary)"]
print("reliability on test, primary (bin: mean calibrated -> observed, n):")
q = c.predict(tp)
for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, .7), (.7, 1.01)):  # calibrated bins
    m = (q >= lo) & (q < hi)
    if m.any(): print(f"  [{lo:.2f}, {hi:.2f})  {q[m].mean():.3f} -> {ty[m].mean():.3f}  n={m.sum()}")
thr = 0.75; print(f"raw threshold {thr} maps to calibrated {float(c.predict([thr])[0]):.3f}")

# pocket confidence
def prow(rs):
    x, h = [], []
    for r in rs:
        pk = pockets(r["p"], r["cen"], "grow", 30, 12.0)[:3]
        for q_, j in zip(pk, judge(r, pk)): x.append(q_["score"]); h.append(j["dcc"] <= 8)
    return np.array(x), np.array(h, int)
xc, hc = prow([r for r in REC if r["group"] == "cv"]); xt, ht = prow([r for r in REC if r["group"] != "cv"])
pc = Pooled(IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1, increasing=True).fit(xc, hc), xc, hc, 50); qt = pc.predict(xt)
print(f"\npockets: CV {len(xc)} (hit {hc.mean():.3f}), test+strict {len(xt)} (hit {ht.mean():.3f}); test ECE {ece(qt, ht, 10):.4f}")
for lo, hi in ((0, .2), (.2, .4), (.4, .5), (.5, .6), (.6, 1.01)):
    m = (qt >= lo) & (qt < hi)
    if m.any(): print(f"  [{lo:.1f}, {hi:.1f})  {qt[m].mean():.3f} -> {ht[m].mean():.3f}  n={m.sum()}")
json.dump(dict(residue=dict(x=c.X_thresholds_.tolist(), y=c.y_thresholds_.tolist()), pocket=dict(x=pc.X_thresholds_.tolist(), y=pc.y_thresholds_.tolist())),
          open(A[3], "w"))
print("residue tail", c.X_thresholds_[-1], c.y_thresholds_[-1], "| pocket tail", pc.X_thresholds_[-1], pc.y_thresholds_[-1]); print("wrote", A[3])
