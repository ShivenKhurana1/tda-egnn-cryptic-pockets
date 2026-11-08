"""Phase 323 selection step (CV only; see the README entry). Grid over structure-set weights on the Phase 322b CV predictions, criterion =
pooled PR of the 8-seed ensemble over all 760 chains. Families: A = class means (apo, mean of PDB siblings, AlphaFold model) renormalised
over the classes present; B = per structure (apo w_a, each sibling w_s, model w_m). Prints the deployed equal mean (B, 1/3 each), the best of
each family and the futility verdict (gain < 0.002 -> FUTILE).
usage: python3 explore323_cv.py <phase322b_cv_preds.pt> <out_prefix>"""
import sys, json, itertools
import numpy as np, torch
from sklearn.metrics import average_precision_score
P = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A = P["preds"]["stack3"]; OUT = sys.argv[2]
SEEDS = sorted(A); K = sorted(A[SEEDS[0]]); Y = np.concatenate([A[SEEDS[0]][k]["y"] for k in K])
AFC = [k for k in K if len(A[SEEDS[0]][k]["pa"])]; NOSIB = [k for k in K if not len(A[SEEDS[0]][k]["ps"])]; PRI = [k for k in AFC if k in NOSIB]
idx = {}; o = 0
for k in K: n = len(A[SEEDS[0]][k]["y"]); idx[k] = slice(o, o + n); o += n
def comb(v, w, fam):
    wa, ws, wm = w; apo = v["p"].astype(np.float32); ps = v["ps"].astype(np.float32); pa = v["pa"].astype(np.float32)
    if fam == "A":
        parts, wts = [apo], [wa]
        if len(ps): parts.append(ps.mean(0)); wts.append(ws)
        if len(pa): parts.append(pa.mean(0)); wts.append(wm)
        wts = np.array(wts, np.float32)
        if wts.sum() == 0: return apo
        return np.tensordot(wts / wts.sum(), np.stack(parts), 1)
    num = wa * apo + (ws * ps.sum(0) if len(ps) else 0) + (wm * pa.sum(0) if len(pa) else 0); den = wa + ws * len(ps) + wm * len(pa)
    return apo if den == 0 else num / den
def ensemble(w, fam):
    out = np.zeros(len(Y), np.float32)
    for s in SEEDS:
        for k in K: out[idx[k]] += comb(A[s][k], w, fam)
    return out / len(SEEDS)
def sub(ks): m = np.zeros(len(Y), bool); [m.__setitem__(idx[k], True) for k in ks]; return m
MASKS = {"all": sub(K), "model": sub(AFC), "primary": sub(PRI)}
def score(pred): return {t: float(average_precision_score(Y[m], pred[m])) for t, m in MASKS.items()}
grid = [(a / 20, s / 20, m / 20) for a in range(21) for s in range(21) for m in range(21) if a + s + m == 20]
base = score(ensemble((1, 1, 1), "B")); print(f"deployed equal mean (B 1:1:1): " + " ".join(f"{t} {v:.4f}" for t, v in base.items()))
R = []
for fam in ("A", "B"):
    for w in grid:
        sc = score(ensemble(w, fam)); R.append(dict(fam=fam, w=w, **sc))
R.sort(key=lambda r: -r["all"])
print("top 12 by pooled PR over all 760 chains:")
for r in R[:12]: print(f"  {r['fam']} w_apo {r['w'][0]:.2f} w_sib {r['w'][1]:.2f} w_model {r['w'][2]:.2f}: all {r['all']:.4f} ({r['all']-base['all']:+.4f})  model {r['model']:.4f}  primary {r['primary']:.4f}")
for fam in ("A", "B"):
    b = max((r for r in R if r["fam"] == fam), key=lambda r: r["all"]); print(f"best family {fam}: w {b['w']} all {b['all']:.4f} ({b['all']-base['all']:+.4f})")
best = R[0]; gain = best["all"] - base["all"]
# per-seed consistency of the chosen weights vs the equal mean
ps_ = []
for s in SEEDS:
    e = np.zeros(len(Y), np.float32); d = np.zeros(len(Y), np.float32)
    for k in K: e[idx[k]] = comb(A[s][k], best["w"], best["fam"]); d[idx[k]] = comb(A[s][k], (1, 1, 1), "B")
    ps_.append((average_precision_score(Y, e), average_precision_score(Y, d)))
ps_ = np.array(ps_); print(f"per-seed (chosen vs equal mean): {ps_[:,0].mean():.4f} vs {ps_[:,1].mean():.4f}, up {(ps_[:,0] > ps_[:,1]).sum()}/{len(SEEDS)}")
verdict = "FUTILE (gain < 0.002): the equal mean stays, nothing runs on test" if gain < 0.002 else "PROCEED to the test confirmation with these weights"
print(f"chosen: family {best['fam']} w {best['w']}, CV gain {gain:+.4f} -> {verdict}")
json.dump(dict(base=base, best=best, gain=gain, verdict=verdict, per_seed=ps_.tolist(), grid=R), open(OUT + "_summary.json", "w"), indent=1)
