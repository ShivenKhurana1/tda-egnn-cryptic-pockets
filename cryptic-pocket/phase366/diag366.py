"""Phase 366: diagnose the cryptic/pre-formed gap. Is it a property of one checkpoint or of the
problem? Does architectural fusion help? Does performance fall off smoothly with how closed the
apo pocket is? Uses main-site labels, matching the external crypticity benchmark's protocol.

usage: python3 -I diag366.py    (run from phase366/)
"""
import json, os
from pathlib import Path
import numpy as np, torch
from scipy.stats import rankdata, spearmanr

CP = Path(__file__).resolve().parent.parent
L = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))
ARMS = [("284w1", "phase284/results/phase284w1_full_preds.pt"),
        ("284w2", "phase284/results/phase284w2_full_preds.pt"),
        ("286", "phase286/results/phase286_full_preds.pt"),
        ("287base", "phase287/results/phase287_base_preds.pt"),
        ("287gattn", "phase287/results/phase287_global_attn_preds.pt")]


def auc(p, y):
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0: return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6); return np.log(x / (1 - x))


P, Y = {}, {}
for name, rel in ARMS:
    S = torch.load(CP / rel, map_location="cpu", weights_only=False)["seeds"]
    for k in sorted(S[0]["test"]):
        key = f"{k[0]}_{k[1]}"
        P.setdefault(name, {})[key] = np.mean([S[s]["test"][k]["p"] for s in S], 0).astype(float)
        Y[key] = S[0]["test"][k]["y"].astype(int)       # main-site labels
names = [n for n, _ in ARMS]
KEYS = sorted(set.intersection(*[set(P[n]) for n in names]))
P["fusion"] = {k: np.mean([logit(P[n][k]) for n in names], 0) for k in KEYS}
MODELS = names + ["fusion"]

grp = {g: [k for k in KEYS if L.get(k, {}).get("label") == g] for g in ("cryptic", "preformed")}
grp["unlabelled"] = [k for k in KEYS if L.get(k, {}).get("label") is None and k in L]
usable = {g: [k for k in v if 0 < Y[k].sum() < len(Y[k])] for g, v in grp.items()}
print("test chains with predictions:", len(KEYS))
for g in ("cryptic", "preformed", "unlabelled"):
    n_res = sum(len(Y[k]) for k in usable[g]); n_pos = sum(int(Y[k].sum()) for k in usable[g])
    print(f"  {g:11s} {len(grp[g]):3d} labelled, {len(usable[g]):3d} usable | "
          f"{n_res:6d} residues, {n_pos:4d} positive ({n_pos/max(n_res,1)*100:.2f}%)")

print(f"\n{'model':10s} " + " ".join(f"{g[:9]:>18s}" for g in ("cryptic", "preformed")) + "   gap")
print(f"{'':10s} " + " ".join(f"{'macro':>8s}{'pooled':>10s}" for _ in range(2)))
rows = []
for mn in MODELS:
    out = {}
    for g in ("cryptic", "preformed"):
        ks = usable[g]
        out[g + "_macro"] = float(np.nanmean([auc(P[mn][k], Y[k]) for k in ks]))
        pc = np.concatenate([P[mn][k] for k in ks]); yc = np.concatenate([Y[k] for k in ks])
        out[g + "_pooled"] = float(auc(pc, yc))
    gap = out["preformed_macro"] - out["cryptic_macro"]
    rows.append(dict(model=mn, gap=gap, **out))
    print(f"{mn:10s} {out['cryptic_macro']:8.4f}{out['cryptic_pooled']:10.4f} "
          f"{out['preformed_macro']:8.4f}{out['preformed_pooled']:10.4f}   {gap:+.4f}")

# dose-response: does per-chain AUC track how closed the apo pocket is?
print("\n--- dose-response over all labelled chains (fusion) ---")
lab = [k for k in KEYS if k in L and L[k]["label"] is not None and 0 < Y[k].sum() < len(Y[k])]
av = np.array([L[k]["apo_vox"] for k in lab], float)
ac = np.array([auc(P["fusion"][k], Y[k]) for k in lab])
rho, pv = spearmanr(av, ac)
print(f"n={len(lab)}  Spearman(apo_vox, per-chain AUC) = {rho:+.3f}  p={pv:.2e}")
for lo, hi in ((0, 1), (1, 31), (31, 60), (60, 120), (120, 10 ** 9)):
    m = (av >= lo) & (av < hi)
    if m.sum():
        print(f"  apo_vox [{lo:4d},{hi if hi<10**9 else 'inf'}): n={int(m.sum()):3d}  "
              f"mean AUC {ac[m].mean():.4f}")

print("\n--- per-chain AUC on the cryptic chains (fusion) ---")
for k in sorted(usable["cryptic"], key=lambda x: L[x]["apo_vox"]):
    a = auc(P["fusion"][k], Y[k])
    print(f"  {k:8s} {L[k]['uniprot']:12s} apo_vox {L[k]['apo_vox']:3d} holo_vox {L[k]['holo_vox']:4d}"
          f"  pos {int(Y[k].sum()):3d}/{len(Y[k]):4d}  AUC {a:.4f}")

json.dump(dict(groups={g: dict(labelled=len(grp[g]), usable=len(usable[g])) for g in grp},
               models=rows, dose=dict(rho=float(rho), p=float(pv)),
               per_chain={k: float(auc(P["fusion"][k], Y[k])) for k in usable["cryptic"]}),
          open(Path(__file__).resolve().parent / "p366_diag.json", "w"), indent=1, default=float)
print("\nwrote p366_diag.json")
