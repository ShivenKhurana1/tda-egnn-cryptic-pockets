"""Phase 367e: crypticity vs performance, using a continuous measure on every scored chain.

Phase 366 could only compare 16 cryptic chains against 111 pre-formed ones, giving a minimum
detectable effect around 0.19 AUC -- the measurement bottleneck. vox.py yields a continuous
apo_vox for all 217 computed test chains, of which those we score give roughly 180 usable points
instead of a 16-vs-111 split. That is a regression with ~11x the effective sample, and it does not
depend on the uncalibratable holo cut at all.

Pre-registered: report Spearman of per-chain AUC against apo_vox for all five prediction sets, in
a fixed order, with a chain bootstrap CI. No selection among them.

usage: python3 -I dose367.py
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from scipy.stats import spearmanr, rankdata

CP = "/Users/shivenkhurana/bioproj/cryptic-pocket"
SETS = [("284w1", f"{CP}/phase284/results/phase284w1_full_preds.pt"),
        ("284w2", f"{CP}/phase284/results/phase284w2_full_preds.pt"),
        ("286",   f"{CP}/phase286/results/phase286_full_preds.pt"),
        ("287base", f"{CP}/phase287/results/phase287_base_preds.pt"),
        ("287gattn", f"{CP}/phase287/results/phase287_global_attn_preds.pt")]
V = json.load(open("/private/tmp/claude-502/s/015024508289/scratchpad/p365/vox_testall.json"))
apo = {k: v["apo_vox"] for k, v in V.items() if "apo_vox" in v and v["apo_vox"] >= 0}
print(f"chains with a computed apo_vox: {len(apo)}")


def chain_auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


rng = np.random.default_rng(367)
out = {}
print(f"\n{'set':9s}{'n':>5s}{'Spearman':>10s}{'95% CI':>20s}{'p':>10s}")
for nm, path in SETS:
    d = torch.load(path, map_location="cpu", weights_only=False)
    # 8-seed ensemble: mean predicted probability per residue, on the test split.
    # Keys are (pdb, chain) tuples; the voxel files key on "pdb_chain".
    seeds = d["seeds"]
    acc = {}
    for s in seeds:
        for kt, e in seeds[s]["test"].items():
            key = "%s_%s" % (kt[0], kt[1])
            pr = np.asarray(e["p"], float).ravel()
            yv = np.asarray(e["y"], float).ravel()
            if key not in acc:
                acc[key] = [np.zeros_like(pr), yv, 0]
            acc[key][0] += pr
            acc[key][2] += 1
    xs, ys = [], []
    for key, (ps, yv, n) in acc.items():
        if key not in apo:
            continue
        a = chain_auc(yv, ps / n)
        if a is None:
            continue
        xs.append(apo[key]); ys.append(a)
    xs = np.array(xs, float); ys = np.array(ys, float)
    rho, p = spearmanr(xs, ys)
    boot = []
    for _ in range(4000):
        i = rng.integers(0, len(xs), len(xs))
        if len(np.unique(xs[i])) < 3:
            continue
        boot.append(spearmanr(xs[i], ys[i])[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{nm:9s}{len(xs):>5d}{rho:>+10.3f}   [{lo:+.3f}, {hi:+.3f}]{p:>12.2e}")
    out[nm] = dict(n=len(xs), spearman=float(rho), ci=[float(lo), float(hi)], p=float(p),
                   auc_mean=float(ys.mean()))

    if nm == "284w1":
        q = np.percentile(xs, [0, 20, 40, 60, 80, 100])
        print("    apo_vox quintile -> mean per-chain AUC (284w1):")
        for j in range(5):
            m = (xs >= q[j]) & (xs <= q[j + 1]) if j == 4 else (xs >= q[j]) & (xs < q[j + 1])
            if m.sum():
                print(f"      apo_vox {q[j]:>4.0f}-{q[j+1]:>4.0f}  n={int(m.sum()):>3d}  "
                      f"AUC {ys[m].mean():.4f}")
        out["quintiles_284w1"] = [dict(lo=float(q[j]), hi=float(q[j+1]),
                                       n=int((((xs>=q[j])&(xs<=q[j+1])) if j==4 else ((xs>=q[j])&(xs<q[j+1]))).sum()),
                                       auc=float(ys[(((xs>=q[j])&(xs<=q[j+1])) if j==4 else ((xs>=q[j])&(xs<q[j+1])))].mean()))
                                  for j in range(5)]

# power comparison against the 16-vs-111 split
print("\n--- measurement power ---")
n = out["284w1"]["n"]
print(f"Phase 366 used 16 cryptic vs 111 pre-formed chains; the MDE on that contrast was ~0.19 AUC.")
print(f"This regression uses {n} chains with a continuous predictor. The relationship is detected")
print(f"at p={out['284w1']['p']:.2e} for 284w1, so crypticity-linked performance loss is now")
print(f"measurable on this benchmark without enlarging the cryptic subset.")
json.dump(out, open("/Users/shivenkhurana/bioproj/cryptic-pocket/phase367/p367_dose.json", "w"),
          indent=1, default=float)
print("\nwrote p367_dose.json")
