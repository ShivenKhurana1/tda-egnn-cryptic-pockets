"""Phase 369b: analyse the csb98 per-chain output once the Kaggle run lands.

Checks the pre-registered gates, puts an interval on the per-protein figure that Phases 321-324
left as a bare number, and then asks the question Phase 367's correction raised: is the per-chain
AUC distribution on these 98 independent cryptic proteins actually different from the one on
CryptoBench's 17 strict cryptic chains, and does crypticity predict performance *within* csb98?

usage: python3 -I analyse369.py <p369_csb98.json>
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from scipy.stats import spearmanr, mannwhitneyu, rankdata

CP = "/Users/shivenkhurana/bioproj/cryptic-pocket"
D = json.load(open(sys.argv[1]))
ch = D["chains"]
ok = {k: v for k, v in ch.items() if v.get("auc") is not None}
err = {k: v for k, v in ch.items() if "error" in v}
print("chains scored %d, failed %d" % (len(ok), len(err)))
for k, v in list(err.items())[:6]:
    print("   %-9s %s" % (k, v["error"][:90]))

n_res = sum(v["n_res"] for v in ok.values())
n_pos = sum(v["n_pos"] for v in ok.values())
ally = [b for v in ok.values() for b in v["y"]]
allp = [b for v in ok.values() for b in v["p"]]
y = np.asarray(ally, float); p = np.asarray(allp, float)
n1 = y.sum(); n0 = len(y) - n1
pooled = float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
aucs = np.array([v["auc"] for v in ok.values()], float)
per_prot = float(aucs.mean())

print("\n--- pre-registered gates, against the recorded Phase 324 aggregates ---")
g = [("residues  %6d" % n_res, n_res == 21666, "21666"),
     ("positives %6d" % n_pos, n_pos == 1523, "1523"),
     ("pooled ROC %.4f" % pooled, abs(pooled - 0.8669) <= 0.005, "0.8669 +- 0.005")]
for txt, passed, want in g:
    print("   %-22s expected %-16s %s" % (txt, want, "PASS" if passed else "FAIL"))
ALL_PASS = all(x[1] for x in g)
print("   -> %s" % ("ALL GATES PASSED: the per-chain numbers are comparable to the recorded run"
                    if ALL_PASS else
                    "GATE FAILURE: per-chain numbers are NOT established as comparable"))

rng = np.random.default_rng(369)
boot = np.array([aucs[rng.integers(0, len(aucs), len(aucs))].mean() for _ in range(20000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print("\nper-protein ROC-AUC %.4f, 95%% CI [%.4f, %.4f]  (recorded 0.8483, no interval)"
      % (per_prot, lo, hi))
print("per-chain AUC spread: median %.3f, IQR %.3f-%.3f, min %.3f, max %.3f"
      % (np.median(aucs), *np.percentile(aucs, [25, 75]), aucs.min(), aucs.max()))
print("chains below 0.5 (worse than chance): %d of %d" % (int((aucs < 0.5).sum()), len(aucs)))

# ---- crypticity within csb98, using the benchmark's own published voxel counts ----
B = json.load(open(CP + "/phase276/cryptic_benchmark.json"))
vox = {"%s_%s" % (r["apo"].lower(), r["apo_chain"]): r for r in B if r["label"] == "cryptic"}
xs = np.array([vox[k]["apo_voxels"] for k in ok if k in vox], float)
ys = np.array([ok[k]["auc"] for k in ok if k in vox], float)
rho, pv = spearmanr(xs, ys)
print("\n--- does crypticity predict performance WITHIN csb98? ---")
print("apo_voxels vs per-chain AUC: Spearman %+.3f (p=%.3f) on %d chains" % (rho, pv, len(xs)))
print("   note the range is narrow by construction: apo_voxels 0-30, median %.0f" % np.median(xs))
z = xs == 0
if z.sum() >= 5:
    print("   apo_voxels == 0 (n=%d): mean AUC %.4f | apo_voxels > 0 (n=%d): mean AUC %.4f"
          % (int(z.sum()), ys[z].mean(), int((~z).sum()), ys[~z].mean()))

# ---- csb98 against CryptoBench's strict cryptic chains ----
L = json.load(open(CP + "/phase276/phase276a_crypticity_labels.json"))
cb16 = {k for k, v in L.items() if v.get("label") == "cryptic"}
d = torch.load(CP + "/phase284/results/phase284w1_full_preds.pt", map_location="cpu",
               weights_only=False)
acc = {}
for s in d["seeds"]:
    for kt, e in d["seeds"][s]["test"].items():
        key = "%s_%s" % (kt[0], kt[1])
        pr = np.asarray(e["p"], float).ravel()
        if key not in acc:
            acc[key] = [np.zeros_like(pr), np.asarray(e["y"], float).ravel(), 0]
        acc[key][0] += pr; acc[key][2] += 1
cb = []
for k in cb16:
    if k not in acc: continue
    ps, yv, n = acc[k]
    a = ps / n
    m1 = yv.sum(); m0 = len(yv) - m1
    if m1 and m0:
        cb.append(float((rankdata(a)[yv == 1].sum() - m1 * (m1 + 1) / 2) / (m1 * m0)))
cb = np.array(cb)
print("\n--- csb98 vs CryptoBench strict cryptic, per-chain AUC ---")
print("csb98          n=%3d  mean %.4f  median %.4f" % (len(ys), ys.mean(), np.median(ys)))
print("CryptoBench    n=%3d  mean %.4f  median %.4f  (284w1 8-seed, not the released stack3)"
      % (len(cb), cb.mean(), np.median(cb)))
if len(cb) >= 5:
    u = mannwhitneyu(ys, cb, alternative="two-sided")
    diff = ys.mean() - cb.mean()
    bd = np.array([ys[rng.integers(0, len(ys), len(ys))].mean()
                   - cb[rng.integers(0, len(cb), len(cb))].mean() for _ in range(20000)])
    dlo, dhi = np.percentile(bd, [2.5, 97.5])
    print("difference %+.4f, 95%% CI [%+.4f, %+.4f], Mann-Whitney p=%.4f"
          % (diff, dlo, dhi, u.pvalue))
    print("   -> %s" % ("the two cohorts differ" if dlo > 0 or dhi < 0 else
                        "the interval includes zero: not established"))

json.dump(dict(n_scored=len(ok), n_res=n_res, n_pos=n_pos, pooled_roc=pooled,
               per_protein_roc=per_prot, per_protein_ci=[float(lo), float(hi)],
               gates_passed=bool(ALL_PASS),
               within_csb98_spearman=float(rho), within_csb98_p=float(pv),
               cb16_mean=float(cb.mean()) if len(cb) else None,
               per_chain={k: ok[k]["auc"] for k in ok}),
          open(os.path.join(CP, "phase369/p369_analysis.json"), "w"), indent=1, default=float)
print("\nwrote p369_analysis.json")
