"""Phase 370d: within csb98 alone, does training homology survive adjustment?

homol370.py found clean 0.738 (n=16) vs has-homolog 0.870 (n=82), -0.133 [-0.226, -0.041].
This checks that it is not a proxy for label density, chain length or crypticity severity, using
only the 98 csb chains so there is no cohort confound at all.

usage: python3 -I model370.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

CP = "/Users/shivenkhurana/bioproj/cryptic-pocket"
HOM = {k.lower(): v for k, v in
       json.load(open(CP + "/phase277/results/phase277c_homology.json"))["csb_leak"].items()}
J = json.load(open(CP + "/phase369/p369_csb98.json"))
BEN = {"%s_%s" % (r["apo"].lower(), r["apo_chain"]): r
       for r in json.load(open(CP + "/phase276/cryptic_benchmark.json")) if r["label"] == "cryptic"}
rows = []
for k, v in J["chains"].items():
    if v.get("auc") is None or k.lower() not in HOM or k not in BEN:
        continue
    rows.append((v["auc"], 1.0 if HOM[k.lower()] else 0.0, v["n_pos"] / v["n_res"],
                 np.log(v["n_res"]), float(BEN[k]["apo_voxels"])))
A = np.array(rows, float)
print("chains in model: %d (homolog %d, clean %d)"
      % (len(A), int(A[:, 1].sum()), int((A[:, 1] == 0).sum())))
y = A[:, 0]
X = np.column_stack([np.ones(len(A)), A[:, 1], A[:, 2], A[:, 3], A[:, 4]])
names = ["intercept", "has training homolog", "positive rate", "log(chain length)", "apo_voxels"]
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
rng = np.random.default_rng(370)
bb = []
for _ in range(20000):
    i = rng.integers(0, len(A), len(A))
    if len(np.unique(X[i][:, 1])) < 2:
        continue
    b, *_ = np.linalg.lstsq(X[i], y[i], rcond=None); bb.append(b)
bb = np.array(bb)
print("\nauc ~ homolog + positive rate + log(length) + apo_voxels, on csb98 only")
for j, nm in enumerate(names):
    lo, hi = np.percentile(bb[:, j], [2.5, 97.5])
    flag = "" if lo < 0 < hi else "   <- interval excludes zero"
    print("  %-22s %+.4f  95%% CI [%+.4f, %+.4f]%s" % (nm, beta[j], lo, hi, flag))
jh = names.index("has training homolog")
lo, hi = np.percentile(bb[:, jh], [2.5, 97.5])
print("\nhomology effect, adjusted: %+.4f [%+.4f, %+.4f] -> %s"
      % (beta[jh], lo, hi, "survives" if not (lo < 0 < hi) else "does NOT survive"))
json.dump(dict(n=len(A), beta={names[j]: float(beta[j]) for j in range(len(names))},
               homolog_ci=[float(lo), float(hi)]),
          open(CP + "/phase370/p370_model.json", "w"), indent=1, default=float)
print("wrote p370_model.json")
