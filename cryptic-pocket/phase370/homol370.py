"""Phase 370c: is the cryptic gap training homology?

cmp370/explain370 ruled out label density and chain length: matching removed none of the +0.213 gap
and the cohort term survived at -0.196 [-0.355, -0.045]. The remaining structural asymmetry is
leakage. CryptoBench's test chains are held out of training by CryptoBench's own clustering, so
they have no training homolog by construction. The csb98 cohort was never deduplicated against
training, and phase277c_homology.json records per-chain leak flags for exactly this cohort
(mmseqs2, 30% identity, 80% coverage, cov-mode 1 -- this project's standard).

With per-chain AUCs now in hand for all 98, the clean subset can be compared to CryptoBench's 16
directly, both homolog-free, instead of relying on the recorded aggregates.

usage: python3 -I homol370.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from scipy.stats import rankdata, mannwhitneyu

CP = "/Users/shivenkhurana/bioproj/cryptic-pocket"
HOM = json.load(open(CP + "/phase277/results/phase277c_homology.json"))["csb_leak"]
J = json.load(open(CP + "/phase369/p369_csb98.json"))
CSB = {k: v for k, v in J["chains"].items() if v.get("auc") is not None}
L = json.load(open(CP + "/phase276/phase276a_crypticity_labels.json"))
CB16 = {k for k, v in L.items() if v.get("label") == "cryptic"}

print("leak map covers %d chains" % len(HOM))
# the map keys the PDB id in upper case ("1GOU_A"); the prediction files use lower case
HOM = {k.lower(): v for k, v in HOM.items()}
clean, leaked, unknown = [], [], []
for k, v in CSB.items():
    if k.lower() not in HOM:
        unknown.append(k); continue
    (leaked if HOM[k.lower()] else clean).append(v["auc"])
if not clean or not leaked:
    sys.exit("ABORT: leak map matched %d clean / %d leaked of %d chains -- key mismatch, "
             "refusing to report a comparison from empty groups"
             % (len(clean), len(leaked), len(CSB)))
print("csb98 split: %d homology-clean, %d with a training homolog, %d not in the map"
      % (len(clean), len(leaked), len(unknown)))
if unknown:
    print("   not in map:", unknown[:8])
clean = np.array(clean); leaked = np.array(leaked)

d = torch.load(CP + "/phase284/results/phase284w1_full_preds.pt", map_location="cpu",
               weights_only=False)
acc = {}
for s in d["seeds"]:
    for kt, e in d["seeds"][s]["test"].items():
        k = "%s_%s" % (kt[0], kt[1])
        pr = np.asarray(e["p"], float).ravel()
        if k not in acc:
            acc[k] = [np.zeros_like(pr), np.asarray(e["y"], float).ravel(), 0]
        acc[k][0] += pr; acc[k][2] += 1
cb = []
for k in sorted(CB16):
    if k not in acc: continue
    ps, yv, n = acc[k]; p = ps / n
    n1 = yv.sum(); n0 = len(yv) - n1
    if n1 and n0:
        cb.append(float((rankdata(p)[yv == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)))
cb = np.array(cb)

rng = np.random.default_rng(370)


def gap(a, b, label):
    dmean = a.mean() - b.mean()
    boot = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
            for _ in range(20000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pv = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 2 and len(b) > 2 else float("nan")
    verdict = "DIFFERS" if (lo > 0 or hi < 0) else "not established"
    print("  %-42s %+.4f  95%% CI [%+.4f, %+.4f]  MW p=%.4f  %s"
          % (label, dmean, lo, hi, pv, verdict))
    return dict(diff=float(dmean), ci=[float(lo), float(hi)], p=float(pv),
                n_a=len(a), n_b=len(b), mean_a=float(a.mean()), mean_b=float(b.mean()))


print("\nmean per-chain AUC")
print("  csb98 all                 %.4f (n=%d)" % (np.concatenate([clean, leaked]).mean(),
                                                   len(clean) + len(leaked)))
print("  csb98 homology-clean      %.4f (n=%d)" % (clean.mean(), len(clean)))
print("  csb98 with a homolog      %.4f (n=%d)" % (leaked.mean(), len(leaked)))
print("  CryptoBench strict        %.4f (n=%d)" % (cb.mean(), len(cb)))

print("\ngaps")
out = {}
out["within_csb_clean_vs_leaked"] = gap(clean, leaked, "within csb98: clean vs has-homolog")
out["csb_all_vs_cb"] = gap(np.concatenate([clean, leaked]), cb, "csb98 all vs CryptoBench strict")
out["csb_clean_vs_cb"] = gap(clean, cb, "csb98 CLEAN vs CryptoBench strict")

print("\ninterpretation")
a = out["csb_all_vs_cb"]["diff"]; c = out["csb_clean_vs_cb"]["diff"]
print("  raw cohort gap            %+.4f" % a)
print("  gap after removing leaked %+.4f  (homology accounts for %.0f%% of it)"
      % (c, 100 * (1 - c / a) if a else 0))
lo, hi = out["csb_clean_vs_cb"]["ci"]
print("  -> %s" % ("a gap remains beyond homology" if (lo > 0 or hi < 0)
                   else "once homology is matched the two cryptic cohorts are NOT "
                        "distinguishable: leakage accounts for the difference"))
json.dump(out, open(CP + "/phase370/p370_homology.json", "w"), indent=1, default=float)
print("\nwrote p370_homology.json")
