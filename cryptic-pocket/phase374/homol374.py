"""Phase 374: recompute Phase 370's cohort-gap analysis on a given set of homology flags.

Phase 370 asked whether the csb98-vs-CryptoBench cryptic gap is training homology. It split csb98 with
phase277c's flags and treated the CryptoBench 16 as homolog-free *by construction*. Two things have since
changed: Phase 372 measured the 16 and found 6 of them leaked, and Phase 374 found both screens had used
a 7,339-chain pool where the checkpoints trained on 7,004. This reruns the same comparison with the flags
passed in, and with the CryptoBench side screened by measurement rather than by argument.

usage: python3 -I homol374.py FLAGS.json OUT.json [--cb-measured]
  FLAGS.json    any file with csb_leak and cbtest_leak (phase372 or phase374 output)
  --cb-measured split the CryptoBench 16 by its measured flags instead of calling all 16 clean;
                without it the script reproduces Phase 370 as published.
"""
import json, os, sys
import numpy as np
import torch
from scipy.stats import rankdata, mannwhitneyu

CP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLAGS = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
CB_MEASURED = "--cb-measured" in sys.argv

HOM = {k.lower(): v for k, v in FLAGS["csb_leak"].items()}      # p369 keys are lower case
CBT = {k.lower(): v for k, v in FLAGS["cbtest_leak"].items()}
CSB = {k: v for k, v in json.load(open(CP + "/phase369/p369_csb98.json"))["chains"].items()
       if v.get("auc") is not None}
L = json.load(open(CP + "/phase276/phase276a_crypticity_labels.json"))
CB16 = {k for k, v in L.items() if v.get("label") == "cryptic"}

clean, leaked, unknown = [], [], []
for k, v in CSB.items():
    if k.lower() not in HOM:
        unknown.append(k); continue
    (leaked if HOM[k.lower()] else clean).append(v["auc"])
if not clean or not leaked:
    sys.exit("ABORT: leak map matched %d clean / %d leaked of %d chains -- refusing to report "
             "a comparison from empty groups" % (len(clean), len(leaked), len(CSB)))
print("csb98 split: %d homology-clean, %d with a training homolog, %d not in the map"
      % (len(clean), len(leaked), len(unknown)))
clean = np.array(clean); leaked = np.array(leaked)

# --- the CryptoBench 16, per-chain AUC over the 8-seed prediction dump (Phase 370's own code) ---
d = torch.load(CP + "/phase284/results/phase284w1_full_preds.pt", map_location="cpu", weights_only=False)
acc = {}
for s in d["seeds"]:
    for kt, e in d["seeds"][s]["test"].items():
        k = "%s_%s" % (kt[0], kt[1])
        pr = np.asarray(e["p"], float).ravel()
        if k not in acc:
            acc[k] = [np.zeros_like(pr), np.asarray(e["y"], float).ravel(), 0]
        acc[k][0] += pr; acc[k][2] += 1
cb_keys, cb_auc = [], []
for k in sorted(CB16):
    if k not in acc: continue
    ps, yv, n = acc[k]; p = ps / n
    n1 = yv.sum(); n0 = len(yv) - n1
    if n1 and n0:
        cb_keys.append(k)
        cb_auc.append(float((rankdata(p)[yv == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)))
cb_auc = np.array(cb_auc)
assert len(cb_keys) == len(cb_auc)

cb_clean_keys = [k for k in cb_keys if not CBT.get(k.lower(), False)]
cb_leak_keys = [k for k in cb_keys if CBT.get(k.lower(), False)]
cb_clean = np.array([cb_auc[cb_keys.index(k)] for k in cb_clean_keys]) if cb_clean_keys else np.array([])
cb_leak = np.array([cb_auc[cb_keys.index(k)] for k in cb_leak_keys]) if cb_leak_keys else np.array([])
print("CryptoBench strict 16: %d scored; measured split %d clean / %d leaked%s"
      % (len(cb_keys), len(cb_clean_keys), len(cb_leak_keys),
         "  (USING the measured split)" if CB_MEASURED else "  (treating all as clean, as Phase 370 did)"))
if cb_leak_keys:
    print("  leaked:", cb_leak_keys)
CBSIDE = cb_clean if CB_MEASURED else cb_auc
CBNAME = "CryptoBench clean %d" % len(CBSIDE) if CB_MEASURED else "CryptoBench strict 16"
if len(CBSIDE) == 0:
    sys.exit("ABORT: no clean CryptoBench chains left -- nothing to compare")

rng = np.random.default_rng(370)


def gap(a, b, label):
    dmean = a.mean() - b.mean()
    boot = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
            for _ in range(20000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pv = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 2 and len(b) > 2 else float("nan")
    verdict = "DIFFERS" if (lo > 0 or hi < 0) else "not established"
    print("  %-46s %+.4f  95%% CI [%+.4f, %+.4f]  MW p=%.4f  %s"
          % (label, dmean, lo, hi, pv, verdict))
    return dict(diff=float(dmean), ci=[float(lo), float(hi)], p=float(pv), n_a=len(a), n_b=len(b),
                mean_a=float(a.mean()), mean_b=float(b.mean()))


allcsb = np.concatenate([clean, leaked])
print("\nmean per-chain AUC")
print("  csb98 all                 %.4f (n=%d)" % (allcsb.mean(), len(allcsb)))
print("  csb98 homology-clean      %.4f (n=%d)" % (clean.mean(), len(clean)))
print("  csb98 with a homolog      %.4f (n=%d)" % (leaked.mean(), len(leaked)))
print("  CryptoBench strict 16     %.4f (n=%d)" % (cb_auc.mean(), len(cb_auc)))
if cb_clean_keys:
    print("  CryptoBench clean         %.4f (n=%d)" % (cb_clean.mean(), len(cb_clean)))
if cb_leak_keys:
    print("  CryptoBench with homolog  %.4f (n=%d)" % (cb_leak.mean(), len(cb_leak)))

print("\ngaps")
out = dict(flags_file=os.path.abspath(sys.argv[1]), cb_measured=CB_MEASURED,
           n_csb_clean=len(clean), n_csb_leaked=len(leaked),
           cb_clean_keys=cb_clean_keys, cb_leaked_keys=cb_leak_keys,
           csb98_all_mean=float(allcsb.mean()), cb16_all_mean=float(cb_auc.mean()))
out["within_csb_clean_vs_leaked"] = gap(clean, leaked, "within csb98: clean vs has-homolog")
out["csb_all_vs_cb"] = gap(allcsb, CBSIDE, "csb98 all vs " + CBNAME)
out["csb_clean_vs_cb"] = gap(clean, CBSIDE, "csb98 CLEAN vs " + CBNAME)
if CB_MEASURED and len(cb_leak) > 1:
    out["within_cb_clean_vs_leaked"] = gap(cb_clean, cb_leak, "within CryptoBench 16: clean vs has-homolog")
if CB_MEASURED:
    out["both_clean_pooled"] = dict(
        mean=float(np.concatenate([clean, cb_clean]).mean()), n=len(clean) + len(cb_clean),
        note="every cryptic chain with no measured training homolog, both cohorts pooled")
    print("  pooled homolog-free cryptic AUC %.4f (n=%d)"
          % (out["both_clean_pooled"]["mean"], out["both_clean_pooled"]["n"]))

print("\ninterpretation")
a = out["csb_all_vs_cb"]["diff"]; c = out["csb_clean_vs_cb"]["diff"]
print("  raw cohort gap            %+.4f" % a)
print("  gap after removing leaked %+.4f  (homology accounts for %.0f%% of it)"
      % (c, 100 * (1 - c / a) if a else 0))
lo, hi = out["csb_clean_vs_cb"]["ci"]
print("  -> %s" % ("a gap remains beyond homology" if (lo > 0 or hi < 0)
                   else "the two cryptic cohorts are NOT distinguishable once homology is matched"))
json.dump(out, open(OUT, "w"), indent=1, default=float)
print("\nwrote", OUT)
