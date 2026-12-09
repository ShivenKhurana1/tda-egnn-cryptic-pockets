"""Phase 367d: the training-set cryptic fraction, the question this pipeline was built to answer.

Applies the calibrated rule (calib367.py) to all computed chains in both splits, under one
implementation, so train and test are comparable. The holo cut could not be calibrated (every
labelled chain satisfies the benchmark's holo >= 30 by construction), so the result is reported
across a range of holo cuts and the conclusion must hold over all of them.

usage: python3 -I fraction367.py <vox_train.json> <vox_testall.json>
"""
import json, sys, collections
import numpy as np

APO_LO, APO_HI = 72, 73          # calibrated: their apo<=30 -> mine<=72; their apo>=60 -> mine>=73
TR = json.load(open(sys.argv[1]))
TE = json.load(open(sys.argv[2]))


def classify(v, hmin):
    a, h = v["apo_vox"], v["holo_vox"]
    if h < hmin:
        return "neither"
    return "cryptic" if a <= APO_LO else ("preformed" if a >= APO_HI else "neither")


def summary(d, hmin):
    ok = [v for v in d.values() if "apo_vox" in v and v["apo_vox"] >= 0]
    c = collections.Counter(classify(v, hmin) for v in ok)
    return len(ok), c


print("--- sanity: does the rule reproduce the published test labels? ---")
ok_te = [v for v in TE.values() if "apo_vox" in v and v.get("label") is not None]
for hmin in (22,):
    pred = [classify(v, hmin) for v in ok_te]
    true = [v["label"] for v in ok_te]
    tp = sum(1 for p, t in zip(pred, true) if p == "cryptic" and t == "cryptic")
    fp = sum(1 for p, t in zip(pred, true) if p == "cryptic" and t != "cryptic")
    fn = sum(1 for p, t in zip(pred, true) if p != "cryptic" and t == "cryptic")
    n_cr = sum(1 for t in true if t == "cryptic")
    print(f"holo>={hmin}: n={len(ok_te)}  true cryptic {n_cr}  predicted cryptic {tp+fp}"
          f"  (tp {tp}, fp {fp}, fn {fn})  sensitivity {tp/max(n_cr,1):.3f}"
          f"  precision {tp/max(tp+fp,1):.3f}")

print(f"\n--- cryptic fraction, same implementation on both splits ---")
print(f"{'holo cut':>9s} | {'TRAIN n':>8s}{'cryptic':>9s}{'%':>7s} | {'TEST n':>7s}{'cryptic':>9s}{'%':>7s}")
rows = []
for hmin in (1, 10, 22, 30, 40):
    ntr, ctr = summary(TR, hmin)
    nte, cte = summary(TE, hmin)
    ftr = ctr["cryptic"] / ntr * 100
    fte = cte["cryptic"] / nte * 100
    rows.append(dict(holo_cut=hmin, train_n=ntr, train_cryptic=ctr["cryptic"], train_pct=ftr,
                     test_n=nte, test_cryptic=cte["cryptic"], test_pct=fte,
                     train_counts=dict(ctr), test_counts=dict(cte)))
    print(f"{hmin:>9d} | {ntr:>8d}{ctr['cryptic']:>9d}{ftr:>6.1f}% | "
          f"{nte:>7d}{cte['cryptic']:>9d}{fte:>6.1f}%")

ntr, ctr = summary(TR, 22); nte, cte = summary(TE, 22)
print(f"\nat the calibrated holo cut of 22:")
print(f"  TRAIN {ntr} chains: " + ", ".join(f"{k} {v} ({v/ntr*100:.1f}%)" for k, v in sorted(ctr.items())))
print(f"  TEST  {nte} chains: " + ", ".join(f"{k} {v} ({v/nte*100:.1f}%)" for k, v in sorted(cte.items())))

# the published test-split fraction, for reference
print(f"\nreference: the benchmark's own test-split relabelling found 17 cryptic / 111 pre-formed /"
      f" 52 unlabelled of 180 = 9.4% cryptic")

apo_tr = np.array([v["apo_vox"] for v in TR.values() if "apo_vox" in v and v["apo_vox"] >= 0], float)
apo_te = np.array([v["apo_vox"] for v in TE.values() if "apo_vox" in v and v["apo_vox"] >= 0], float)
print(f"\napo_vox distribution (mine): train median {np.median(apo_tr):.0f} "
      f"[p10 {np.percentile(apo_tr,10):.0f}, p90 {np.percentile(apo_tr,90):.0f}]   "
      f"test median {np.median(apo_te):.0f} [p10 {np.percentile(apo_te,10):.0f}, "
      f"p90 {np.percentile(apo_te,90):.0f}]")
from scipy.stats import mannwhitneyu
u = mannwhitneyu(apo_tr, apo_te, alternative="two-sided")
print(f"train vs test apo_vox distributions: Mann-Whitney p={u.pvalue:.3f} "
      f"({'indistinguishable' if u.pvalue>0.05 else 'differ'})")

json.dump(dict(apo_lo=APO_LO, apo_hi=APO_HI, rows=rows,
               train_apo_median=float(np.median(apo_tr)), test_apo_median=float(np.median(apo_te)),
               mw_p=float(u.pvalue)),
          open("/Users/shivenkhurana/bioproj/cryptic-pocket/phase367/p367_fraction.json", "w"),
          indent=1, default=float)
print("\nwrote p367_fraction.json")
