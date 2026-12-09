"""Phase 367c: map the benchmark's thresholds onto this implementation's scale.

validate367.py fitted cuts to maximise agreement with the published LABELS, which collapsed to a
single cut because the labelled validation chains contain no 'neither' examples. This instead
calibrates against the published COUNTS, which use all 125 chains' continuous values and preserve
the benchmark's three-class rule: find the cut on my apo_vox that best reproduces {theirs <= 30},
the cut that best reproduces {theirs >= 60}, and likewise {their holo >= 30}.

usage: python3 -I calib367.py <vox_val.json>
"""
import json, sys
import numpy as np

d = json.load(open(sys.argv[1]))
ok = [v for v in d.values() if "apo_vox" in v and v.get("ref_apo") is not None]
ra = np.array([v["ref_apo"] for v in ok], float)
rh = np.array([v["ref_holo"] for v in ok], float)
ma = np.array([v["apo_vox"] for v in ok], float)
mh = np.array([v["holo_vox"] for v in ok], float)
lab = np.array([v["label"] for v in ok])


def best_cut(mine, target, direction):
    """target: boolean array from their counts. direction '<=' or '>='."""
    cand = np.unique(np.r_[mine, mine + 1])
    best = None
    for c in cand:
        pred = mine <= c if direction == "<=" else mine >= c
        tp = int((pred & target).sum()); fp = int((pred & ~target).sum())
        fn = int((~pred & target).sum()); tn = int((~pred & ~target).sum())
        acc = (tp + tn) / len(target)
        # balanced accuracy, so the rare class is not swamped
        sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
        bal = (sens + spec) / 2
        if best is None or bal > best[0]:
            best = (bal, float(c), acc, sens, spec, tp, fp, fn, tn)
    return best


print(f"calibrating on {len(ok)} chains with published counts\n")
res = {}
for nm, mine, ref, thr, direction in (("apo_cryptic", ma, ra, 30, "<="),
                                      ("apo_preformed", ma, ra, 60, ">="),
                                      ("holo_min", mh, rh, 30, ">=")):
    target = (ref <= thr) if direction == "<=" else (ref >= thr)
    b = best_cut(mine, target, direction)
    res[nm] = dict(cut=b[1], balanced_acc=b[0], acc=b[2], sens=b[3], spec=b[4],
                   tp=b[5], fp=b[6], fn=b[7], tn=b[8], their_threshold=thr, direction=direction)
    print(f"their '{direction}{thr}' on {nm.split('_')[0]}_vox  ->  mine '{direction}{b[1]:.0f}'")
    print(f"   target class n={int(target.sum())}  balanced acc {b[0]:.3f}  "
          f"sens {b[3]:.3f}  spec {b[4]:.3f}   (tp {b[5]} fp {b[6]} fn {b[7]} tn {b[8]})")

LO, HI, HM = res["apo_cryptic"]["cut"], res["apo_preformed"]["cut"], res["holo_min"]["cut"]
print(f"\ncalibrated rule: cryptic if apo_vox <= {LO:.0f} and holo_vox >= {HM:.0f}; "
      f"pre-formed if apo_vox >= {HI:.0f} and holo_vox >= {HM:.0f}; else neither")

pred = np.array(["cryptic" if (a <= LO and h >= HM) else
                 ("preformed" if (a >= HI and h >= HM) else "neither")
                 for a, h in zip(ma, mh)])
import collections
print("\npredicted on the validation chains:", dict(collections.Counter(pred)))
cr = lab == "cryptic"
tp = int(((pred == "cryptic") & cr).sum()); fp = int(((pred == "cryptic") & ~cr).sum())
fn = int(((pred != "cryptic") & cr).sum())
print(f"cryptic detection vs published labels: tp {tp}  fp {fp}  fn {fn}  "
      f"sensitivity {tp/max(tp+fn,1):.3f}  precision {tp/max(tp+fp,1):.3f}")
agree = int((pred == lab).sum())
print(f"3-class agreement on the 2-class labelled set: {agree}/{len(lab)} = {agree/len(lab)*100:.1f}%"
      f"  (the 'neither' predictions are necessarily counted wrong here)")
print(f"\nDIRECTION OF BIAS: {'under' if tp < int(cr.sum()) else 'over'}-counts cryptic, so a "
      f"training-set cryptic fraction from this rule is a {'LOWER' if tp < int(cr.sum()) else 'UPPER'} bound.")

json.dump(dict(calibration=res, rule=dict(apo_lo=LO, apo_hi=HI, holo_min=HM),
               validation=dict(tp=tp, fp=fp, fn=fn, n_cryptic=int(cr.sum()),
                               sensitivity=float(tp/max(tp+fn,1)),
                               precision=float(tp/max(tp+fp,1)))),
          open(sys.argv[1].replace(".json", "_calib.json"), "w"), indent=1, default=float)
print("\nwrote calibration")
