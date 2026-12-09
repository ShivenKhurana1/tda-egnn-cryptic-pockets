"""Phase 367b: does the reimplementation reproduce the benchmark's published voxel counts?

Gate, fixed before the numbers were read: Spearman >= 0.70 on BOTH apo_vox and holo_vox, AND
>= 80% label agreement under some threshold pair. If it fails, the reimplementation is not usable
for labelling the training split and that is the reported result.

usage: python3 -I validate367.py <vox_val.json>
"""
import json, sys, collections
import numpy as np
from scipy.stats import spearmanr, pearsonr

d = json.load(open(sys.argv[1]))
ok = [v for v in d.values() if "apo_vox" in v and v.get("ref_apo") is not None]
print(f"entries {len(d)}, usable {len(ok)}")
ra = np.array([v["ref_apo"] for v in ok], float)
rh = np.array([v["ref_holo"] for v in ok], float)
ma = np.array([v["apo_vox"] for v in ok], float)
mh = np.array([v["holo_vox"] for v in ok], float)
lab = [v["label"] for v in ok]
print("labels:", dict(collections.Counter(lab)))

for nm, r, m in (("apo_vox", ra, ma), ("holo_vox", rh, mh)):
    s, sp = spearmanr(r, m); p, pp = pearsonr(r, m)
    print(f"\n{nm}: Spearman {s:+.3f} (p={sp:.2e})  Pearson {p:+.3f}")
    print(f"   theirs median {np.median(r):7.1f} mean {r.mean():7.1f} range {r.min():.0f}-{r.max():.0f}")
    print(f"   mine   median {np.median(m):7.1f} mean {m.mean():7.1f} range {m.min():.0f}-{m.max():.0f}")
    print(f"   mine/theirs ratio: median {np.median(m/np.maximum(r,1)):.3f}")

cr = np.array([l == "cryptic" for l in lab])
print(f"\n--- on the {int(cr.sum())} cryptic chains ---")
print(f"   theirs: apo median {np.median(ra[cr]):.0f}, holo median {np.median(rh[cr]):.0f}")
print(f"   mine  : apo median {np.median(ma[cr]):.0f}, holo median {np.median(mh[cr]):.0f}")
print(f"--- on the {int((~cr).sum())} pre-formed chains ---")
print(f"   theirs: apo median {np.median(ra[~cr]):.0f}, holo median {np.median(rh[~cr]):.0f}")
print(f"   mine  : apo median {np.median(ma[~cr]):.0f}, holo median {np.median(mh[~cr]):.0f}")

# their own rule, applied to my counts
def apply(a, h, lo, hi, hmin):
    out = []
    for x, y in zip(a, h):
        out.append("cryptic" if (x <= lo and y >= hmin)
                   else ("preformed" if (x >= hi and y >= hmin) else "neither"))
    return np.array(out)

print("\n--- their thresholds (apo<=30 cryptic, apo>=60 preformed, holo>=30) on MY counts ---")
pred = apply(ma, mh, 30, 60, 30)
print("   ", dict(collections.Counter(pred)))
agree = int(sum(1 for p, l in zip(pred, lab) if p == l))
print(f"    agreement {agree}/{len(lab)} = {agree/len(lab)*100:.1f}%")
print(f"    of {int(cr.sum())} cryptic, recovered {int(sum(1 for p,c in zip(pred,cr) if c and p=='cryptic'))}")

# how well does my apo_vox alone separate cryptic from pre-formed?
from scipy.stats import rankdata
r_ = rankdata(-ma); npos = cr.sum()
auc_sep = (r_[cr].sum() - npos*(npos+1)/2) / (npos*(len(cr)-npos))
print(f"\nmy apo_vox alone as a cryptic classifier (low = cryptic): AUC {auc_sep:.4f}")
r2 = rankdata(-ra)
auc_ref = (r2[cr].sum() - npos*(npos+1)/2) / (npos*(len(cr)-npos))
print(f"their apo_vox, same test (sanity, should be ~1.0):          AUC {auc_ref:.4f}")

best = None
for lo in range(2, 60, 2):
    for hi in range(lo + 2, 200, 4):
        for hmin in (0, 5, 10, 20, 30):
            p2 = apply(ma, mh, lo, hi, hmin)
            ag = sum(1 for p, l in zip(p2, lab) if p == l) / len(lab)
            if best is None or ag > best[0]:
                best = (ag, lo, hi, hmin)
print(f"\nbest recalibrated thresholds: apo<={best[1]} cryptic, apo>={best[2]} preformed, "
      f"holo>={best[3]}  -> agreement {best[0]*100:.1f}%")
p3 = apply(ma, mh, best[1], best[2], best[3])
print("   recovered cryptic:",
      int(sum(1 for p, c in zip(p3, cr) if c and p == "cryptic")), "of", int(cr.sum()))

sa, _ = spearmanr(ra, ma); sh, _ = spearmanr(rh, mh)
GATE = sa >= 0.70 and sh >= 0.70 and best[0] >= 0.80
print(f"\nGATE: Spearman apo {sa:+.3f}, holo {sh:+.3f}, best agreement {best[0]*100:.1f}%")
print(f"GATE {'PASSED' if GATE else 'FAILED'}")
json.dump(dict(n=len(ok), spearman_apo=float(sa), spearman_holo=float(sh),
               their_thresholds_agreement=float(agree/len(lab)),
               best=dict(agreement=float(best[0]), apo_lo=best[1], apo_hi=best[2], holo_min=best[3]),
               apo_vox_separation_auc=float(auc_sep), gate_passed=bool(GATE)),
          open(sys.argv[1].replace(".json", "_validation.json"), "w"), indent=1, default=float)
