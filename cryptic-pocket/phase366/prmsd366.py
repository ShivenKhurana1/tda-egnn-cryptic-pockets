"""Phase 366d: is the training set dominated by pre-formed pockets?

The voxel-based crypticity labels exist only for the test split, and recomputing them for the 885
training chains would need 1,770 structure downloads. But CryptoBench ships pRMSD (apo-holo pocket
RMSD) for every entry including training. Step 1 validates pRMSD against the voxel labels on test;
step 2, only if it validates, reads the training distribution off it.

usage: python3 -I prmsd366.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, mannwhitneyu

CP = Path(__file__).resolve().parent.parent
D = json.load(open(CP / "cryptobench_dataset.json"))
F = json.load(open(CP / "phase276/cryptobench_folds.json"))
L = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))


def main_entries(pdbs):
    out = {}
    for pdb in pdbs:
        for e in D.get(pdb, []):
            if e.get("is_main_holo_structure"):
                r = e.get("pRMSD")
                try: r = float(r)
                except (TypeError, ValueError): r = None
                out[f"{pdb}_{e['apo_chain']}"] = r
    return out


train_pdbs = set()
for k in ("train-0", "train-1", "train-2", "train-3"):
    train_pdbs |= set(F[k])
TR, TE = main_entries(sorted(train_pdbs)), main_entries(F["test"])
print(f"train entries {len(TR)} ({sum(v is None for v in TR.values())} missing pRMSD)")
print(f"test  entries {len(TE)} ({sum(v is None for v in TE.values())} missing pRMSD)")

cr = [TE[k] for k in TE if L.get(k, {}).get("label") == "cryptic" and TE[k] is not None]
pf = [TE[k] for k in TE if L.get(k, {}).get("label") == "preformed" and TE[k] is not None]
print(f"\n--- step 1: does pRMSD track the voxel labels on test? ---")
print(f"cryptic   n={len(cr):3d}  median {np.median(cr):.3f}  mean {np.mean(cr):.3f}  "
      f"range {min(cr):.3f}-{max(cr):.3f}")
print(f"preformed n={len(pf):3d}  median {np.median(pf):.3f}  mean {np.mean(pf):.3f}  "
      f"range {min(pf):.3f}-{max(pf):.3f}")
allv = np.array(cr + pf); lab = np.array([1] * len(cr) + [0] * len(pf))
r = rankdata(allv); npos = lab.sum()
a = (r[lab == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(lab) - npos))
u = mannwhitneyu(cr, pf, alternative="two-sided")
print(f"pRMSD as a classifier of cryptic-vs-preformed: AUC {a:.4f}  Mann-Whitney p={u.pvalue:.2e}")

VALID = a >= 0.70 or a <= 0.30
print(f"\npRMSD is {'a usable' if VALID else 'NOT a usable'} proxy (|AUC-0.5| "
      f"{'>=' if VALID else '<'} 0.20)")

out = dict(auc_proxy=float(a), p=float(u.pvalue), n_cryptic=len(cr), n_preformed=len(pf),
           cryptic_median=float(np.median(cr)), preformed_median=float(np.median(pf)),
           valid=bool(VALID))
if VALID:
    thr = float(np.percentile(pf, 90)) if a > 0.5 else float(np.percentile(pf, 10))
    trv = np.array([v for v in TR.values() if v is not None])
    tev = np.array([v for v in TE.values() if v is not None])
    frac_tr = float((trv > thr).mean() if a > 0.5 else (trv < thr).mean())
    frac_te = float((tev > thr).mean() if a > 0.5 else (tev < thr).mean())
    sens = float((np.array(cr) > thr).mean() if a > 0.5 else (np.array(cr) < thr).mean())
    print(f"\n--- step 2: the training distribution ---")
    print(f"threshold (90th pct of pre-formed pRMSD): {thr:.3f}; catches {sens*100:.0f}% of known cryptic")
    print(f"TRAIN above threshold: {frac_tr*100:.1f}%  ({int((trv>thr).sum())} of {len(trv)} chains)")
    print(f"TEST  above threshold: {frac_te*100:.1f}%  ({int((tev>thr).sum())} of {len(tev)} chains)")
    for q in (50, 75, 90, 95, 99):
        print(f"   pRMSD p{q}: train {np.percentile(trv,q):.3f}   test {np.percentile(tev,q):.3f}")
    out.update(threshold=thr, sens_on_known_cryptic=sens, frac_train=frac_tr, frac_test=frac_te,
               n_train_above=int((trv > thr).sum()), n_train=len(trv))
json.dump(out, open(Path(__file__).resolve().parent / "p366_prmsd.json", "w"), indent=1, default=float)
print("\nwrote p366_prmsd.json")
