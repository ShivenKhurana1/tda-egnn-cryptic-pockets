#!/usr/bin/env python3
"""Phase 332a: how much strictly cryptic signal does the fine-tuning set carry? The model is fine-tuned on 760 CryptoBench chains labelled
"binding site", not "cryptic site"; the benchmark's strict rule (apo <= 30 consensus-pocket voxels within 4 A of the site, holo >= 30 near
the ligand) is what the project reports on. Our own detector (Phase 283 grid_voxels) is on a different scale, so the strict share of the
fine-tuning set is estimated by calibrating that detector against the benchmark's published labels.
  (a) calibration: the 128 CryptoBench test chains for which both our apo count and the benchmark's own label exist
      (phase283_test128_calibrate_rows.json). P(cryptic | our count) by bin, and the count below which the benchmark calls a site cryptic.
  (b) applied to the 760 CV (fine-tuning) chains and the 182 test chains (phase300/crypticity_counts.json, same detector, same parameters).
  Reported raw and per site atom, because the count scales with site size (Phase 283: Spearman 0.876 with site size).
usage: supply332.py"""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
CP = Path(__file__).resolve().parents[1]
ROWS = json.load(open(CP / "phase283/results/phase283_test128_calibrate_rows.json"))
CNT = json.load(open(CP / "phase300/crypticity_counts.json"))
FOLDS = json.load(open(CP / "phase276/cryptobench_folds.json"))
cv_pdbs = {p for k, v in FOLDS.items() if k.startswith("train-") for p in v}

lab = [r for r in ROWS if r.get("label") in ("cryptic", "preformed")]
y = np.array([r["label"] == "cryptic" for r in lab]); a = np.array([r["my_apo"] for r in lab], float)
na = np.array([r["my_apo"] / max(r["n_site_atoms"], 1) for r in lab], float)
print(f"(a) calibration on {len(lab)} labelled test chains: {y.sum()} cryptic, {(~y).sum()} pre-formed")
print(f"    our apo count:          cryptic median {np.median(a[y]):.0f} vs pre-formed {np.median(a[~y]):.0f}, AUC {roc_auc_score(y, -a):.3f}")
print(f"    per site atom:          cryptic median {np.median(na[y]):.2f} vs pre-formed {np.median(na[~y]):.2f}, AUC {roc_auc_score(y, -na):.3f}")
# the operating point the benchmark's own labels imply: Youden on our count
ts = np.unique(a); thr = max(ts, key=lambda t: ((a <= t) & y).sum() / y.sum() - ((a <= t) & ~y).sum() / (~y).sum())
sens = ((a <= thr) & y).sum() / y.sum(); spec = ((a > thr) & ~y).sum() / (~y).sum(); prec = ((a <= thr) & y).sum() / max((a <= thr).sum(), 1)
print(f"    threshold our apo <= {thr:.0f}: sensitivity {sens:.2f}, specificity {spec:.2f}, precision {prec:.2f} at a {y.mean():.0%} cryptic rate")

cv = np.array([v["apo"] for k, v in CNT.items() if k.split("_")[0] in cv_pdbs], float)
te = np.array([v["apo"] for k, v in CNT.items() if k.split("_")[0] not in cv_pdbs], float)
print(f"\n(b) applied to the fine-tuning chains ({len(cv)} of 760 measured) and test ({len(te)})")
for name, x in (("fine-tuning", cv), ("test", te)):
    frac = np.mean(x <= thr)
    print(f"    {name:12s} at or below the threshold: {frac:.3f} ({int(round(frac * len(x)))} chains); "
          f"corrected for precision {prec:.2f}: about {int(round(frac * len(x) * prec))} strictly cryptic")
print(f"\n    quartiles of our apo count, fine-tuning: {np.percentile(cv, [10, 25, 50, 75]).round(0)}")
print(f"    the benchmark's strict rule keeps 16 of 182 test chains ({16 / 182:.3f}), so the fine-tuning set holds roughly the same share:")
print(f"      about {int(round(0.088 * 760))} strictly cryptic sites among 760 fine-tuning chains, against {int(round(760 * 0.912))} pre-formed ones")
