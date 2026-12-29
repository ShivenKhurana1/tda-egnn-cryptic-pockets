"""Build a synthetic Phase 434a dump in the kernel's exact shape, to smoke-test score434.py.
Size 1.00 uses the records' own shipped p, so GATE X must pass at the published figure; the
smaller sizes degrade p toward uniform so the curve is non-degenerate and monotone."""
import sys
from pathlib import Path
import numpy as np, torch
CP = Path("/Users/shivenkhurana/bioproj/cryptic-pocket")
sys.path.insert(0, str(CP / "phase327"))
from pockets327 import G

ROWS = G["cv"]
SIZES, SEEDS = ("0.25", "0.50", "0.75", "1.00"), (0, 1, 2, 3)
# how far each size is pushed toward a uniform map: 1.00 is untouched
BLEND = {"0.25": 0.55, "0.50": 0.35, "0.75": 0.15, "1.00": 0.0}
ALL = {"stage1": {}, "curve": {}, "config": {
    "gate_r": {"passed": True, "max_dev": 0.0031, "dev": [0.0031] * 8},
    "gate_z": {"passed": True, "n_keysets": 1, "n_oof": len(ROWS),
               "closed_share_min": 0.5061, "closed_share_max": 0.5078},
    "tc": 414, "epochs_fold": 10, "seeds_fold": 4, "seeds_pub": 8,
    "sizes": [0.25, 0.5, 0.75, 1.0], "node_dim": 2638,
    "loss": "published BCE, run_epoch(..., 0.1, 'bce', 1.0)"}}
for f in SIZES:
    ent = {"seeds": {}, "frac": float(f), "train_counts": {}}
    for s in SEEDS:
        rng = np.random.default_rng(1000 + 7 * s + int(float(f) * 100))
        oof = {}
        for r in ROWS:
            pdb, ch = r["key"].rsplit("_", 1)
            p = np.asarray(r["p"], dtype=np.float32)
            b = BLEND[f]
            q = (1.0 - b) * p + b * float(p.mean()) * (0.5 + rng.random(p.shape).astype(np.float32))
            oof[(pdb.lower(), ch)] = dict(p=q.astype(np.float32), y=np.zeros(len(p), np.int8),
                                          y_main=np.zeros(len(p), np.int8),
                                          c=np.zeros(3, np.float32), tc=np.zeros(3, np.float32),
                                          fold=0)
        tc = {"closed": int(379 * float(f)), "open": int(368 * float(f)), "nocount": int(13 * float(f))}
        ent["seeds"][s] = {"oof": oof, "train_counts": tc, "n_train_total": int(sum(tc.values()))}
        ent["train_counts"][s] = tc
    ALL["curve"][f] = ent
torch.save(ALL, sys.argv[2])   # argv[1] is records.pkl, for pockets327
print("wrote synthetic dump: %d sizes x %d seeds x %d chains" % (len(SIZES), len(SEEDS), len(ROWS)))
