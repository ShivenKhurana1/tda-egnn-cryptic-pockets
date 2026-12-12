#!/usr/bin/env python3
"""Phase 385 follow-up: is V3's single positive an arm effect, or the cohort gap showing through?

`hinge` was the one arm whose clean-minus-leaked success@3 cleared zero. But the Phase 327 base itself runs
0.622 clean against 0.727 leaked, so a raw clean-minus-leaked contrast restates a gap that is already there
without any arm. The arm-specific quantity is the difference in differences:

    (arm_clean - base_clean) - (arm_leaked - base_leaked)

computed on the same bootstrap resamples, paired within chain against base inside each population. Also
reports a Holm correction across the seven clean-minus-leaked tests, since one positive out of seven at 95%
is about what the null produces.

usage: did385.py <p385_arms.json> <p327_records.pkl> <p350_open_strict.pkl> [out.json]
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
ARMS = ("base", "omax", "oslope", "hinge", "pxo", "pxoh", "hinge_desc")
res = json.load(open(sys.argv[1]))
OUT = sys.argv[4] if len(sys.argv) > 4 else None

# rebuild the per-chain hit vectors through the same path arms385.py used
sys.argv = [sys.argv[0], sys.argv[2], sys.argv[3]]
_g = {"__file__": str(CP / "phase385/arms385.py")}
exec(compile((CP / "phase385/arms385.py").read_text().split("# ---------------------------------------------------------------- bootstrap")[0],
             str(CP / "phase385/arms385.py"), "exec"), _g)                                        # noqa: S102
HIT3, BH3, POP, G = _g["HIT3"], _g["BH3"], _g["POP"], _g["G"]

NB = 10000
RS = {p: np.random.default_rng(0).integers(0, len(POP[p]), (NB, len(POP[p]))) for p in POP}
out = {}
print("\narm-specific difference in differences, (arm - base) on clean minus (arm - base) on leaked:")
for a in ARMS:
    dc = np.array([HIT3[a][i] - BH3[i] for i in POP["clean"]], float)
    dl = np.array([HIT3[a][i] - BH3[i] for i in POP["leaked"]], float)
    bs = dc[RS["clean"]].mean(1) - dl[RS["leaked"]].mean(1)
    m = float(dc.mean() - dl.mean()); lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    out[f"{a}|did"] = [m, lo, hi]
    print(f"  {a:10s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'clears zero' if lo > 0 or hi < 0 else 'not established'}")

# Holm over the seven clean-minus-leaked tests, bootstrap two-sided p from the resample distribution
print("\nHolm correction over the seven clean-minus-leaked tests (bootstrap two-sided p):")
ps = {}
for a in ARMS:
    ca = np.array([HIT3[a][i] for i in POP["clean"]], float)
    la = np.array([HIT3[a][i] for i in POP["leaked"]], float)
    bs = ca[RS["clean"]].mean(1) - la[RS["leaked"]].mean(1)
    p = 2 * min((bs >= 0).mean(), (bs <= 0).mean())
    ps[a] = float(min(1.0, max(p, 1.0 / NB)))
order = sorted(ps, key=lambda a: ps[a]); k = len(order); prev = 0.0
for r, a in enumerate(order):
    adj = max(prev, min(1.0, ps[a] * (k - r))); prev = adj
    out[f"{a}|holm"] = [ps[a], adj]
    print(f"  {a:10s} raw p {ps[a]:.4f}  Holm {adj:.4f}  {'SURVIVES' if adj < 0.05 else 'does not survive'}")

# the guard, which was already void for the whole family
print("\nthe guard, every population, every arm (needs size <= 25 and precision >= 0.8 * p20):")
for p in ("strict", "clean", "leaked"):
    b = res[f"ref|{p}"]
    print(f"  {p:7s} Phase 327 reference size {b['size']:5.1f} prec {b['prec']:.3f} >= {0.8 * b['p20']:.3f} -> ok")
    for a in ARMS:
        m = res[f"{a}|{p}"]
        print(f"          {a:10s} size {m['size']:5.1f} prec {m['prec']:.3f} >= {0.8 * m['p20']:.3f} -> "
              f"{'ok' if m['ok'] else 'OUT'}")
if OUT:
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT)
