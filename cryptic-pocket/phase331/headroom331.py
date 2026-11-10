#!/usr/bin/env python3
"""Phase 331 diagnostics (CV is the selection set; strict shown for orientation only, not used to choose anything): success@k for k = 1..10
with the Phase 327 grouping and with more candidates; where the hit pocket sits when it is outside the top 3.
usage: headroom331.py <p327_records.pkl>"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase327"))
from pockets327 import pockets, judge, G  # noqa: E402
for K in (30, 60, 100):
    for g in ("cv", "test other", "strict"):
        J = [judge(r, pockets(r["p"], r["cen"], "grow", K, 12.0)) for r in G[g]]
        s = [np.mean([any(j["dcc"] <= 8 for j in js[:k]) for js in J]) for k in (1, 2, 3, 5, 10, 99)]
        print(f"K={K:3d} {g:10s} success@1 {s[0]:.3f} @2 {s[1]:.3f} @3 {s[2]:.3f} @5 {s[3]:.3f} @10 {s[4]:.3f} any {s[5]:.3f}  pockets/chain {np.mean([len(js) for js in J]):.1f}")
