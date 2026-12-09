#!/usr/bin/env python3
"""Intervals for the RRF arm, which scope364.md pre-registered but rerank364.py did not bootstrap.
Reuses rerank364's own builders so the candidate pools are identical."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rerank364 import build, rank_by, rrf, hits_from, boot3, fmt, KS

def main():
    T = build("test", sys.argv[1])
    acc = {a: {"dcc": {k: [] for k in KS}, "jac": {k: [] for k in KS}} for a in ("A", "RRF")}
    for ch, cands in sorted(T.items()):
        E = [c for c in cands if c["src"] == "ecl"]
        for a, o in (("A", rank_by(E, lambda c: -c["sum_p"])), ("RRF", rrf(cands))):
            d, j = hits_from(o)
            for k in KS:
                acc[a]["dcc"][k].append(d[k]); acc[a]["jac"][k].append(j[k])
    out = {}
    for crit, lbl in (("dcc", "DCC <= 8 A"), ("jac", "Jaccard >= 0.25")):
        print(f"\n=== {lbl}: RRF vs A (Phase 361 baseline)   (* = all three seeds agree)")
        print("  k      A      RRF     RRF - A")
        out[crit] = {}
        for k in KS:
            d, cis, sig = boot3(acc["RRF"][crit][k], acc["A"][crit][k])
            out[crit][k] = dict(A=float(np.mean(acc["A"][crit][k])),
                                RRF=float(np.mean(acc["RRF"][crit][k])),
                                diff=d, cis=cis, significant=sig)
            print(f" {k:2d}   {np.mean(acc['A'][crit][k]):.3f}  {np.mean(acc['RRF'][crit][k]):.3f}   {fmt(d, cis, sig)}")
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print(f"\nwrote {sys.argv[2]}")

if __name__ == "__main__":
    main()
