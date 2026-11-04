"""Post hoc (not pre-registered): the success@20 / precision@20 trade-off of every (r, m) on the 760 CV chains, all and cryptic-enriched,
so the cost of the primary's chosen setting is visible. usage: same arguments as run319.py; appends 'pareto' to phase319_summary.json"""
import json, sys, runpy
from pathlib import Path
import numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
g = runpy.run_path(str(Path(__file__).with_name("run319.py")), run_name="pareto")
KV, ENR, PICK, Y, RS, MS, mets = (g[n] for n in ("KV", "ENR", "PICK", "Y", "RS", "MS", "mets"))
S = json.load(open(Path(__file__).with_name("phase319_summary.json"))); S["pareto"] = {}
print(f"\n{'r':>4s} {'m':>3s} | {'all s20':>8s} {'all p20':>8s} {'all s10':>8s} | {'enr s20':>8s} {'enr p20':>8s} {'enr s10':>8s}")
for r in RS:
    for m in MS:
        row = {}
        for tag, ks in (("all", KV), ("enr", [k for k in KV if k in ENR])):
            v = [mets(Y[k], PICK[k][(r, m)]) for k in ks]
            for met in ("s20", "p20", "s10"): row[f"{tag}_{met}"] = float(np.mean([x[met] for x in v]))
        S["pareto"][f"{r}_{m}"] = row
        print(f"{r:4.0f} {m:3d} | {row['all_s20']:8.4f} {row['all_p20']:8.4f} {row['all_s10']:8.4f} | {row['enr_s20']:8.4f} {row['enr_p20']:8.4f} {row['enr_s10']:8.4f}")
json.dump(S, open(Path(__file__).with_name("phase319_summary.json"), "w"), indent=1, default=float)
