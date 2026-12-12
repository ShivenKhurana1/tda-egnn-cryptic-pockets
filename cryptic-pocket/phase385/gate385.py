#!/usr/bin/env python3
"""Phase 385 gate G1: the elastic network reproduces Phase 350's gate 0a chain by chain.

Compares a fresh `enm350.py 0a` run on the rebuilt records pickle against the stored phase350_gate0a.json:
every chain's rho, lam1 and residue count, the scored count, the skipped list and the median. This gates
hessian/modes/msf/burial exactly on all 1033 scored chains, the 114 strict chains included.

usage: gate385.py <fresh_gate0a.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
pub = json.load(open(CP / "phase350/phase350_gate0a.json"))
new = json.load(open(sys.argv[1]))

TOL_RHO, TOL_LAM = 1e-9, 1e-9
P = {r["key"]: r for r in pub["rows"]}; N = {r["key"]: r for r in new["rows"]}
fails = []
if set(P) != set(N):
    fails.append(f"chain sets differ: only published {sorted(set(P) - set(N))[:5]}, only new {sorted(set(N) - set(P))[:5]}")
if pub["n_scored"] != new["n_scored"]:
    fails.append(f"n_scored {pub['n_scored']} vs {new['n_scored']}")
if sorted(pub["skipped"]) != sorted(new["skipped"]):
    fails.append(f"skipped differs: {sorted(pub['skipped'])} vs {sorted(new['skipped'])}")
for p in ("cut", "nmode", "burial_r"):
    if pub[p] != new[p]: fails.append(f"{p} {pub[p]} vs {new[p]}")

drho, dlam, nmis = [], [], 0
for k in sorted(set(P) & set(N)):
    a, b = P[k], N[k]
    if a["n"] != b["n"]: fails.append(f"{k} n {a['n']} vs {b['n']}"); continue
    if a["group"] != b["group"]: fails.append(f"{k} group {a['group']} vs {b['group']}")
    dr, dl = abs(a["rho"] - b["rho"]), abs(a["lam1"] - b["lam1"])
    drho.append(dr); dlam.append(dl)
    if dr > TOL_RHO or dl > TOL_LAM:
        nmis += 1
        if nmis <= 5: fails.append(f"{k} rho {a['rho']:.12f} vs {b['rho']:.12f} | lam1 {a['lam1']:.12f} vs {b['lam1']:.12f}")
dmed = abs(pub["median_rho"] - new["median_rho"])

st = [r for r in new["rows"] if r["group"] == "strict"]
print(f"chains compared {len(set(P) & set(N))}  mismatching {nmis}  max |d rho| {max(drho):.2e}  "
      f"max |d lam1| {max(dlam):.2e}  |d median rho| {dmed:.2e}")
print(f"  strict chains in the comparison: {len(st)}  median rho {np.median([r['rho'] for r in st]):+.4f}")
print(f"  published median rho {pub['median_rho']:+.12f}  verdict {pub['verdict']}  new {new['verdict']}")
ok = not fails and nmis == 0 and dmed <= TOL_RHO
print(f"GATE 1  {'PASSED' if ok else 'FAILED'}" + ("" if ok else ":\n  " + "\n  ".join(fails[:10])))
sys.exit(0 if ok else 1)
