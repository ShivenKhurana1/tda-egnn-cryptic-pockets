#!/usr/bin/env python3
"""Phase 425b addendum: the same-chain paired comparison against Phase 383a's ENM.

All five chains run in 425b are rows of Phase 383a, and `frac` is defined identically in both
(the fraction of the apo->holo SITE gap closed, same superposition). So the comparison can be made
per chain rather than against 383a's clean-12 medians, which is the stronger reading.

GATE G asserts the two stages agree on each chain's apo->holo site gap, which is what makes the
fracs commensurable at all. Writes into phase425b_scored.json under `vs383`.

usage: vs383b.py <scored.json> <phase383a_reach.json>
"""
import json, sys
from pathlib import Path

S_P, R_P = Path(sys.argv[1]), Path(sys.argv[2])
S, R = json.loads(S_P.read_text()), json.loads(R_P.read_text())
E = {r["key"]: r for r in R["rows"]}

rows, fails = {}, []
for k in S["probe"] + S["exploratory"]:
    e = E[k]
    b1, b2 = S["runs"]["%s|B1" % k], S["runs"]["%s|B2" % k]
    if abs(e["rmsd_site"] - b1["rmsd_site"]) > 1e-6:                      # ---- GATE G
        fails.append("GATE G: %s gap %.6f (383a) vs %.6f (425b)" % (k, e["rmsd_site"], b1["rmsd_site"]))
    rows[k] = dict(gap=e["rmsd_site"], n_site=e["n_site"], clean383=bool(e["clean"]),
                   enm_best=e["frac_best"], enm_ceil=e["frac_ceil"], enm_rand=e["frac_rand"],
                   b1_best=b1["best_frac"], b2_best=b2["best_frac"],
                   b1_median=b1["median_frac"], b2_median=b2["median_frac"],
                   exploratory=bool(b1["exploratory"]))

print("GATE G %s -- 383a and 425b agree on every chain's apo->holo site gap"
      % ("PASSED" if not fails else "FAILED :: " + fails[0]))
print()
print("%-9s %6s %4s %9s %9s %9s %9s %9s" % ("chain", "gap", "nst", "ENM best", "ENM ceil",
                                            "ENM rand", "B1 best", "B2 best"))
for k, v in rows.items():
    print("%-9s %6.3f %4d %9.4f %9.4f %9.4f %9.4f %9.4f%s"
          % (k, v["gap"], v["n_site"], v["enm_best"], v["enm_ceil"], v["enm_rand"],
             v["b1_best"], v["b2_best"], "   [exploratory]" if v["exploratory"] else ""))

pr = [v for k, v in rows.items() if not v["exploratory"]]
for nm, f in (("B1", "b1_best"), ("B2", "b2_best")):
    w = sum(1 for v in pr if v[f] > v["enm_best"])
    print("\n%s beats the ENM best-of-80 on %d of %d pre-registered chains" % (nm, w, len(pr)))

S["vs383"] = dict(rows=rows, gate_G=not fails, failures=fails,
                  note="frac is identically defined in both stages; 383a's ENM best is a best-of-80 "
                       "(10 modes x 2 signs x 4 amplitudes), 425b's is a best-of-5 diffusion samples")
S_P.write_text(json.dumps(S, indent=1, default=float))
print("\nwrote %s" % S_P)
