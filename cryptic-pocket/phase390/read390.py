#!/usr/bin/env python3
"""Phase 390: derive the write-up figures from phase390_rescored.json, rather than from a console.
usage: python3 -I phase390/read390.py [artifact]
"""
import json, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
P = Path(sys.argv[1]) if len(sys.argv) > 1 else CP / "phase390/out/phase390_rescored.json"
d = json.load(open(P))

print("=== gates ===")
for g in ("gate1", "gate2", "gate3", "gate4"):
    print("  %-7s %s" % (g, "PASSED" if d[g] else "FAILED"))
print("  cached %d | with a ligand %d | n_train %d | flag column applied: %s"
      % (d["n_cached"], d["n_with_ligand"], d["n_train"], d["flag_column_applied"]))
print("  unresolved flag keys: %d | uncovered cache keys: %d"
      % (len(d["unresolved_flag_keys"]), len(d["uncovered_cache_keys"])))

print("\n=== subset sizes, ligand-bearing structures only ===")
for c, v in d["n_with_ligand_by_col"].items():
    print("  %-15s leaked %3d  clean %3d  (of %d)" % (c, v["leaked"], v["clean"], d["n_with_ligand"]))

ARMS = ["no-topo", "full", "geom", "geom+topo"]
A = {}
for r in d["arms"]:
    A.setdefault(r["subset"], {})[r["arm"]] = r

print("\n=== V1: the four arms, 8-seed ensemble pooled DCC ===")
print("  %-18s%6s   %s" % ("subset", "n", "".join("%12s" % a for a in ARMS)))
for sub in A:
    n = A[sub][ARMS[0]]["n"]
    print("  %-18s%6d   %s" % (sub, n, "".join("%12.4f" % A[sub][a]["ensemble"] for a in ARMS)))
print("  %-18s%6s   %s" % ("PUBLISHED", 413, "".join("%12.4f" % d["published_ensemble"][a] for a in ARMS)))

print("\n  per-seed mean (8 seeds)")
print("  %-18s%6s   %s" % ("subset", "n", "".join("%12s" % a for a in ARMS)))
for sub in A:
    n = A[sub][ARMS[0]]["n"]
    print("  %-18s%6d   %s" % (sub, n, "".join("%12.4f" % A[sub][a]["per_seed_mean"] for a in ARMS)))
pub_ps = {a: sum(d["published_per_seed"][a]) / 8 for a in ARMS}
print("  %-18s%6s   %s" % ("PUBLISHED", 413, "".join("%12.4f" % pub_ps[a] for a in ARMS)))

print("\n=== V2/V3: the contrasts, ensemble delta with the structure bootstrap ===")
print("  %-18s%-22s%6s%16s%7s   %s" % ("subset", "comparison", "n", "per-seed delta", "wins", "ensemble delta [95%]"))
for r in d["contrasts"]:
    star = "" if (r["ens_lo"] <= 0 <= r["ens_hi"]) else "  *"
    print("  %-18s%-22s%6d%+16.4f%5d/8   %+.4f [%+.4f, %+.4f]%s"
          % (r["subset"], r["a"] + " - " + r["b"], r["n"], r["mean_seed_delta"], r["wins"],
             r["ens_delta"], r["ens_lo"], r["ens_hi"], star))
print("  * = the 95% interval excludes zero")

print("\n=== V4: clean versus leaked against the 7,178 pool, 8-seed ensemble ===")
print("  %-12s%9s%9s%12s   %s" % ("arm", "clean", "leaked", "difference", "95% bootstrap"))
for a in ARMS:
    v = d["v4_clean_vs_leaked"][a]
    print("  %-12s%9.4f%9.4f%+12.4f   [%+.4f, %+.4f]  P(>0) = %.3f"
          % (a, v["clean"], v["leaked"], v["diff"], v["lo"], v["hi"], v["frac_pos"]))
v = d["v4_clean_vs_leaked"][ARMS[0]]
print("  n clean %d | n leaked %d" % (v["n_clean"], v["n_leaked"]))

print("\n=== the arithmetic bound from prereg390.md section 6 ===")
nl = d["n_with_ligand_by_col"]["pool7178_leak"]["leaked"]
nc = d["n_with_ligand_by_col"]["pool7178_leak"]["clean"]
print("  n_leak/n = %d/%d = %.4f, so |p_clean - p_all| <= %.4f x |p_clean - p_leak| <= %.4f"
      % (nl, nl + nc, nl / (nl + nc), nl / nc, nl / nc))
for a in ARMS:
    shift = A["clean_7178"][a]["ensemble"] - d["published_ensemble"][a]
    print("  %-12s clean - published = %+.4f %s" % (a, shift, "" if abs(shift) <= nl / nc + 1e-9 else "  <-- EXCEEDS THE BOUND"))
