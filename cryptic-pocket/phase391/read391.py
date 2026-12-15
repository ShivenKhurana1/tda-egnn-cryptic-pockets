#!/usr/bin/env python3
"""Phase 391: derive the write-up figures from phase391_reverify.json.
usage: python3 -I phase391/read391.py [artifact]
"""
import json, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
P = Path(sys.argv[1]) if len(sys.argv) > 1 else CP / "phase391/out/phase391_reverify.json"
d = json.load(open(P))
ARMS = ["no-topo", "full", "geom", "geom+topo"]

print("=== gates ===")
for g in ("gate1", "gate2", "gate3", "gate4"):
    print("  %-7s %s" % (g, "PASSED" if d[g] else "FAILED"))
print("  grouped %d | scored %d (coach420 %d + holo4k %d) | with no rate %d"
      % (d["n_grouped"], d["n_scored"], d["n_scored_coach420"], d["n_scored_holo4k"],
         len(d["structures_with_no_rate"])))
print("  the %d with no rate: %s" % (len(d["structures_with_no_rate"]),
                                    ["%s/%s" % tuple(k) for k in d["structures_with_no_rate"]]))
print("  pool %d chains | benchmark %d chains | sequences: train %d, bench %d | unresolved %d/%d"
      % (d["n_train_chains"], d["n_bench_chains"], d["n_train_seqs"], d["n_bench_seqs"],
         len(d["unresolved_train"]), len(d["unresolved_bench"])))

print("\n=== V1: did Phase 15's single pass leave residuals? ===")
for r in d["rounds"]:
    print("  round %2d: %d chains in -> %d leaked" % (r["round"], r["n_in"], r["n_leaked"]))
print("  fixpoint: %d residual-leaked chains over %d rounds, %d mmseqs runs"
      % (len(d["residual_leaked_chains"]), len(d["rounds"]), d["mmseqs_runs"]))
if d["residual_leaked_chains"]:
    byr = {}
    for k, r in d["residual_leaked_chains"].items(): byr.setdefault(r, []).append(k)
    for r in sorted(byr): print("    found in round %d: %s" % (r, sorted(byr[r])[:20]))
    print("  -> structures %d, of which scored %d"
          % (len(d["residual_leaked_structures"]), len(d["residual_leaked_scored"])))
    print("     scored and leaked: %s" % ["%s/%s" % tuple(k) for k in d["residual_leaked_scored"]][:20])
    wit = {}
    for k, v in d["residual_witness"].items():
        for w in v: wit.setdefault(w[len("TRAIN__"):], []).append(k)
    print("  witnesses: %d training chains; widest: %s"
          % (len(wit), sorted(((len(v), k) for k, v in wit.items()), reverse=True)[:6]))

A = {}
for r in d["arms"]:
    A.setdefault(r["subset"], {})[r["arm"]] = r
print("\n=== V2/V3: Phase 236's arms, 8-seed ensemble ===")
print("  %-18s%6s   %s" % ("subset", "n", "".join("%12s" % a for a in ARMS)))
for sub in A:
    n = A[sub][ARMS[0]]["n"]
    print("  %-18s%6d   %s" % (sub, n, "".join("%12.4f" % A[sub][a]["ensemble"] for a in ARMS)))
print("  %-18s%6s   %s" % ("PUBLISHED", d["published"]["n_structures"],
                           "".join("%12.4f" % d["published"]["ensemble_rate"][a] for a in ARMS)))

print("\n  per-benchmark per-seed means, published, for comparison")
pb = d["published"]["per_seed_by_benchmark"]
for src in ("coach420", "holo4k"):
    print("  %-18s%6s   %s" % ("published|" + src, 174 if src == "coach420" else 968,
                               "".join("%12.4f" % (sum(pb["%s|%s" % (a, src)]) / 8) for a in ARMS)))

print("\n=== contrasts ===")
print("  %-18s%-22s%6s%16s%7s   %s" % ("subset", "comparison", "n", "per-seed delta", "wins", "ensemble delta [95%]"))
for r in d["contrasts"]:
    star = "" if (r["ens_lo"] <= 0 <= r["ens_hi"]) else "  *"
    print("  %-18s%-22s%6d%+16.4f%5d/8   %+.4f [%+.4f, %+.4f]%s"
          % (r["subset"], r["a"] + " - " + r["b"], r["n"], r["mean_seed_delta"], r["wins"],
             r["ens_delta"], r["ens_lo"], r["ens_hi"], star))
print("  * = the 95% interval excludes zero")

if d["v4_clean_vs_leaked"]:
    print("\n=== V4: clean versus residual-leaked ===")
    print("  %-12s%9s%9s%12s   %s" % ("arm", "clean", "leaked", "difference", "95% bootstrap"))
    for a in ARMS:
        v = d["v4_clean_vs_leaked"][a]
        print("  %-12s%9.4f%9.4f%+12.4f   [%+.4f, %+.4f]  P(>0) = %.3f"
              % (a, v["clean"], v["leaked"], v["diff"], v["lo"], v["hi"], v["frac_pos"]))
    v = d["v4_clean_vs_leaked"][ARMS[0]]
    print("  n clean %d | n leaked %d%s" % (v["n_clean"], v["n_leaked"],
                                            "   UNDERPOWERED" if v["n_leaked"] < 30 else ""))
else:
    print("\n=== V4: not computable (too few residual-leaked scored structures) ===")
